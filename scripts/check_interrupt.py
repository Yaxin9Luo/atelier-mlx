"""Break a real text response, retry it, and compare with a new session.

Use an otherwise idle, newly started worker without SSD. Run with and without
--resume-input. No tool calls, generated content or access tokens are logged.
"""

from __future__ import annotations

import argparse
import http.client
import json
import time

if __package__:
    from .check_coding import Local
    from .check_interleave import equivalent
else:
    from check_coding import Local
    from check_interleave import equivalent


def check(client, lines=120, *, early=False, edit=False):
    s = client.status()
    if s["current"] or s["waiting"] or s["info"].get("ssd_mib"):
        raise RuntimeError("Use an idle, dedicated worker without SSD")
    plan = s["info"]["policy"]
    if plan["output"] < 128:
        raise ValueError("Provide room to interrupt 128 output tokens")
    source = "".join(f"Asset {n:04d} is registered in the local build.\n" for n in range(lines))
    task = "Return each index from 0 through 300 with the word registered. One per line, in order. No abbreviations."
    key = f"cancel-{s['total']}"
    path = "/v1/messages"
    body = dict(
        messages=[dict(role="user", content=source + task)], temperature=0, top_p=1, max_tokens=32
    )
    h = {
        "Authorization": "Bearer " + client.token,
        "Content-Type": "application/json",
        "X-Atelier-Session": key,
    }
    req = http.client.HTTPConnection("127.0.0.1", client.port, timeout=240)
    try:
        req.request("POST", path, json.dumps(dict(body, stream=True, max_tokens=128)), h)
        with req.getresponse() as stream:
            if stream.status != 200:
                raise RuntimeError("Streaming request failed")
            marker = b"event: message_start" if early else b"event: content_block_delta"
            while line := stream.readline():
                if marker in line:
                    break
            else:
                raise RuntimeError("Streaming event did not arrive")
    finally:
        req.close()
    start = time.monotonic()
    while (state := client.status())["current"]:
        if time.monotonic() - start > 15:
            raise RuntimeError("Worker failed to cancel in time")
        time.sleep(0.03)
    delay = time.monotonic() - start
    cancelled = state["rows"][-1]
    if cancelled["status"] != 499:
        raise RuntimeError("Missed cancellation")
    if edit:
        body["messages"][0]["content"] = source + "Return only the word MAPLE. No punctuation."
    retry = client.call(path, body, key)
    resumed = client.status()["rows"][-1]
    ref = client.call(path, body, key + "-isolated")
    fresh = client.status()["rows"][-1]
    retained = cancelled.get("retained_input", 0)
    expected = cancelled["input"] - 1 if plan.get("resume_input") else 0
    boundary = (
        0 < retained < expected and not cancelled.get("output")
        if early and expected
        else retained == expected
    )
    shared = resumed["reused"]
    text = "".join(t.get("text", "") for t in ref["content"]).strip()
    ok = (
        fresh["id"] == resumed["id"] + 1 == cancelled["id"] + 2 == s["total"] + 3
        and resumed["input"] == fresh["input"]
        and (edit or resumed["input"] == cancelled["input"])
        and boundary
        and (
            0 < shared <= min(retained, resumed["input"] - 1)
            if edit and retained
            else shared == retained
        )
        and fresh["reused"] == 0
        and equivalent(retry, ref)
        and (text == "MAPLE" if edit else bool(text))
    )
    return dict(
        valid=ok,
        context=plan["context"],
        resume=bool(plan.get("resume_input")),
        early=early,
        edit=edit,
        original=cancelled["input"],
        input=resumed["input"],
        retained=retained,
        reused=resumed["reused"],
        cancelled=cancelled["status"],
        cancel_s=round(delay, 4),
        retry_ttft=resumed["ttft_s"],
        cold_ttft=fresh["ttft_s"],
        other_scope=fresh["reused"],
        same_reply=equivalent(retry, ref),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--lines", type=int, default=120)
    p.add_argument("--edit", action="store_true", help="Change the final instruction on the retry")
    p.add_argument("--early", action="store_true", help="Interrupt at message_start, before any answer")
    args = p.parse_args()
    if not 10 <= args.lines <= 900:
        p.error("Choose 10 to 900 records")
    outcome = check(Local(args.port), args.lines, early=args.early, edit=args.edit)
    print(json.dumps(outcome), flush=True)
    raise SystemExit(0 if outcome["valid"] else 1)
