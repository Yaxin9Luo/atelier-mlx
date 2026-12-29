"""Test count latency, cancellation and resumed KV on a dedicated local server.

Launch with --hot-mib 896 --cache-edits (omit --cache-edits on text models),
--context 8192 --max-output 768. Use temporary synthetic data only.
The interrupted task is intentionally cancelled, not a failed model answer.
"""

from __future__ import annotations

import argparse
import http.client
import json
import time

if __package__:
    from .check_coding import Local
    from .check_context import INSPECT
    from .check_continuity import question
else:
    from check_coding import Local
    from check_context import INSPECT
    from check_continuity import question


def check(client, *, cancel=True, same=True):
    state = client.status()
    policy = state["info"]["policy"]
    if state["current"] or state["waiting"] or not policy.get("hot_mib"):
        raise RuntimeError("Use an idle, dedicated instance with a RAM budget")
    original = "interleave-" + str(state["total"])
    side = original if same else original + "-other"
    shared = "The following working directory is a sandbox.\n" + "".join(
        f"Package {i} is local. " for i in range(24)
    )
    body = dict(
        model=client.model,
        tools=[INSPECT],
        system=shared,
        messages=question("SAPPHIRE", 140),
        temperature=0,
        top_p=1,
        max_tokens=20,
    )
    path = "/v1/messages"
    before = client.call(path, body, original)
    first = client.status()["rows"][-1]
    initial = "".join(part.get("text", "") for part in before["content"]).strip()
    correct = initial == "SAPPHIRE" and before["stop_reason"] == "end_turn"
    prompt = (
        "Output a numbered list of the integers 1 through 500 in ascending order. "
        "Write each number in decimal then the word record. No ranges or abbreviations."
    )
    short = dict(
        body,
        messages=[dict(role="user", content=prompt)],
        stream=True,
        max_tokens=min(512, policy["output"]),
    )
    h = {
        "Authorization": "Bearer " + client.token,
        "X-Atelier-Session": side,
        "Content-Type": "application/json",
    }
    conn = http.client.HTTPConnection("127.0.0.1", client.port, timeout=180)
    try:
        conn.request("POST", path, json.dumps(short), h)
        with conn.getresponse() as resp:
            if resp.status != 200:
                raise RuntimeError("Side task was not admitted")
            while line := resp.readline():
                if b"event: content_block_delta" in line:
                    break
            else:
                raise RuntimeError("No visible output to interrupt")
            t0 = time.monotonic()
            count = client.call(path + "/count_tokens", dict(body, atelier_preflight=True), original)
            dt = time.monotonic() - t0
            during = client.status()
            if count["input_tokens"] != first["input"] or not during["current"]:
                raise RuntimeError("Count changed or arrived after the side turn was over")
            if not cancel:
                resp.read()
    finally:
        conn.close()
    deadline = time.monotonic() + 12
    while (status := client.status())["current"]:
        if time.monotonic() > deadline:
            raise RuntimeError("The side turn did not release its active cache")
        time.sleep(0.04)
    middle = status["rows"][-1]
    after = client.call(path, body, original)
    last = client.status()["rows"][-1]
    intact = (
        middle["status"] == (499 if cancel else 200)
        and first["id"] + 1 == middle["id"] == last["id"] - 1
        and bool(last.get("hot_hit"))
        and last["reused"] == last["input"] - 1
        and before["content"] == after["content"]
        and (same or middle.get("reused", 0) == 0)
    )
    return dict(
        valid=bool(intact and correct),
        intact=intact,
        initial_correct=correct,
        contains_target="SAPPHIRE" in initial,
        initial_stop=before["stop_reason"],
        cancel=cancel,
        same=same,
        count_s=round(dt, 5),
        side_status=middle["status"],
        side_tokens=during["current"].get("output"),
        side_reused=middle.get("reused"),
        shared_fork=middle.get("fork_prefix"),
        input=last["input"],
        reused=last["reused"],
        warm_ttft_s=last["ttft_s"],
        initial_ttft_s=first["ttft_s"],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--other-scope", action="store_true")
    p.add_argument("--finish", action="store_true")
    args = p.parse_args()
    r = check(Local(args.port), cancel=not args.finish, same=not args.other_scope)
    print(json.dumps(r), flush=True)
    raise SystemExit(0 if r["valid"] else 1)


if __name__ == "__main__":
    main()
