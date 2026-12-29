"""Replay a growing, public tool history through a dedicated local service.

This is a retention test, not an autonomous agent. No answer text is recorded.
Run against --context 4096 --max-output 512 --compact-tools.
"""

from __future__ import annotations

import argparse
import json
import time

if __package__:
    from .check_coding import Local, tool
else:
    from check_coding import Local, tool

INSPECT = tool("inspect_step", "Inspect build step by number.", step="Step number")
CONTRACT = "Do not publish the release. The project identifier is AURORA. The first build log contains the selected target. Keep this decision across checks."
QUESTION = "Return exactly PROJECT/TARGET using the project identifier and the target selected in the FIRST log. Uppercase, no other words. Never run another tool."
EXPECTED = "AURORA/COBALT"


def trace(laps, lines=65):
    history = [dict(role="user", content=CONTRACT)]
    for i in range(1, laps + 1):
        ident = f"step_{i}"
        history.append(
            dict(
                role="assistant",
                content=[dict(type="tool_use", id=ident, name="inspect_step", input=dict(step=str(i)))],
            )
        )
        excerpt = [f"module {i:02}-{j:03} checked artifact version {j % 10}" for j in range(lines)]
        if i == 1:
            excerpt.insert(lines // 2, "DECISION: selected target = COBALT.")
        else:
            excerpt.insert(lines // 2, f"Build step {i} completed successfully.")
        history.append(
            dict(
                role="user",
                content=[dict(type="tool_result", tool_use_id=ident, content="\n".join(excerpt))],
            )
        )
        if i != laps:
            history.extend(
                [
                    dict(role="assistant", content="Build inspected."),
                    dict(role="user", content="Inspect the next build."),
                ]
            )
    history.append(dict(role="user", content=QUESTION))
    return history


def probe(client, *, laps=8, lines=65, scope="retention", emit=None):
    status = client.status()
    prev = status["total"]
    measurements = []
    for i in range(1, laps + 1):
        body = dict(
            model=client.model,
            system="Answer user questions based on the recorded build results.",
            tools=[INSPECT],
            messages=trace(i, lines),
            max_tokens=32,
            temperature=0,
            top_p=1,
        )
        prediction = client.call("/v1/messages/count_tokens", dict(body, atelier_preflight=True), scope)
        predicted = prediction["input_tokens"]
        window = prediction["atelier"].get("tool_window")
        start = time.monotonic()
        result = client.call("/v1/messages", body, scope)
        elapsed = round(time.monotonic() - start, 4)
        status = client.status()
        row = status["rows"][-1]
        if status["total"] != prev + 1 or row["id"] != prev + 1:
            raise RuntimeError("Use a dedicated idle server")
        prev += 1
        if predicted != row["input"] or predicted != result["usage"]["input_tokens"]:
            raise ValueError("Count and actual prefill disagree")
        if window and (
            window["advances"] != bool(row.get("compacted"))
            or window["deferred"] != bool(row.get("cut_deferred"))
            or window["excerpts"] != row.get("excerpts", 0)
            or window["before_new_cut"] != predicted + row.get("saved_tokens", 0)
            or window["changed_suffix"] != row.get("cut_suffix", 0)
            or window["unchanged_prefix"] != row.get("cut_prefix", predicted)
        ):
            raise ValueError("The planned tool window changed before generation")
        text = "".join(item.get("text", "") for item in result["content"]).strip()
        item = dict(lap=i, exact=text == EXPECTED, elapsed=elapsed, **row)
        measurements.append(item)
        if emit is not None:
            emit(item)
    return measurements


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, default=8765)
    args = p.parse_args()
    rows = probe(Local(args.port), emit=lambda item: print(json.dumps(item), flush=True))
    ok = sum(r.get("compacted", 0) for r in rows) >= 3 and all(r["exact"] for r in rows)
    raise SystemExit(0 if ok else 1)
