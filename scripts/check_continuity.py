"""Paired scope / rewind / eviction checks on an isolated local Atelier server.

No client transcripts or outputs are stored. Run separately with --hot-mib 0,
a tiny budget and a large budget. Disable SSD for an isolated RAM comparison.
"""

from __future__ import annotations

import argparse
import json
import time

if __package__:
    from .check_coding import Local
else:
    from check_coding import Local


def question(tag, count):
    records = "".join(f"path-{i:04d} checked successfully\n" for i in range(count))
    return [
        dict(
            role="user",
            content=tag
            + "\nBuild records:\n"
            + records
            + "What project is on the very first line? Just copy its name in uppercase.",
        )
    ]


def trace(client, *, lines=138, emit=None):
    status = client.status()
    expected = status["total"]
    budget = status["info"]["policy"].get("hot_mib", 0)
    first = question("SAPPHIRE", lines)
    quiet = question("PEARL", 2)
    sequence = [
        ("open", "project-a", first, "SAPPHIRE"),
        ("isolated", "project-b", first, "SAPPHIRE"),
        ("return", "project-a", first, "SAPPHIRE"),
        ("side", "project-a", quiet, "PEARL"),
        ("resume", "project-a", first, "SAPPHIRE"),
        ("retry", "project-a", first, "SAPPHIRE"),
        ("shrink", "project-a", question("SAPPHIRE", 5), "SAPPHIRE"),
    ]
    rows = []
    original = None
    for action, scope, messages, target in sequence:
        body = dict(model=client.model, temperature=0, top_p=1, max_tokens=20, messages=messages)
        start = time.monotonic()
        result = client.call("/v1/messages", body, scope)
        wall = round(time.monotonic() - start, 5)
        status = client.status()
        expected += 1
        row = status["rows"][-1]
        if status["total"] != expected or row["id"] != expected:
            raise RuntimeError("Use a dedicated idle server")
        answer = "".join(p.get("text", "") for p in result["content"]).strip()
        if original is None:
            original = answer
        valid = (
            result["stop_reason"] == "end_turn"
            and answer == target
            and (messages != first or answer == original)
            and row.get("idle_mib", 0) <= budget
        )
        if action in ("open", "isolated"):
            valid &= row["reused"] == 0
        if action == "retry":
            valid &= row["reused"] == row["input"] - 1
        if row.get("hot_hit"):
            # A tight RAM budget can park a shorter, still valid prefix.
            valid &= 0 < row["reused"] <= min(row["common"], row["input"] - 1)
        if action in ("return", "resume") and row["reused"] == row["input"] - 1:
            valid &= bool(row.get("hot_hit"))
        entry = dict(action=action, valid=valid, elapsed=wall, **row)
        rows.append(entry)
        if emit:
            emit(entry)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--expect-hot", action="store_true", help="require both idle returns")
    parser.add_argument("--lines", type=int, default=138)
    a = parser.parse_args()
    rows = trace(Local(a.port), lines=a.lines, emit=lambda r: print(json.dumps(r), flush=True))
    ok = all(r["valid"] for r in rows)
    if a.expect_hot:
        ok &= all(r.get("hot_hit") for r in rows if r["action"] in ("return", "resume"))
    return int(not ok)


if __name__ == "__main__":
    raise SystemExit(main())
