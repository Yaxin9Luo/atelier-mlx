"""Replay a short same-project detour with less idle RAM than the main KV.

An agent checks a second branch's status using the same system and tool
schemas, then returns twice to the longer build log. All prompts, tools
and data are fixtures. No model output is written or executed.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace

from atelier_mlx.config import Hardware, policy, require_runtime, resolve
from atelier_mlx.engine import Engine
from atelier_mlx.protocol import MESSAGE, parse
from atelier_mlx.startup import loaded_engine
from atelier_mlx.telemetry import device_lock, sample, sanitize, timing_window

if __package__:
    from .check_context import INSPECT
    from .check_continuity import question
else:
    from check_context import INSPECT
    from check_continuity import question


def benchmark(a):
    spec = resolve(a.model)
    hw = Hardware.detect()
    require_runtime(spec, hw)
    base = policy(spec, hw, 8192, 64, prefill=512, hot_mib=a.hot_mib)
    plan = replace(base, kv_bits=a.kv_bits, cache_edits=spec.vision)
    system = "Check build logs for the requested project. Do not call tools. " + "\n".join(
        f"Field {i} records a completed build." for i in range(24)
    )

    def make(tag, count, scope="main"):
        return parse(
            MESSAGE,
            dict(
                system=system,
                tools=[INSPECT],
                messages=question(tag, count),
                max_tokens=20,
                temperature=0,
                top_p=1,
            ),
            spec,
            plan,
            scope=scope,
        )

    long = make("SAPPHIRE", a.lines)
    short = make("PEARL", 3)
    sequence = [
        ("open", long),
        ("side", short),
        ("resume", long),
        ("side2", short),
        ("resume2", long),
        ("retry", long),
    ]
    if a.third:
        # A second, unrelated client must leave the first project's
        # suspended branch untouched if the budget allows a useful slice.
        sequence.insert(2, ("third", make("PEARL", 3, "third")))
    if a.isolated:
        sequence.append(("isolated", make("SAPPHIRE", a.lines, "separate")))
    answers = {}
    passed = True
    with device_lock(), loaded_engine(spec, plan, Engine) as engine, timing_window() as report:
        before = sample()
        for label, turn in sequence:
            now = sample()
            if now.get("pressure") != 1 or now.get("swap_mib") != before.get("swap_mib"):
                raise RuntimeError("Memory guard tripped")
            out = engine.run(turn, keep_tokens=True)
            tag = "PEARL" if turn is short or label == "third" else "SAPPHIRE"
            stats = sanitize(out.stats)
            text = "".join(x.get("text", "") for x in out.parts)
            correct = text.strip() == tag
            same = answers.setdefault(tag, out.token_ids) == out.token_ids
            if label in ("isolated", "open", "third") and stats["reused"]:
                raise AssertionError("Unexpected cross-scope reuse")
            if label == "retry" and stats["reused"] != stats["input"] - 1:
                raise AssertionError("Lost the exact retry boundary")
            if stats.get("idle_mib", 0) > a.hot_mib or stats["reused"] > stats["common"]:
                raise AssertionError("Unsafe branch accounting")
            if label.startswith("resume") and a.expect_partial:
                if not (stats.get("hot_hit") and 0 < stats["reused"] < stats["input"] - 1):
                    raise AssertionError("Expected a partial idle branch hit")
            print(json.dumps(dict(action=label, correct=correct, same=same, **stats)), flush=True)
            passed &= correct and same
    print(json.dumps(dict(complete=True, passed=passed, **report)))
    return passed and not report["timing_unstable"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("--hot-mib", type=int, required=True)
    p.add_argument("--kv-bits", type=int, choices=(4, 8, 16), default=16)
    p.add_argument("--lines", type=int, default=260)
    p.add_argument("--isolated", action="store_true")
    p.add_argument("--third", action="store_true")
    p.add_argument("--expect-partial", action="store_true")
    a = p.parse_args()
    if not 50 <= a.lines <= 700:
        p.error("Use 50 to 700 lines")
    if not benchmark(a):
        raise SystemExit(1)
