"""Replay a growing tool history under three storage formats on one device.

No cache is reused between precision modes. Identical greedy IDs within one
format are a hard check. Differences from dense attention are *reported*, as
low-bit storage changes numerics. This test alone cannot establish quality.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace

from atelier_mlx.config import Hardware, policy, pressure, require_runtime, resolve
from atelier_mlx.engine import Engine
from atelier_mlx.protocol import MESSAGE, parse
from atelier_mlx.startup import loaded_engine
from atelier_mlx.telemetry import device_lock, sample, timing_window

if __package__:
    from .check_context import EXPECTED, INSPECT, trace
else:
    from check_context import EXPECTED, INSPECT, trace


def run(alias, lines, steps, repeats, prefill=None, formats=(16, 8, 4)):
    hardware = Hardware.detect()
    spec = resolve(alias)
    require_runtime(spec, hardware)
    plan = policy(spec, hardware, 16384, 512, prefill=prefill)
    turns = [
        parse(
            MESSAGE,
            dict(
                model=alias,
                system="Answer user questions based on the recorded build results.",
                tools=[INSPECT],
                messages=trace(i, lines),
                max_tokens=32,
                temperature=0,
                top_p=1,
            ),
            spec,
            plan,
        )
        for i in range(1, steps + 1)
    ]
    outputs = {}
    passed = True
    with device_lock(), loaded_engine(spec, plan, Engine) as engine, timing_window() as system:
        before = sample()

        def guard(**metrics):
            if metrics.get("phase") == "prefill" and pressure() != 1:
                raise RuntimeError("Memory guard interrupted the comparison")

        for rep in range(repeats):
            for bits in formats if not rep % 2 else reversed(formats):
                engine.reset()
                engine.policy = replace(plan, kv_bits=bits)
                for i, turn in enumerate(turns, 1):
                    for retry in (False, True):
                        now = sample()
                        if (
                            now.get("pressure") != 1
                            or now.get("swap_mib", 0) - before.get("swap_mib", 0) > 256
                        ):
                            raise RuntimeError("Insufficient headroom for the next probe")
                        answer = engine.run(turn, update=guard, keep_tokens=True)
                        correct = "".join(r.get("text", "") for r in answer.parts).strip() == EXPECTED
                        matched = outputs.setdefault((i, bits), answer.token_ids) == answer.token_ids
                        row = dict(
                            repeat=rep + 1,
                            phase_index=i,
                            bits=bits,
                            retry=retry,
                            correct=correct,
                            matched=matched,
                            agrees_with_dense=(
                                outputs[i, 16] == answer.token_ids if (i, 16) in outputs else None
                            ),
                            **answer.stats,
                        )
                        print(json.dumps(row), flush=True)
                        if retry and row["reused"] != row["input"] - 1:
                            raise RuntimeError("Lost the retry checkpoint")
                        if not matched:
                            raise RuntimeError("Different tokens at identical precision")
                        passed &= correct
    print(json.dumps(dict(complete=True, **system)), flush=True)
    return passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", nargs="?", default="qwen27")
    parser.add_argument("--lines", type=int, default=250)
    parser.add_argument("--prefill", type=int)
    parser.add_argument("--steps", type=int, choices=range(1, 5), default=2)
    parser.add_argument("--repeats", type=int, choices=range(1, 5), default=1)
    parser.add_argument(
        "--bits",
        nargs="+",
        type=int,
        choices=(16, 8, 4),
        default=[16, 8, 4],
        help="Restrict the precision sweep. Dense agreement is null without a dense control.",
    )
    args = parser.parse_args()
    if not 1 <= args.lines <= 900 or args.lines * args.steps > 900:
        parser.error("Choose 1–900 log lines total")
    formats = sorted(set(args.bits), reverse=True)
    passed = run(args.model, args.lines, args.steps, args.repeats, args.prefill, formats)
    raise SystemExit(0 if passed else 1)
