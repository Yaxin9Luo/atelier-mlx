"""Isolate the GDN mark or compare two tool excerpt schedules.

Run on one resident hybrid model, alternating order on subsequent passes.
All requests are synthetic. Output contains aggregate measurements only.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace

from atelier_mlx.config import Hardware, policy, require_runtime, resolve
from atelier_mlx.context import ToolWindows
from atelier_mlx.engine import Engine
from atelier_mlx.protocol import MESSAGE, parse
from atelier_mlx.startup import loaded_engine
from atelier_mlx.telemetry import device_lock, sample, timing_window

if __package__:
    from .check_context import EXPECTED, INSPECT, trace
else:
    from check_context import EXPECTED, INSPECT, trace


class Control(ToolWindows):
    def plan(self, turn, policy, encode, *, anchor=False):
        return super().plan(turn, policy, encode, anchor=False)


def run(alias, repeat, laps, *, compare_cuts=False, eager=False):
    h = Hardware.detect()
    spec = resolve(alias)
    if not spec.vision and not compare_cuts:
        raise ValueError("Comparing GDN requires the hybrid backend. For text use --compare-cuts.")
    require_runtime(spec, h)
    settings = replace(policy(spec, h, 4096, 512), compact_tools=True)
    tasks = [
        parse(
            MESSAGE,
            dict(
                model=alias,
                system="Answer user questions based on the recorded build results.",
                tools=[INSPECT],
                messages=trace(i),
                max_tokens=32,
                temperature=0,
                top_p=1,
            ),
            spec,
            settings,
            scope="retention",
        )
        for i in range(1, laps + 1)
    ]
    with device_lock(), loaded_engine(spec, settings, Engine) as engine, timing_window() as system:
        first = sample()
        pins = {}
        for lap in range(repeat):
            for treatment in [True, False] if lap % 2 else [False, True]:
                anchored = spec.vision and (compare_cuts or treatment)
                early = not treatment if compare_cuts else eager
                engine.reset()
                engine.windows = (ToolWindows if anchored else Control)(eager=early)
                for i, turn in enumerate(tasks, 1):
                    system_now = sample()
                    if (
                        system_now["pressure"] != 1
                        or system_now.get("swap_mib", 0) - first.get("swap_mib", 0) > 256
                    ):
                        raise RuntimeError("Memory guard interrupted benchmark")
                    start = time.monotonic()
                    answer = engine.run(turn, keep_tokens=True)
                    duration = time.monotonic() - start
                    stats = answer.stats
                    tokens = answer.token_ids
                    same = tokens == pins.setdefault(i, tokens)
                    exact = "".join(p.get("text", "") for p in answer.parts).strip() == EXPECTED
                    print(
                        json.dumps(
                            dict(
                                lap=lap + 1,
                                anchor=anchored,
                                eager=early,
                                step=i,
                                seconds=round(duration, 5),
                                same=same,
                                exact=exact,
                                input=stats["input"],
                                output=stats["output"],
                                reused=stats["reused"],
                                ttft_s=stats["ttft_s"],
                                compacted=stats["compacted"],
                                deferred=stats.get("cut_deferred", 0),
                                saved=stats.get("saved_tokens", 0),
                                rewrite=stats.get("cut_suffix", 0),
                                peak_mib=stats["peak_mib"],
                                cache_mib=stats.get("cache_mib"),
                            )
                        ),
                        flush=True,
                    )
                    if not same or not exact:
                        raise ValueError("Stop: output identity or task answer changed")
    print(json.dumps(dict(system=system)), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("--repeat", type=int, choices=range(1, 5), default=2)
    p.add_argument("--laps", type=int, choices=range(3, 9), default=8)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--eager", action="store_true", help="use the older excerpt schedule in the GDN comparison"
    )
    mode.add_argument(
        "--compare-cuts",
        action="store_true",
        help="keep GDN behavior fixed, compare eager vs rewrite-aware cuts",
    )
    a = p.parse_args()
    run(a.model, a.repeat, a.laps, compare_cuts=a.compare_cuts, eager=a.eager)
