"""Match the exact same compaction policy with and without a planned GDN mark.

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


def run(alias, repeat, laps):
    h = Hardware.detect()
    spec = resolve(alias)
    if not spec.vision:
        raise ValueError("Requires the hybrid backend")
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
            for anchored in [True, False] if lap % 2 else [False, True]:
                engine.reset()
                engine.windows = ToolWindows() if anchored else Control()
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
                                step=i,
                                seconds=round(duration, 5),
                                same=same,
                                exact=exact,
                                input=stats["input"],
                                output=stats["output"],
                                reused=stats["reused"],
                                ttft_s=stats["ttft_s"],
                                compacted=stats["compacted"],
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
    a = p.parse_args()
    run(a.model, a.repeat, a.laps)
