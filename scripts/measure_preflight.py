"""CPU-only cost of counting the first large tool history in standby.

Run each mode in a fresh Python process on macOS. The cross-check happens
after reading the process high water mark. No model or tool is executed.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from dataclasses import replace

from atelier_mlx.config import MIB, Hardware, policy, resolve
from atelier_mlx.engine import Counter
from atelier_mlx.protocol import COUNT, parse

if __package__:
    from .check_context import INSPECT, trace
else:
    from check_context import INSPECT, trace


def measure(name, mode, laps):
    if sys.platform != "darwin":
        raise ValueError("This measurement uses macOS resident-set units")
    import resource

    def rss():
        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / MIB, 2)

    spec = resolve(name)
    plan = replace(
        policy(spec, Hardware.detect(), 32768, 4096),
        compact_tools=True,
        keep_symbols=True,
        trim_excerpts=True,
    )
    counter = Counter.start(spec, plan, None)
    turn = parse(
        COUNT, dict(messages=trace(48, 255), tools=[INSPECT], atelier_preflight=True), spec, plan
    )
    if counter._encoding(turn, counting=True) is None:
        raise RuntimeError("Expected a supported large request")
    counter.prepare(parse(COUNT, dict(messages=trace(1, 8), tools=[INSPECT]), spec, plan), True)
    initial = rss()
    times = []
    for _ in range(laps):
        start = time.perf_counter()
        if mode == "split":
            stats = {}
            n = counter.prepare(turn, True, stats=stats)
        else:
            n, stats = counter._render(turn, True)[1:3]
        times.append((time.perf_counter() - start) * 1000)
        if counter.windows.cuts:
            raise ValueError("Preflight changed the next request")
    peak = rss()
    ref = counter._render(turn, True)
    got = counter._render(turn, True, counter._encoding(turn, counting=True))
    if ref != got or (n, stats) != ref[1:3] or stats.get("excerpts") != 47:
        raise ValueError("Input IDs, window or budget changed")
    return dict(
        model=name,
        mode=mode,
        laps=laps,
        input=n,
        before=n + stats["saved_tokens"],
        excerpts=stats["excerpts"],
        tokens_equal=True,
        initial_mib=initial,
        peak_mib=peak,
        median_ms=round(statistics.median(times), 3),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=("qwen4", "qwen27"))
    p.add_argument("mode", choices=("full", "split"))
    p.add_argument("--laps", type=int, choices=(3, 5, 9), default=5)
    a = p.parse_args()
    print(json.dumps(measure(a.model, a.mode, a.laps)))
