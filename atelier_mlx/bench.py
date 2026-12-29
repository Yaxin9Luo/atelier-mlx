"""Short, paired same-model latency checks on public synthetic inputs.

Opposite cold-reference orders on adjacent laps reduce order effects. Keep
only counters and a Boolean for ID agreement, never the generated text or IDs.
"""

from __future__ import annotations

import time
from statistics import median

from .config import pressure
from .engine import Engine, noop
from .protocol import CHAT, parse
from .startup import loaded_engine
from .telemetry import run_id, sanitize, timing_window

CAP = 96


def synthetic(index):
    lines = "\n".join(f"row {i:03} | tile {i % 7} | sample {i % 13:02}" for i in range(144))
    start = (17, 58)[index]
    return f"Copy rows from this table without a heading.\n{lines}\nCopy exactly 25 consecutive rows starting from row {start:03}. Retain the exact formatting."


def summarize(rows, *, stable=True):
    result = []
    for case, reference in (("repeat", "cold"), ("suffix", "control")):
        fresh = [r for r in rows if r["scenario"] == reference]
        warm = [r for r in rows if r["scenario"] == case]
        if not warm or len(fresh) != len(warm):
            raise ValueError("Incomplete benchmark")
        pairs = list(zip(fresh, warm, strict=True))
        hits = sum(r["reused"] for r in warm)
        total = sum(r["input"] for r in warm)
        same = sum(r["exact"] for r in warm)
        # If any pair disagrees, keep its diagnostics but don't advertise a speedup.
        valid = (
            stable
            and same == len(pairs)
            and all(
                a["input"] == b["input"]
                and a["output"] == b["output"] >= 16
                and a["reused"] == 0
                and b["reused"] > 0
                and a["ttft_s"] > 0
                and b["ttft_s"] > 0
                for a, b in pairs
            )
        )
        result.append(
            dict(
                scenario=case,
                count=len(pairs),
                matched=same,
                valid=valid,
                positions=hits,
                total=total,
                cold_s=median(r["ttft_s"] for r in fresh),
                warm_s=median(r["ttft_s"] for r in warm),
                paired=median(a["ttft_s"] / b["ttft_s"] for a, b in pairs) if valid else None,
                overall=median(a["seconds"] / b["seconds"] for a, b in pairs) if valid else None,
            )
        )
    return result


def benchmark(spec, hw, plan, repeat=2, profile=None, notify=noop, make_engine=Engine):
    def check():
        if pressure() != 1:
            raise RuntimeError("Memory pressure changed. Benchmark stopped")

    check()
    options = dict(temperature=0, top_p=1, max_tokens=CAP, seed=140)
    turns = [
        parse(
            CHAT,
            dict(options, messages=[dict(role="user", content=synthetic(i))]),
            spec,
            plan,
            scope="benchmark",
        )
        for i in (0, 1)
    ]
    info = dict(
        schema=1,
        id=run_id(),
        model=spec.public(),
        hardware=hw.public(),
        policy=plan.public(),
        mode="off",
        capacity=0,
        tuned=bool(profile),
        since=time.time(),
    )
    if profile:
        info["calibration"] = {k: profile[k] for k in ("axis", "pick", "baseline", "report")}
    rows = []
    with loaded_engine(spec, plan, make_engine) as engine:
        # The short startup probe handles first allocation, not this workload's
        # chunk shapes. Keep the workload warm-up out of measured windows too.
        engine.reset()
        engine.run(turns[0])
        check()
        with timing_window() as system:
            for lap in range(repeat):
                i = lap % 2
                trial = {}
                for scenario, index in (
                    ("cold", i),
                    ("repeat", i),
                    ("suffix", 1 - i),
                    ("control", 1 - i),
                ):
                    if scenario in ("cold", "control"):
                        engine.reset()
                    at = time.time()
                    result = engine.run(turns[index], keep_tokens=True)
                    check()
                    if not result.token_ids:
                        raise ValueError("No generated token IDs in benchmark")
                    trial[scenario] = result.token_ids
                    row = sanitize(
                        dict(
                            result.stats,
                            scenario=scenario,
                            at=at,
                            id=len(rows) + 1,
                            route=CHAT,
                            wait_s=0,
                            status=200,
                            mode="off",
                        )
                    )
                    rows.append(row)
                    notify(lap + 1, row)
                rows[-3]["exact"] = int(trial["cold"] == trial["repeat"])
                rows[-2]["exact"] = int(trial["control"] == trial["suffix"])
    info["benchmark"] = summarize(rows, stable=not system["timing_unstable"])
    return dict(
        info=info,
        state="replay",
        total=len(rows),
        record=True,
        write_error=False,
        waiting=0,
        current=None,
        rows=rows,
        system=system,
    )
