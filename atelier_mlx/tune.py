"""Paired, synthetic, cold-prefix calibration. No personal data or hosted APIs."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import replace
from statistics import geometric_mean, median

from . import __version__
from .config import home, load_json, packages, policy, pressure, save
from .engine import Engine, noop
from .protocol import CHAT, parse
from .startup import loaded_engine
from .telemetry import timing_window

VERSION = 1
MIN_GAIN = 1.05


def key(spec, hw):
    payload = [__version__, VERSION, spec.identity, hw.public(), packages()]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def path_for(spec):
    return home() / "profiles" / (spec.alias + ".json")


def read_profile(spec, hw):
    p = path_for(spec)
    if not p.exists():
        return None
    data = load_json(p)
    if data.get("key") != key(spec, hw):
        return None
    return data


def choose_plan(
    spec,
    hw,
    context=None,
    output=None,
    prefill=None,
    block=None,
    auto=True,
    *,
    hot_mib=0,
    kv_mib=None,
    kv_bits=16,
    kv_group=64,
):
    plan = policy(
        spec,
        hw,
        context,
        output,
        block,
        prefill,
        hot_mib=hot_mib,
        kv_mib=kv_mib,
        kv_bits=kv_bits,
        kv_group=kv_group,
    )
    profile = read_profile(spec, hw) if auto else None
    if not profile:
        return plan, None
    kind = profile["axis"]
    pick = profile["pick"]
    if spec.draft and kind == "block" and block is None and prefill is None and pick in spec.widths:
        # Retain the independent long-context rule, never extrapolate width 3 there.
        return replace(plan, block=pick), profile
    if not spec.draft and kind == "prefill" and prefill is None and pick in (128, 512, 768, 1024):
        return replace(plan, prefill=pick), profile
    return plan, None


def prompts():
    lines = "\n".join(f"asset-{i:03} / row {i % 3} / pending review" for i in range(48))
    fn = "\n".join(f"def op_{i}(v): return v + {i}" for i in range(48))
    return {
        "table": f"Copy the following rows verbatim, in order. Do not omit any rows.\n{lines}",
        "code": f"Continue this Python listing with 20 more functions in sequence. Include full code.\n{fn}",
    }


def decide(rows, options):
    base = options[0]
    report = []
    for option in options:
        gains = []
        metrics = []
        stable = True
        for label in prompts():

            def part(k, label=label):
                return [r for r in rows if r["load"] == label and r["option"] == k]

            ref, cur = part(base), part(option)
            if not ref or not cur:
                raise ValueError("Incomplete calibration")
            stable &= all(r["same"] and r["output"] >= 8 and r["pressure"] == 1 for r in ref + cur)
            mid = median(r["seconds"] for r in cur)
            gain = median(r["seconds"] for r in ref) / max(mid, 1e-6)
            gains.append(gain)
            metrics.append(
                dict(
                    load=label,
                    relative=round(gain, 4),
                    seconds=round(mid, 4),
                    ttft=round(median(r["ttft_s"] for r in cur), 4),
                    tps=round(median(r["decode_tps"] for r in cur), 2),
                )
            )
        speed = geometric_mean(gains)
        passed = stable and speed >= MIN_GAIN and min(gains) >= 1
        report.append(
            dict(option=option, stable=stable, relative=round(speed, 4), passed=passed, metrics=metrics)
        )
    if not report[0]["stable"]:
        raise ValueError(
            "Reference was unstable, too short or under memory pressure. Previous profile retained"
        )
    valid = [r for r in report if r["passed"]]
    return (max(valid, key=lambda r: r["relative"])["option"] if valid else base), report


def calibrate(spec, hw, repeat=2, notify=noop, make_engine=Engine):
    axis = "block" if spec.draft else "prefill"
    ref = policy(spec, hw, 2048, 64, block=1)
    options = list(spec.widths) if spec.draft else [ref.prefill, 128, 1024]
    rows = []
    pin = {}
    with loaded_engine(spec, ref, make_engine) as engine, timing_window() as system:
        for label, prompt in prompts().items():
            turn = parse(
                CHAT,
                {"messages": [dict(role="user", content=prompt)], "temperature": 0, "max_tokens": 40},
                spec,
                ref,
            )
            # Preheat each code path separately. The measured windows all start with empty KV.
            for lap in range(repeat + 1):
                for opt in options[::-1] if lap and lap % 2 == 0 else options:
                    if pressure() != 1:
                        raise ValueError("Memory pressure changed. No calibration written")
                    engine.reset()
                    engine.policy = replace(ref, **{axis: opt})
                    result = engine.run(turn, keep_tokens=True)
                    s = result.stats
                    if s["reused"] != 0 or not result.token_ids:
                        raise ValueError("Expected fresh model output")
                    if lap == 0:
                        notify(label, lap, axis, opt, None)
                        continue
                    pin.setdefault(label, result.token_ids)
                    row = dict(
                        load=label,
                        option=opt,
                        lap=lap,
                        same=result.token_ids == pin[label],
                        pressure=pressure(),
                        **{
                            k: s[k]
                            for k in ("input", "output", "seconds", "ttft_s", "decode_tps", "peak_mib")
                        },
                    )
                    rows.append(row)
                    notify(label, lap, axis, opt, row)
    if system["timing_unstable"]:
        raise ValueError("Unstable or missing memory counters. No calibration written")
    pick, report = decide(rows, options)
    profile = dict(
        schema=VERSION,
        key=key(spec, hw),
        when=time.time(),
        axis=axis,
        pick=pick,
        baseline=options[0],
        repeats=repeat,
        report=report,
        rows=rows,
    )
    save(path_for(spec), profile)
    return profile
