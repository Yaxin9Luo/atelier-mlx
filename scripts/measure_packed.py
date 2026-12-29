"""A/B affine attention on the real local engine and a long build history.

Cold requests rebuild each arm from scratch. The next identical requests
time decode after a prompt hit. The numerical path can change the answer,
so log strict task success as well as token equality. No user files, model
outputs, credentials or external services.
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
    from .check_context import EXPECTED, INSPECT, trace
    from .measure_lookup import observe, payload, tasks
else:
    from check_context import EXPECTED, INSPECT, trace
    from measure_lookup import observe, payload, tasks


def fixture(case, lines):
    history = trace(1, lines)
    if case == "recall":
        return dict(
            system="Answer user questions based on the recorded build results.",
            tools=[INSPECT],
            messages=history,
            max_tokens=32,
        )
    job = tasks()[case]
    history[0]["content"] = "Inspect build step 1, then wait for my next request."
    history.pop()
    history.append(dict(role="assistant", content="Inspected."))
    job["messages"] = history + job["messages"]
    job["tools"] = [INSPECT, *job.get("tools", [])]
    job["max_tokens"] = 256
    return job


def run(a):
    spec = resolve(a.model)
    hw = Hardware.detect()
    require_runtime(spec, hw)
    plan = policy(spec, hw, 16384, 512, block=a.block, prefill=512)
    if spec.draft and spec.draft_kind != "mtp":
        raise ValueError("Use a text or MTP target")
    first = sample()
    records = []
    passed = True

    def guard():
        now = sample()
        if now.get("pressure") != 1 or now.get("swap_mib") != first.get("swap_mib"):
            raise RuntimeError("Unstable memory, interrupted comparison")

    guard()
    with device_lock(), loaded_engine(spec, plan, Engine) as engine, timing_window() as system:
        for i in range(a.rounds):
            for case in a.case:
                turn = parse(
                    MESSAGE,
                    dict(**fixture(case, a.lines), temperature=0, top_p=1, seed=194),
                    spec,
                    plan,
                )
                for bits in a.bits:
                    reference = None
                    for grouped in (True, False) if i % 2 else (False, True):
                        engine.reset()
                        engine.policy = replace(plan, kv_bits=bits, grouped_kv=grouped)
                        cold = None
                        for n in range(a.retry + 1):
                            guard()
                            answer = engine.run(turn, keep_tokens=True)
                            reference = reference or answer
                            cold = cold or answer
                            info = sanitize(answer.stats)
                            if case == "recall":
                                text = "".join(p.get("text", "") for p in answer.parts)
                                outcome = dict(strict=text.strip() == EXPECTED)
                            else:
                                outcome = observe(case, answer)
                            hit = info["reused"] == (info["input"] - 1 if n else 0)
                            executed = bool(info.get("grouped_calls")) == grouped
                            stable = cold.token_ids == answer.token_ids
                            row = dict(
                                case=case,
                                bits=bits,
                                round=i + 1,
                                retry=n,
                                grouped=grouped,
                                cache_ok=hit,
                                kernel_ok=executed,
                                stable=stable,
                                first_grouped=bool(i % 2),
                                same=reference.token_ids == answer.token_ids,
                                payload_same=payload(reference) == payload(answer),
                                **outcome,
                                **info,
                            )
                            print(json.dumps(row), flush=True)
                            if not (hit and executed and stable):
                                raise RuntimeError("Cache, route or deterministic retry mismatch")
                            passed &= outcome.get("strict", False)
                            records.append(row)
        guard()
    matched = all(r["same"] and r["payload_same"] for r in records)
    print(json.dumps(dict(strict=passed, matched=matched, rows=len(records), **system)))
    return passed and matched and not system["timing_unstable"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("--lines", type=int, choices=range(38, 1001), metavar="38..1000", default=250)
    p.add_argument("--bits", type=int, choices=(4, 8), nargs="+", default=[4, 8])
    p.add_argument(
        "--case",
        choices=("recall", "rewrite", "small", "full"),
        nargs="+",
        default=["recall", "rewrite"],
    )
    p.add_argument("--rounds", type=int, choices=(1, 2, 4), default=1)
    p.add_argument("--retry", type=int, choices=(1, 2, 3, 4), default=1)
    p.add_argument("--block", type=int)
    a = p.parse_args()
    if not run(a):
        raise SystemExit(1)
