"""Compare native and reserved MLX-LM text KV growth with the same model.

The control disables only the layer-at-a-time reservation, in this process.
Both strategies start cold and then append one more build report. Exact retry
visits the stored prefix and a deep rewind checks reuse after shrinking it.
"""

from __future__ import annotations

import argparse
import json
from contextlib import nullcontext
from dataclasses import replace
from unittest.mock import patch

from atelier_mlx.config import Hardware, policy, require_runtime, resolve
from atelier_mlx.engine import Engine
from atelier_mlx.protocol import MESSAGE, parse
from atelier_mlx.startup import loaded_engine
from atelier_mlx.telemetry import device_lock, sample, sanitize, timing_window

if __package__:
    from .check_context import EXPECTED, INSPECT, trace
else:
    from check_context import EXPECTED, INSPECT, trace


def compare(alias, lines, bits, prefill, laps):
    hw = Hardware.detect()
    spec = resolve(alias)
    require_runtime(spec, hw)
    if spec.vision:
        raise ValueError("Use a text-only Qwen3 alias")
    plan = replace(policy(spec, hw, 16384, 512, prefill=prefill), kv_bits=bits)

    def turn(count, length):
        return parse(
            MESSAGE,
            dict(messages=trace(count, length), tools=[INSPECT], max_tokens=16, temperature=0, top_p=1),
            spec,
            plan,
        )

    sequence = [
        ("cold", turn(1, lines)),
        ("append", turn(2, lines)),
        ("retry", turn(2, lines)),
        ("rewind", turn(1, 25)),
    ]
    before = sample()
    if before.get("pressure") != 1 or "swap_mib" not in before:
        raise RuntimeError("No memory baseline")
    refs = {}
    with device_lock(), loaded_engine(spec, plan, Engine) as engine, timing_window() as system:
        for lap in range(laps):
            for reserve in (False, True) if not lap % 2 else (True, False):
                engine.reset()
                control = patch("atelier_mlx.backends.text.grow_text", return_value=plan.context)
                with nullcontext() if reserve else control:
                    for group, action in sequence:
                        vm = sample()
                        if vm.get("pressure") != 1 or vm.get("swap_mib") != before["swap_mib"]:
                            raise RuntimeError("Device pressure during growth trial")
                        result = engine.run(action, keep_tokens=True)
                        rec = sanitize(result.stats)
                        labels = (result.token_ids, rec["input"], rec["reused"], rec["output"])
                        if refs.setdefault(group, labels) != labels:
                            raise RuntimeError("Reservation changed tokens or reuse")
                        if group == "retry" and rec["reused"] + 1 != rec["input"]:
                            raise RuntimeError("Retry missed active prefix")
                        if group == "rewind" and rec.get("reclaimed_mib", 0) <= 0:
                            raise RuntimeError("Rewind did not release physical rows")
                        answer = "".join(v.get("text", "") for v in result.parts).strip()
                        print(
                            json.dumps(
                                dict(
                                    group=group,
                                    lap=lap + 1,
                                    reserved=reserve,
                                    bits=bits,
                                    matched=True,
                                    correct=answer == EXPECTED,
                                    **rec,
                                )
                            ),
                            flush=True,
                        )
    print(json.dumps(dict(complete=True, **system)), flush=True)
    return not system["timing_unstable"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", nargs="?", default="qwen4")
    p.add_argument("--lines", type=int, default=250)
    p.add_argument("--bits", type=int, choices=(16, 8, 4), default=16)
    p.add_argument("--prefill", type=int, choices=(128, 256, 512, 1024), default=512)
    p.add_argument("--laps", type=int, choices=(1, 2, 4), default=2)
    a = p.parse_args()
    if not 150 <= a.lines <= 480:
        p.error("Use 150–480 lines per report")
    if not compare(a.model, a.lines, a.bits, a.prefill, a.laps):
        raise SystemExit(1)
