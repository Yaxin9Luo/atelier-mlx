"""Time in-chunk cooperative checks on real hybrid prefill graphs.

One 16-layer section is resident at a time. Hidden activations pass through
all sections in order. Timings cover graph construction through cache eval,
excluding loading, comparisons and materializing the final hidden output for
the next section. Never add the sections up to predict service latency.
"""

from __future__ import annotations

import argparse
import json
import time

from atelier_mlx.backends.vision import settle_prefill
from atelier_mlx.cache import state_position
from atelier_mlx.config import MIB, Hardware, require_runtime, resolve
from atelier_mlx.memory import read_vm
from atelier_mlx.snapshots import pack
from atelier_mlx.telemetry import device_lock

if __package__:
    from .check_tiled import equal_pairs
else:
    from check_tiled import equal_pairs


def section(lm, x, z, position, group, check):
    import mlx.core as mx

    check()
    output = []
    k = lm.make_cache()
    times = []

    def mark():
        times.append(time.perf_counter())
        check()

    mx.eval(z, position)
    start = time.perf_counter()
    lm.model(
        x,
        inputs_embeds=z,
        cache=k,
        position_ids=position,
        capture_layer_ids=[len(k) - 1],
        hidden_sink=output,
    )
    settle_prefill(k, mx.eval, mark if group else None, group=group or len(k))
    times.append(time.perf_counter())
    if len(output) != 1 or state_position(k) != x.shape[1]:
        raise ValueError("Unfinished slice")
    gaps = [b - a for a, b in zip([start] + times[:-1], times, strict=True)]
    tensors = pack(k, x.shape[1])
    mx.eval(output, tensors)
    return (
        output[0],
        tensors,
        dict(
            group=group,
            points=len(times),
            total_ms=round(1000 * (times[-1] - start), 3),
            longest_ms=round(max(gaps) * 1000, 3),
        ),
    )


def compare(lm, x, z, position, check, repeats):
    import mlx.core as mx

    depth = len(lm.layers)
    if depth != 16:
        raise ValueError("Expected groups of sixteen layers")
    # Warm this group before timing, including attention and GDN kernels.
    for layer in lm.layers:
        mx.eval(layer.parameters())
        check()
    expected, baseline, _ = section(lm, x, z, position, 8, check)
    rows = []
    for lap in range(repeats):
        for width in (0, 8, 4) if not lap % 2 else (4, 8, 0):
            hidden, states, r = section(lm, x, z, position, width, check)
            if states.keys() != baseline.keys():
                raise ValueError("Changed layout")
            n = equal_pairs([(expected, hidden), *((states[k], baseline[k]) for k in states)])
            rows.append(dict(lap=lap + 1, checked=n, **r))
            del hidden, states
    return expected, rows


def run(alias, length, repeats):
    spec, hw = resolve(alias), Hardware.detect()
    require_runtime(spec, hw)
    if not spec.vision or spec.bits != 4:
        raise ValueError("Use the dense 4-bit hybrid model")
    before = read_vm()
    if not before or before.pressure != 1 or before.reclaimable < 14336:
        raise RuntimeError("Wait for normal pressure and more than 14 GiB free plus file-backed")
    import mlx.core as mx
    from mlx_vlm.utils import load_model

    def check():
        sample = read_vm()
        if (
            not sample
            or sample.pressure != 1
            or sample.swapped != before.swapped
            or sample.reclaimable < 6144
        ):
            raise RuntimeError("Changing memory conditions")

    with device_lock():
        mx.set_cache_limit(128 * MIB)
        mx.set_memory_limit(7168 * MIB)
        lm = load_model(spec.path, lazy=True).language_model
        lm.eval()
        remaining = list(reversed(lm.layers))
        if len(remaining) != 64 or any(
            layer.is_linear != bool((i + 1) % 4) for i, layer in enumerate(lm.layers)
        ):
            raise ValueError("Expected the 64-layer decoder with attention every fourth layer")
        x = mx.array([[(i * 71 + 497) % 19990 for i in range(length)]])
        pos = mx.broadcast_to(mx.arange(length)[None, None, :], (3, 1, length))
        z = lm.model.embed_tokens(x)
        mx.eval(z)
        for first in range(0, 64, 16):
            lm.model.layers = [remaining.pop() for _ in range(16)]
            z, rows = compare(lm, x, z, pos, check, repeats)
            for row in rows:
                print(json.dumps(dict(first=first, length=length, **row)), flush=True)
            lm.model.layers = []
            mx.clear_cache()
            check()
        print(
            json.dumps(
                dict(
                    matched=True,
                    positions=length,
                    depth=64,
                    peak_mib=round(mx.get_peak_memory() / MIB, 1),
                    swap_mib=read_vm().swapped - before.swapped,
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("--length", type=int, choices=(128, 256, 512, 768), default=768)
    p.add_argument("--laps", type=int, choices=(2, 4), default=2)
    args = p.parse_args()
    run(args.model, args.length, args.laps)
