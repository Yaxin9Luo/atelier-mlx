"""Check the opt-in verifier on Metal without a full resident model.

Default: synthetic projection and recurrent checks on both dtypes. With
a model alias: replay accepted, rejected and aborted draft blocks, passing
their activations through four real layers at a time. Exposure is limited
to the local weights. No code generation, endpoint or service timing.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time

from atelier_mlx.backends import recurrent, tiles
from atelier_mlx.backends.target_math import verifier
from atelier_mlx.cache import attention_format, state_position
from atelier_mlx.config import MIB, Hardware, require_runtime, resolve
from atelier_mlx.memory import read_vm
from atelier_mlx.snapshots import pack
from atelier_mlx.telemetry import device_lock

# Paired widths, retained input positions. Aborts include no accepted token.
PATH = (
    (3, 1),
    (3, 2),
    (3, 3),
    (5, 0),
    (5, 4),
    (5, 5),
    (8, 1),
    (8, 4),
    (8, 8),
    (11, 10),
    (16, 0),
    (16, 1),
    (16, 15),
    (16, 16),
    (3, 2),
)


def equal_pairs(pairs):
    import mlx.core as mx

    flags = []
    for a, b in pairs:
        if a is None or b is None:
            if a is not b:
                raise ValueError("Missing state")
            continue
        if a.dtype != b.dtype or a.shape != b.shape:
            raise ValueError("Shape or dtype mismatch")
        flags.append(mx.array_equal(a, b))
    mx.eval(flags)
    for i, ok in enumerate(flags):
        if not ok.item():
            raise ValueError(f"Changed tensor {i}")
    return len(flags)


def synthetic(check):
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_vlm.models.cache import ArraysCache
    from mlx_vlm.models.qwen3_5.gated_delta import gated_delta_update

    stats = {}
    reference = verifier()
    projections = states = 0
    for dtype in (mx.bfloat16, mx.float16):
        for k, sizes in ((512, [88]), (1536, [512, 64]), (1024, [256, 128, 48, 48])):
            layers = []
            for size in sizes:
                layer = nn.QuantizedLinear(k, size, group_size=64, bits=4, bias=False)
                layer.set_dtype(dtype)
                layers.append(layer)
            for width in range(3, 17):
                check()
                x = mx.random.normal((1, width, k * 2), dtype=dtype)[..., ::2]
                got = tiles.project(layers, x)
                if got is None:
                    raise ValueError("Expected a projection")
                ref = reference._linears(layers, x)
                projections += equal_pairs(zip(got, ref, strict=True))
            for bad in (x[:, :2], x.astype(mx.float32), mx.concatenate([x, x])):
                if tiles.project(layers, bad) is not None:
                    raise ValueError("Unexpected Metal dispatch")
        for width in range(3, 17):
            check()
            q, k, v, a, b = (
                mx.random.normal((1, width, *dims), dtype=dtype)
                for dims in ((2, 128), (2, 128), (8, 128), (8,), (8,))
            )
            args = (
                q / 128,
                k / 12,
                v,
                a,
                b,
                mx.random.normal((8,)),
                mx.random.normal((8,), dtype=dtype),
            )
            for initial in (None, mx.random.normal((1, 8, 128, 128))):
                for keep in range(width + 1):
                    left, right = ArraysCache(2), ArraysCache(2)
                    for c in (left, right):
                        c[1] = initial
                        c.start_speculation(width)
                    baseline, end = gated_delta_update(*args, cache=left)
                    result = recurrent.transition(*args, right, stats)
                    states += equal_pairs(((baseline, result), (end, right[1])))
                    for c in (left, right):
                        c.commit_speculation([keep])
                    states += equal_pairs(((left[1], right[1]),))
    return dict(projections=projections, states=states, **stats)


def block(lm, decoder, cache, x, z, position, keep):
    import mlx.core as mx

    offset = state_position(cache)
    out = decoder.verify(
        lm,
        x,
        cache=cache,
        inputs_embeds=z,
        position_ids=position,
        capture_layer_ids=[3],
        skip_logits=True,
    )
    with out.gdn_states as transaction:
        result = out.hidden_states[0]
        mx.eval(result)
        if keep:
            transaction.commit([keep])
    if state_position(cache) != offset + keep or any(getattr(c, "is_speculating", False) for c in cache):
        raise ValueError("Uncommitted verification state")
    return result


def layer_group(lm, pair, arrays, hidden, bits, check):
    import mlx.core as mx

    caches = [attention_format(lm.make_cache(), bits) for _ in pair]
    offset = 0
    saved = []
    compared = 0
    for i, (x, z) in enumerate(zip(arrays, hidden, strict=True)):
        check()
        length = x.shape[1]
        positions = mx.broadcast_to(mx.arange(offset, offset + length)[None, None, :], (3, 1, length))
        keep = PATH[i - 1][1] if i else length
        values = []
        for decoder, cache in zip(pair, caches, strict=True):
            if i:
                values.append(block(lm, decoder, cache, x, z, positions, keep))
            else:
                sink = []
                lm.model(
                    x,
                    inputs_embeds=z,
                    cache=cache,
                    position_ids=positions,
                    capture_layer_ids=[3],
                    hidden_sink=sink,
                )
                values.append(sink[0])
        offset += keep
        left, right = (pack(c, offset) for c in caches)
        if left.keys() != right.keys():
            raise ValueError("Inconsistent cache layouts")
        compared += equal_pairs([tuple(values), *((left[k], right[k]) for k in left)])
        saved.append(values[0])
    return saved, compared


def replay(spec, bits, check):
    import mlx.core as mx
    from mlx_lm.utils import load_tokenizer
    from mlx_vlm.utils import load_model

    from scripts.measure_lookup import SNIPPET

    tok = load_tokenizer(spec.path)
    prompt = tok.encode("Fix the threshold.\n" + SNIPPET, add_special_tokens=False)
    source = tok.encode(SNIPPET.replace("delay > 3", "delay >= 3"), add_special_tokens=False)
    arrays = [mx.array([prompt])]
    cursor = 0
    for width, keep in PATH:
        span = source[cursor : cursor + width]
        if len(span) != width:
            raise ValueError("The local fixture requires a longer suffix")
        # Deliberate wrong guesses. They must not leak into the next commit.
        arrays.append(mx.array([[v if i < keep else 8 + i for i, v in enumerate(span)]]))
        cursor += keep
    lm = load_model(spec.path, lazy=True).language_model
    lm.eval()
    remaining = list(reversed(lm.layers))
    depth = len(remaining)
    if depth % 4 or any(layer.is_linear != bool((i + 1) % 4) for i, layer in enumerate(lm.layers)):
        raise ValueError("Unexpected layer layout")
    stats = {}
    pair = [verifier(), verifier("tiled", stats=stats)]
    hidden = [lm.model.embed_tokens(x) for x in arrays]
    mx.eval(hidden)
    count = 0
    for _ in range(depth // 4):
        lm.model.layers = [remaining.pop() for _ in range(4)]
        hidden, compared = layer_group(lm, pair, arrays, hidden, bits, check)
        count += compared
        lm.model.layers = []
        mx.clear_cache()
    check()
    heads = 0
    if not lm.args.tie_word_embeddings:
        for h in hidden[1:]:
            normalized = lm.model.norm(h)
            heads += equal_pairs([tuple(d._linear(lm.lm_head, normalized) for d in pair)])
    if not all(stats.get(key) for key in ("tiled_calls", "gdn_blocks", "gdn_replays")):
        raise ValueError("Expected projections and partial state recovery")
    return dict(
        bits=bits,
        depth=depth,
        prefix=len(prompt),
        rounds=len(PATH),
        aborted=sum(not keep for _, keep in PATH),
        retained=cursor,
        tensors=count,
        heads=heads,
        **stats,
    )


def time_first_group(spec, check, reverse):
    """Warm verifier latency only, ending at the first attention layer."""
    import mlx.core as mx
    from mlx_vlm.utils import load_model

    lm = load_model(spec.path, lazy=True).language_model
    lm.model.layers = lm.layers[:4]
    lm.eval()
    if [layer.is_linear for layer in lm.layers] != [True, True, True, False]:
        raise ValueError("Expected a group of three GDN layers followed by attention")
    mx.eval(lm.model.parameters())
    widths = (3, 5, 8, 11, 16)
    for width in reversed(widths) if reverse else widths:
        check()
        stats = {}
        decoders = (verifier(), verifier("tiled", stats=stats))
        caches = [lm.make_cache(), lm.make_cache()]
        for cache in caches:
            lm(mx.arange(51)[None, :] + 52, cache=cache, skip_logits=True)
            mx.eval([c.state for c in cache])
        times = [[], []]
        peaks = [0, 0]
        count = 0
        for lap in range(-1, 20):
            check()
            keep = (width, width, width // 2, width, 1)[lap % 5]
            x = mx.arange(width)[None, :] + 72 + lap * 16
            pos = state_position(caches[0])
            p = mx.broadcast_to(mx.arange(pos, pos + width)[None, None, :], (3, 1, width))
            mx.eval(x, p)
            snapshots = {}
            for j in (0, 1) if bool(lap % 2) == reverse else (1, 0):
                cache = caches[j]
                mx.reset_peak_memory()
                active = mx.get_active_memory()
                start = time.perf_counter()
                out = block(lm, decoders[j], cache, x, None, p, keep)
                mx.eval([c.state for c in cache])
                duration = (time.perf_counter() - start) * 1000
                if lap >= 0:
                    times[j].append(duration)
                    peaks[j] = max(peaks[j], mx.get_peak_memory() - active)
                snapshots[j] = [out, *pack(cache, pos + keep).values()]
            count += equal_pairs(zip(snapshots[0], snapshots[1], strict=True))
            del snapshots
        if not stats.get("tiled_calls") or not stats.get("gdn_replays"):
            raise ValueError("An accelerated path was skipped")
        for j in (0, 1):
            print(
                json.dumps(
                    dict(
                        reverse=int(reverse),
                        width=width,
                        tiled=j,
                        layers=4,
                        pairs=len(times[j]),
                        tensors=count,
                        median_ms=round(statistics.median(times[j]), 4),
                        mean_ms=round(statistics.mean(times[j]), 4),
                        wins=sum(x < y for x, y in zip(times[j], times[1 - j], strict=True)),
                        extra_mib=round(peaks[j] / MIB, 2),
                    )
                ),
                flush=True,
            )
        mx.clear_cache()


def run(model, bits, *, timing=False, reverse=False):
    import mlx.core as mx

    spec = resolve(model) if model else None
    if spec:
        require_runtime(spec, Hardware.detect())
        if not spec.vision or spec.bits != 4:
            raise ValueError("Select a registered 4-bit Qwen hybrid")
    before = read_vm()
    if not before or before.pressure != 1 or before.reclaimable < (10240 if spec else 4096):
        raise RuntimeError("Need normal pressure and memory headroom")

    def check():
        vm = read_vm()
        if not vm or vm.pressure != 1 or vm.reclaimable < 3072 or vm.swapped != before.swapped:
            raise RuntimeError("Memory conditions changed")

    with device_lock():
        mx.random.seed(5281)
        mx.set_cache_limit(128 * MIB)
        mx.set_memory_limit(4096 * MIB)
        if timing:
            time_first_group(spec, check, reverse)
            check()
            return
        data = replay(spec, bits, check) if spec else synthetic(check)
        check()
        print(
            json.dumps(
                dict(
                    **data,
                    peak_mib=round(mx.get_peak_memory() / MIB, 1),
                    swap_mib=read_vm().swapped - before.swapped,
                )
            )
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", nargs="?")
    p.add_argument("--bits", type=int, choices=(16, 8, 4), default=16)
    p.add_argument(
        "--time-first-group",
        action="store_true",
        help="Time four layers only, using fixed inputs and native KV",
    )
    p.add_argument("--reverse", action="store_true", help="Reverse timing order for a second sweep")
    a = p.parse_args()
    if a.time_first_group and (not a.model or a.bits != 16):
        p.error("Timing requires a model alias and 16-bit KV")
    if a.reverse and not a.time_first_group:
        p.error("--reverse requires --time-first-group")
    if a.bits != 16 and not a.model:
        p.error("KV precision checks require a model")
    run(a.model, a.bits, timing=a.time_first_group, reverse=a.reverse)
