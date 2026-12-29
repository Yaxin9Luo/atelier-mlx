"""Compare grouped decode with the pinned MLX 0.33 implementation independently of model weights. No prompts or files."""

from __future__ import annotations

import argparse
import json
import statistics
import time

from atelier_mlx.backends.packed import SHAPES, attention, dispatch, key_scores, value_sum
from atelier_mlx.config import MIB
from atelier_mlx.memory import read_vm
from atelier_mlx.telemetry import device_lock


def measure(shape, size, bits, dtype, laps, *, extreme=False, group=64, rows=1):
    import mlx.core as mx
    from mlx_lm.models.base import quantized_scaled_dot_product_attention as ordinary

    heads, groups, width = shape
    vm = read_vm()
    if not vm or vm.pressure != 1 or vm.reclaimable < 4096:
        raise RuntimeError("Insufficient headroom for synthetic attention")

    def packed():
        # Leave non-contiguous head and row strides, including the last partial page.
        values = mx.random.normal((1, groups, size + 43, width), dtype=dtype)
        data = mx.quantize(values, group_size=group, bits=bits)
        return tuple(t[:, :, :size] for t in data)

    query = mx.random.normal((1, 3, heads, width), dtype=dtype).swapaxes(1, 2)[:, :, 1 : 1 + rows]
    if extreme:
        query = query * 50
    keys, values = packed(), packed()
    mask = None
    if rows > 1:
        mask = (
            mx.arange(size)[None, None, None, :]
            < (mx.arange(rows) + size - rows + 1)[None, None, :, None]
        )
    scale = width**-0.5
    mx.eval(query, keys, values)

    def old():
        return ordinary(
            mx.array(query), keys, values, scale=scale, mask=mask, bits=bits, group_size=group
        )

    def new():
        return attention(query, keys, values, bits=bits, scale=scale, mask=mask, group=group)

    reference = mx.quantized_matmul(
        (query * scale).reshape(1, groups, heads // groups, rows, width),
        *(t[:, :, None] for t in keys),
        transpose=True,
        group_size=group,
        bits=bits,
    ).reshape(1, heads, rows, size)
    scores = key_scores(query * scale, keys, bits, group)
    if not mx.array_equal(reference, scores).item():
        raise AssertionError(f"Grouped key scores differ at {shape=} {size=} {bits=} {dtype=}")
    # Separately check value reduction on non-contiguous weights with no
    # softmax to hide low-order differences. Include odd lengths and strides.
    w = mx.random.normal((1, groups, heads // groups, rows, size * 2), dtype=dtype)[..., ::2]
    expected = mx.quantized_matmul(
        w, *(v[:, :, None] for v in values), transpose=False, group_size=group, bits=bits
    )
    got = value_sum(w, values, bits, group)
    if not mx.array_equal(expected, got.reshape(expected.shape)).item():
        raise AssertionError(f"Value reduction differs at {shape=} {size=} {bits=} {dtype=}")
    if not mx.array_equal(old(), new()).item():
        raise AssertionError(f"Grouped attention differs at {shape=} {size=} {bits=} {dtype=}")
    del reference, scores

    dur = [[], []]
    if laps:
        for lap in range(laps + 2):
            for arm in [1, 0] if lap % 2 else [0, 1]:
                start = time.perf_counter()
                results = [(old, new)[arm]() for _ in range(4)]
                mx.eval(results)
                ms = (time.perf_counter() - start) * 250
                if lap >= 2:
                    dur[arm].append(ms)
                del results

    result = dict(
        heads=heads,
        rows=rows,
        dim=width,
        positions=size,
        bits=bits,
        group=group,
        dtype=str(dtype).split(".")[-1],
        extreme=extreme,
        scores_equal=True,
        values_equal=True,
        attention_equal=True,
        laps=laps,
    )
    if laps:
        result.update(
            mlx_ms=round(statistics.median(dur[0]), 5), grouped_ms=round(statistics.median(dur[1]), 5)
        )
    print(json.dumps(result), flush=True)


def guard():
    import mlx.core as mx
    from mlx_lm.models import qwen3
    from mlx_lm.models.cache import QuantizedKVCache

    q = mx.zeros((1, 32, 1, 128), dtype=mx.bfloat16)
    cache = QuantizedKVCache(group_size=64, bits=4)
    values = mx.zeros((1, 8, 512, 128), dtype=mx.bfloat16)
    k, v = cache.update_and_fetch(values, values)
    kwargs = dict(bits=4, scale=128**-0.5, mask=None)
    for change in (dict(bits=8), dict(scale=0.5), dict(mask=mx.array(True)), dict(mask="padded")):
        assert attention(q, k, v, **(kwargs | change)) is None
    assert attention(q, k[:-1], v, **kwargs) is None
    assert attention(q, v, tuple(x[:, :, :-1] for x in k), **kwargs) is None
    assert attention(q, tuple(x[:, :, :511] for x in k), v, **kwargs) is None
    assert attention(q[:, :31], k, v, **kwargs) is None
    assert attention(mx.concatenate([q, q], axis=2), k, v, **kwargs) is None
    assert attention(q, k, v, **(kwargs | dict(mask=mx.ones((1, 1, 1, 512))))) is None
    assert attention(q, k, v, **(kwargs | dict(mask=mx.array([True])))) is None
    mask = mx.arange(512)[None, None, None, :] > 187
    assert attention(q, k, v, **(kwargs | dict(mask=mask))) is not None
    assert attention(q.astype(mx.float32), k, v, **kwargs) is None
    table = {}
    original = qwen3.scaled_dot_product_attention
    try:
        with dispatch(False, 4, table):
            call = qwen3.scaled_dot_product_attention
            r = call(q, k, v, cache=cache, scale=kwargs["scale"], mask=None)
            assert mx.all(r == 0).item() and table == dict(grouped_calls=1)
            raise ConnectionAbortedError
    except ConnectionAbortedError:
        assert qwen3.scaled_dot_product_attention is original
    from mlx_vlm.models.qwen3_5 import language, speculative_verifier

    original = language.scaled_dot_product_attention
    verify = speculative_verifier.scaled_dot_product_attention
    with dispatch(True, 4, table):
        assert language.scaled_dot_product_attention is not original
        assert speculative_verifier.scaled_dot_product_attention is not verify
    assert original is language.scaled_dot_product_attention
    assert verify is speculative_verifier.scaled_dot_product_attention
    assert not dispatching_after_close(original, language)


def dispatching_after_close(original, language):
    from atelier_mlx.backends.packed import stream

    it = stream(iter((1, 2)), True, 4, {})
    assert next(it) == 1
    it.close()
    return original is not language.scaled_dot_product_attention


def main(laps, group=64, rows=1):
    import mlx.core as mx

    with device_lock():
        mx.set_cache_limit(160 * MIB)
        mx.random.seed(63281)
        guard()
        for shape in SHAPES:
            for bits in (4, 8):
                for dtype in (mx.bfloat16, mx.float16):
                    for size in (
                        512,
                        519,
                        997,
                        1023,
                        1024,
                        1025,
                        1667,
                        2047,
                        4159,
                        8191,
                        8192,
                        8193,
                        16951,
                        32770,
                        65037,
                        131072,
                    ):
                        measure(
                            shape,
                            size,
                            bits,
                            dtype,
                            0,
                            group=group,
                            rows=rows,
                            extreme=size in (997, 2047, 32770),
                        )
                        mx.clear_cache()
                if laps:
                    for size in (4096, 16387, 32768):
                        measure(shape, size, bits, mx.bfloat16, laps, group=group, rows=rows)
                        mx.clear_cache()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--laps", type=int, choices=range(0, 21), default=0)
    p.add_argument("--kv-group", type=int, choices=(32, 64), default=64)
    p.add_argument("--rows", type=int, choices=(1, 2), default=1)
    args = p.parse_args()
    main(args.laps, args.kv_group, args.rows)
