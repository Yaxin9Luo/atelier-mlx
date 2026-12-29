"""Opt-in shared key and value reads for pinned MLX affine decode.

The 256-wide path assigns a SIMD group to six queries sharing four key
rows. Each lane contributes eight channels, combined in the original
4-bit or 8-bit dot-product order. The 128-wide path can use MLX's own
quad kernel with all four queries as rows. Values share a load across
queries, preserving the partition, SIMD and final reduction order of the
MLX 0.33.0 vector-matrix path. Use MLX softmax between the two passes.
"""

from __future__ import annotations

import math
import threading
from contextlib import contextmanager
from functools import lru_cache

SHAPES = ((24, 4, 256), (32, 8, 128))

KEYS = r"""
    uint x = thread_position_in_grid.x;
    uint lane = x % 32;
    uint first = (x / 32) * 4;
    uint n = w_shape[2];
    uint g = thread_position_in_grid.y;
    if (first >= n) return;
    uint i = lane * 8;
    float query[6][8], total[6];
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 6; ++j) {
        for (uint b = 0; b < 8; ++b) {
            query[j][b] = float(q[(g*6+j)*q_strides[1] + (i+b)*q_strides[3]]);
        }
        float a = 0;
        if (B == 4) {
            for (uint u = 0; u < 8; u += 4) {
                a += query[j][u] + query[j][u+1] + query[j][u+2] + query[j][u+3];
            }
        } else {
            for (uint b = 0; b < 8; ++b) a += query[j][b];
        }
        total[j] = a;
    }
    #pragma clang loop unroll(full)
    for (uint d = 0; d < 4; ++d) {
        uint r = first + d;
        if (r >= n) break;
        uint base = g*w_strides[1] + r*w_strides[2] + (i*B/32)*w_strides[3];
        uint lo = w[base], hi = (B == 8 ? w[base+w_strides[3]] : lo >> 16);
        float k[8];
        #pragma clang loop unroll(full)
        for (uint b = 0; b < 8; ++b) {
            k[b] = float(((b < 4 ? lo : hi) >> ((b % 4)*B)) & ((1 << B)-1));
        }
        float mul = float(scale[g*scale_strides[1] + r*scale_strides[2] + (i/G)*scale_strides[3]]);
        float add = float(bias[g*bias_strides[1] + r*bias_strides[2] + (i/G)*bias_strides[3]]);
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 6; ++j) {
            float y = 0;
            #pragma clang loop unroll(full)
            for (uint u = 0; u < 8; u += (B == 4 ? 4 : 1)) {
                if (B == 4) {
                    y += query[j][u]*k[u] + query[j][u+1]*k[u+1]
                       + query[j][u+2]*k[u+2] + query[j][u+3]*k[u+3];
                } else {
                    y += query[j][u]*k[u];
                }
            }
            float score = simd_sum(mul*y + add*total[j]);
            if (lane == 0) out[(g*6+j)*n+r] = T(score);
        }
    }
"""


@lru_cache(maxsize=1)
def _kernel():
    import mlx.core as mx

    return mx.fast.metal_kernel(
        name="atelier_grouped_keys",
        input_names=["q", "w", "scale", "bias"],
        output_names=["out"],
        source=KEYS,
        ensure_row_contiguous=False,
    )


def key_scores(scaled, keys, bits, group=64):
    """Validated inputs only. Preserve MLX's rounding of Q before the dot."""
    import mlx.core as mx

    _, heads, length, dim = scaled.shape
    n = keys[0].shape[2]
    if length == 2:
        # Preserve MLX's multi-row reduction. Splitting into two single
        # queries changes the dot product on the 256-channel decoder.
        # Regroup the two-row queries while staying below the pinned
        # dispatcher's matrix-multiply threshold on older Apple GPUs.
        kv = keys[0].shape[1]
        return mx.quantized_matmul(
            scaled.reshape(1, kv, 2, heads // kv, dim),
            *(a[:, :, None] for a in keys),
            transpose=True,
            group_size=group,
            bits=bits,
        ).reshape(1, heads, length, n)
    if dim == 128:
        return mx.quantized_matmul(
            scaled.reshape(1, 8, 4, dim), *keys, transpose=True, group_size=group, bits=bits
        ).reshape(1, 32, 1, n)
    return _kernel()(
        inputs=[scaled, *keys],
        template=[("T", scaled.dtype), ("B", bits), ("G", group)],
        grid=(32 * ((n + 3) // 4), 4, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(1, 24, 1, n)],
        output_dtypes=[scaled.dtype],
    )[0]


VALUES = r"""
    uint tid = thread_position_in_grid.x;
    uint lane = tid % 32;
    uint col = (tid / 32) * 8;
    uint head = thread_position_in_grid.y;
    uint part = thread_position_in_grid.z / L;
    uint pos = thread_position_in_grid.z % L;
    uint n = w_shape[2];
    uint width = w_shape[3] * (32/B);
    uint span = (n+P-1)/P;
    uint end = min(n, (part+1)*span);
    float total[R][8] = {};
    #pragma clang loop unroll(disable)
    for (uint row = part*span + lane; row < end; row += 32) {
        float a[R];
        for (uint j=0; j<R; j++) {
            a[j] = float(q[head*q_strides[1] + j*q_strides[2] + pos*q_strides[3] + row*q_strides[4]]);
        }
        float m = float(scale[head*scale_strides[1] + row*scale_strides[2] + (col/G)*scale_strides[3]]);
        float b = float(bias[head*bias_strides[1] + row*bias_strides[2] + (col/G)*bias_strides[3]]);
        uint base = head*w_strides[1] + row*w_strides[2];
        for (uint word=0; word<8/(32/B); word++) {
            uint packed = w[base + (col/(32/B)+word)*w_strides[3]];
            for (uint f=0; f<32/B; f++) {
                float v = float((packed >> (B*f)) & ((1u<<B)-1)) * m + b;
                for (uint j=0; j<R; j++) total[j][word*(32/B)+f] += a[j] * v;
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint j=0; j<R; j++) {
        for (uint f=0; f<8; f++) {
            float v = simd_sum(total[j][f]);
            if (lane == 0) out[(((head*R+j)*P+part)*L+pos)*width+col+f] = T(v);
        }
    }
"""


@lru_cache(maxsize=1)
def _values_kernel():
    import mlx.core as mx

    return mx.fast.metal_kernel(
        name="atelier_grouped_values",
        input_names=["q", "w", "scale", "bias"],
        output_names=["out"],
        source=VALUES,
        ensure_row_contiguous=False,
    )


def value_sum(weights, values, bits, group):
    """One SIMD group per eight channels, KV head and sequence partition."""
    _, kv, repeat, length, n = weights.shape
    dim = values[0].shape[-1] * (32 // bits)
    # Reflect the pinned qvm_splitk dispatcher, including its short last slice.
    parts = 32 if n > 8192 else (8 if n >= 1024 else 1)
    out = _values_kernel()(
        inputs=[weights, *values],
        template=[
            ("T", weights.dtype),
            ("B", bits),
            ("G", group),
            ("P", parts),
            ("R", repeat),
            ("L", length),
        ],
        grid=(32 * dim // 8, kv, parts * length),
        threadgroup=(128, 1, 1),
        output_shapes=[(1, kv, repeat, parts, length, dim)],
        output_dtypes=[weights.dtype],
    )[0]
    return out.sum(axis=3) if parts > 1 else out.reshape(1, kv, repeat, length, dim)


def attention(q, keys, values, *, bits, scale, mask, group=64):
    """Return None for every layout not covered by the two pinned decoders."""
    import mlx.core as mx

    if (
        bits not in (4, 8)
        or group not in (32, 64)
        or q.ndim != 4
        or q.dtype not in (mx.float16, mx.bfloat16)
        or not isinstance(keys, (tuple, list))
        or not isinstance(values, (tuple, list))
        or len(keys) != 3
        or len(values) != 3
        or keys[0].ndim != 4
    ):
        return None
    batch, heads, length, dim = q.shape
    kv, size = keys[0].shape[1:3]
    if (
        (heads, kv, dim) not in SHAPES
        or batch != 1
        or length not in (1, 2)
        or (mask is None and length != 1)
        or not 512 <= size <= 131072
        or not isinstance(scale, (float, int))
        or not math.isclose(scale, dim**-0.5, rel_tol=1e-7)
    ):
        return None
    if mask is not None and not (
        isinstance(mask, mx.array) and mask.dtype == mx.bool_ and mask.shape == (1, 1, length, size)
    ):
        return None
    packed = (1, kv, size, dim * bits // 32)
    affine = (1, kv, size, dim // group)
    for data, scales, biases in (keys, values):
        if (
            data.shape != packed
            or data.dtype != mx.uint32
            or scales.shape != affine
            or biases.shape != affine
            or scales.dtype != q.dtype
            or biases.dtype != q.dtype
        ):
            return None
    scores = key_scores(q * scale, keys, bits, group)
    if mask is not None:
        scores = mx.where(mask, scores, mx.finfo(scores.dtype).min)
    weights = mx.softmax(scores, axis=-1, precise=True).reshape(1, kv, heads // kv, length, size)
    return value_sum(weights, values, bits, group).reshape(q.shape)


@contextmanager
def dispatch(vision, bits, stats):
    """Scope routing to the one worker, including cleanup on disconnect."""
    if vision:
        from mlx_vlm.models.qwen3_5 import language as model
        from mlx_vlm.models.qwen3_5 import speculative_verifier as verifier

        targets = (model, verifier)
    else:
        from mlx_lm.models import qwen3 as model

        targets = (model,)

    owner = threading.get_ident()

    def route(original):
        def call(queries, keys, values, cache, scale, mask, *args, **kwargs):
            if (
                not args
                and not kwargs
                and queries.ndim == 4
                and queries.shape[2] in (1, 2)
                and threading.get_ident() == owner
                and type(cache).__name__ == "QuantizedKVCache"
                and cache.group_size in (32, 64)
                and cache.bits == bits
                and getattr(cache, "left_padding", None) is None
                and getattr(cache, "_qwen3_5_decode_left_padding", None) is None
            ):
                output = attention(
                    queries, keys, values, bits=bits, scale=scale, mask=mask, group=cache.group_size
                )
                if output is not None:
                    stats["grouped_calls"] = stats.get("grouped_calls", 0) + 1
                    return output
            return original(queries, keys, values, cache, scale, mask, *args, **kwargs)

        return call

    restore = [(m, m.scaled_dot_product_attention) for m in targets]
    try:
        for module, original in restore:
            module.scaled_dot_product_attention = route(original)
        yield
    finally:
        for module, original in restore:
            module.scaled_dot_product_attention = original


def stream(source, vision, bits, stats):
    with dispatch(vision, bits, stats):
        yield from source
