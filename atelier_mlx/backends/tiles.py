"""Tiled, exact-order 4-bit projections for the local hybrid verifier.

Each SIMD group processes two adjacent output channels. Neighbouring
groups read the same weight rows for different time tiles. A lane owns
16 inputs per 512-column step, like the pinned single-token affine dot.
Inputs remain in their native dtype until the accumulation in float32.
"""

from __future__ import annotations

from functools import lru_cache

# Tile size indexed by verification width. A shortened last tile skips
# absent positions at both ends of the computation, including the stores.
TILES = (0, 0, 0, 3, 4, 5, 6, 4, 4, 3, 5, 4, 6, 5, 5, 5, 4)

SOURCE = r"""
    uint lane = thread_index_in_simdgroup;
    uint tile = threadgroup_position_in_grid.x;
    uint first = (tile / GROUPS * 2 + simdgroup_index_in_threadgroup) * 2;
    uint start = (tile % GROUPS) * NT;
    // SELECT_MATRIX
    float total[NT][2] = {};
    for (uint i = 0; i < K; i += 512) {
        uint off = i + lane * 16;
        uint words[2][2];
        float scale[2], bias[2];
        for (uint r = 0; r < 2; r++) {
            uint index = (row + r) * K + off;
            words[r][0] = packed[index / 8];
            words[r][1] = packed[index / 8 + 1];
            scale[r] = float(scales[index / 64]);
            bias[r] = float(biases[index / 64]);
        }
        for (uint t = 0; t < NT; t++) {
            if (WIDTH % NT && start + t >= WIDTH) continue;
            float dot[2] = {};
            float sum = 0;
            // Four groups of four. Reassociating these terms can change
            // the rounded output and the next token on a close decision.
            for (uint p = 0; p < 4; p++) {
                uint j = (start + t) * K + off + 4 * p;
                float a = float(x[j]), b = float(x[j + 1]);
                float c = float(x[j + 2]), d = float(x[j + 3]);
                sum += a + b + c + d;
                for (uint r = 0; r < 2; r++) {
                    uint w = words[r][p / 2] >> ((p % 2) * 16);
                    dot[r] += a * float(w & 15) + b * float((w >> 4) & 15) +
                              c * float((w >> 8) & 15) + d * float((w >> 12) & 15);
                }
            }
            for (uint r = 0; r < 2; r++)
                total[t][r] += scale[r] * dot[r] + sum * bias[r];
        }
    }
    for (uint r = 0; r < 2; r++) {
        for (uint t = 0; t < NT; t++) {
            if (WIDTH % NT && start + t >= WIDTH) continue;
            float value = simd_sum(total[t][r]);
            if (lane == 0)
                y[(start + t) * N + first + r] = T(value);
        }
    }
"""


@lru_cache(maxsize=16)
def _kernel(rows):
    import mlx.core as mx

    # Select a complete matrix per threadgroup. Keep split projections
    # separate on the host. Concatenating weights would duplicate the model.
    inputs = ["x"]
    select = ["const device uint *packed;", "const device T *scales, *biases;", "uint row;"]
    start = 0
    for i, count in enumerate(rows):
        inputs.extend([f"w{i}", f"s{i}", f"b{i}"])
        condition = f"if (first < {start + count}u)" if i < len(rows) - 1 else ""
        select.append(
            ("else " if i else "")
            + condition
            + f" {{packed=w{i}; scales=s{i}; biases=b{i}; row=first-{start}u;}}"
        )
        start += count
    return mx.fast.metal_kernel(
        name=f"atelier_tiled_affine_{len(rows)}",
        input_names=inputs,
        output_names=["y"],
        source=SOURCE.replace("// SELECT_MATRIX", "\n".join(select)),
    )


def _supported(layer, columns, dtype):
    import mlx.core as mx
    import mlx.nn as nn

    if (
        type(layer) is not nn.QuantizedLinear
        or layer.bits != 4
        or layer.group_size != 64
        or layer.mode != "affine"
        or "bias" in layer
        or layer.biases is None
        or layer.weight.ndim != 2
    ):
        return False
    rows, words = layer.weight.shape
    return (
        rows > 0
        and rows % 8 == 0
        and rows * columns <= 2**32
        and words * 8 == columns
        and layer.weight.dtype == mx.uint32
        and layer.scales.dtype == layer.biases.dtype == dtype
        and layer.scales.shape == layer.biases.shape == (rows, columns // 64)
    )


def project(layers, x):
    """Return a tuple of projected tensors or None before unsupported work."""
    import mlx.core as mx

    if x.ndim != 3 or x.shape[0] != 1 or not 3 <= x.shape[1] < len(TILES):
        return None
    _, width, columns = x.shape
    if (
        not 1 <= len(layers) <= 4
        or columns <= 0
        or columns % 512
        or width * columns > 2**32
        or x.dtype not in (mx.bfloat16, mx.float16)
        or mx.default_device() != mx.gpu
        or not mx.metal.is_available()
        or not all(_supported(layer, columns, x.dtype) for layer in layers)
    ):
        return None
    rows = tuple(layer.weight.shape[0] for layer in layers)
    n = sum(rows)
    nt = TILES[width]
    groups = (width + nt - 1) // nt
    if n * width > 2**32:
        return None
    inputs = [x]
    for layer in layers:
        inputs.extend([layer.weight, layer.scales, layer.biases])
    output = _kernel(rows)(
        inputs=inputs,
        template=[
            ("T", x.dtype),
            ("NT", nt),
            ("GROUPS", groups),
            ("K", columns),
            ("N", n),
            ("WIDTH", width),
        ],
        grid=(32 * (n // 2) * groups, 1, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(1, width, n)],
        output_dtypes=[x.dtype],
    )[0]
    if len(rows) == 1:
        return (output,)
    return tuple(mx.split(output, [sum(rows[:i]) for i in range(1, len(rows))], axis=-1))
