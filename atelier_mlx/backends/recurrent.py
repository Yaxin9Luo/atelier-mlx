"""Rebuild a rejected block's retained GDN prefix on demand.

MLX-VLM 0.8.6 ArraysCache keeps a timeline until the target chooses a
prefix. For an unpadded singleton with one full update, it needs only a
length at validation and (on partial acceptance) one indexed state. Keep
the transition inputs for that interval instead of every fp32 matrix.
Convolution, append-only KV, aborts and metadata remain owned by MLX-VLM.
"""

from __future__ import annotations


class _PrefixStates:
    """Single-row selection interface used by ArraysCache in the pinned build."""

    __slots__ = ("shape", "initial", "inputs", "stats")

    def __init__(self, inputs, initial, stats):
        self.shape = (1, inputs[0].shape[1] - 1, *initial.shape[1:])
        self.initial = initial
        self.inputs = inputs
        self.stats = stats

    def __getitem__(self, index):
        from mlx_vlm.models.qwen3_5.gated_delta import gated_delta_kernel

        if (
            not isinstance(index, tuple)
            or len(index) != 2
            or index[0] != slice(None)
            or type(index[1]) is not int
            or not 0 <= index[1] < self.shape[1]
        ):
            raise IndexError("Unexpected speculative GDN state selection")
        keep = index[1] + 1
        self.stats["gdn_replays"] = self.stats.get("gdn_replays", 0) + 1
        # Never truncate a recurrent matrix. Repeat only the retained
        # transitions starting at the exact state before this transaction.
        return gated_delta_kernel(*(x[:, :keep] for x in self.inputs), self.initial)[1]


def available(layer, x, mask, cache):
    import mlx.core as mx
    from mlx_vlm.models.cache import ArraysCache

    if not (
        mask is None
        and x.ndim == 3
        and x.shape[0] == 1
        and 3 <= x.shape[1] <= 16
        and x.dtype in (mx.bfloat16, mx.float16)
        and type(cache) is ArraysCache
        and cache.history_capacity == x.shape[1]
        and cache.batch_size == 1
        and cache.left_padding is None
        and cache.lengths is None
        and not layer.training
        and layer.head_k_dim == layer.head_v_dim == 128
        and layer.num_v_heads % 8 == 0
        and layer.num_v_heads % layer.num_k_heads == 0
        and mx.default_device() == mx.gpu
        and mx.metal.is_available()
    ):
        return False
    history, state = cache[0], cache[1]
    return (history is None or history.shape == (1, layer.conv_kernel_size - 1, layer.conv_dim)) and (
        state is None or state.shape == (1, layer.num_v_heads, 128, 128) and state.dtype == mx.float32
    )


def transition(q, k, v, a, b, log_a, bias, cache, stats):
    import mlx.core as mx
    from mlx_vlm.models.qwen3_5.gated_delta import _compute_g_beta, gated_delta_kernel

    gate, beta = _compute_g_beta(log_a, a, b, bias)
    inputs = (q, k, v, gate, beta)
    width = q.shape[1]

    def update(initial, steps):
        if steps != width - 1:
            raise ValueError("Expected one full speculative transition")
        if initial is None:
            initial = mx.zeros((1, v.shape[2], v.shape[-1], q.shape[-1]), dtype=mx.float32)
        result, end = gated_delta_kernel(*inputs, initial)
        return result, end, _PrefixStates(inputs, initial, stats)

    stats["gdn_blocks"] = stats.get("gdn_blocks", 0) + 1
    return cache.update_recurrent(1, width, update)[0]


def apply(verifier, layer, x, cache):
    """Single batch, one unmasked block. Project and convolve once per layer."""
    import mlx.core as mx
    from mlx.nn import silu

    t = x.shape[1]
    features, gate, b, a = verifier._linears(
        (layer.in_proj_qkv, layer.in_proj_z, layer.in_proj_b, layer.in_proj_a), x
    )
    history = cache[0]
    span = layer.conv_kernel_size - 1
    if history is None:
        history = mx.zeros((1, span, layer.conv_dim), dtype=x.dtype)
    source = mx.concatenate([history, features], axis=1)
    cache.update_window(0, source, span)
    q, k, v = mx.split(silu(layer.conv1d(source)), [layer.key_dim, layer.key_dim * 2], axis=-1)
    q, k = layer._normalize_qk(
        q.reshape(1, t, layer.num_k_heads, -1), k.reshape(1, t, layer.num_k_heads, -1)
    )
    v = v.reshape(1, t, layer.num_v_heads, -1)
    out = transition(q, k, v, a, b, layer.A_log, layer.dt_bias, cache, verifier.stats)
    cache.advance(t)
    verifier._helpers()._qwen3_5_advance_lengths_info(cache, t)
    activated = layer.norm(out, gate.reshape(v.shape))
    return verifier._linear(layer.out_proj, activated.reshape(1, t, -1))
