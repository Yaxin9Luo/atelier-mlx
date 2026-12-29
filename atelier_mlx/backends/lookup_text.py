"""Prompt-lookup verification for the pinned affine Qwen3 text model.

A batched quantized GEMM can round differently from a singleton decode.
Use a batch of individual matrix-vector products and a one-query attention
call at each position. This preserves the normal kernel shapes for the
projection reductions and for each attention context, including at 1K.
"""

from __future__ import annotations

from ..cache import state_position
from .lookup import Lookup


def compatible(model):
    if getattr(model, "model_type", None) != "qwen3":
        return False
    output = model.model.embed_tokens if model.args.tie_word_embeddings else model.lm_head
    for layer in model.model.layers:
        a, m = layer.self_attn, layer.mlp
        for op in (a.q_proj, a.k_proj, a.v_proj, a.o_proj, m.gate_proj, m.up_proj, m.down_proj, output):
            if (
                getattr(op, "bits", None) != 4
                or getattr(op, "mode", None) != "affine"
                or getattr(op, "biases", None) is None
                or getattr(op, "bias", None) is not None
            ):
                return False
    return True


def verify(model, inputs, cache):
    """Return the target logits and append exactly one row per input token."""
    import mlx.core as mx
    from mlx_lm.models.base import scaled_dot_product_attention
    from mlx_lm.models.qwen3 import swiglu

    count = inputs.shape[1]
    index = mx.zeros((count,), dtype=mx.int32)

    def project(layer, h):
        values = mx.gather_qmm(
            h.reshape(count, 1, -1),
            layer.weight[None],
            layer.scales[None],
            layer.biases[None],
            rhs_indices=index,
            transpose=True,
            group_size=layer.group_size,
            bits=layer.bits,
            mode=layer.mode,
        )
        return values.reshape(1, count, -1)

    def heads(x, n):
        return x.reshape(1, count, n, -1)

    core = model.model
    h = core.embed_tokens(inputs)
    for layer, kv in zip(core.layers, cache, strict=True):
        attention = layer.self_attn
        z = layer.input_layernorm(h)
        start = kv.offset
        q = attention.q_norm(heads(project(attention.q_proj, z), attention.n_heads))
        k = attention.k_norm(heads(project(attention.k_proj, z), attention.n_kv_heads))
        v = heads(project(attention.v_proj, z), attention.n_kv_heads)
        q = attention.rope(q.swapaxes(1, 2), offset=start)
        k = attention.rope(k.swapaxes(1, 2), offset=start)
        k, v = kv.update_and_fetch(k, v.swapaxes(1, 2))
        rows = []
        for j in range(count):
            end = start + j + 1
            rows.append(
                scaled_dot_product_attention(
                    q[:, :, j : j + 1],
                    k[:, :, :end],
                    v[:, :, :end],
                    cache=kv,
                    scale=attention.scale,
                    mask=None,
                )
            )
        y = mx.concatenate(rows, axis=2).swapaxes(1, 2).reshape(1, count, -1)
        h = h + project(attention.o_proj, y)
        z = layer.post_attention_layernorm(h)
        mlp = layer.mlp
        mid = swiglu(project(mlp.gate_proj, z), project(mlp.up_proj, z))
        h = h + project(mlp.down_proj, mid)

    return project(core.embed_tokens if model.args.tie_word_embeddings else model.lm_head, core.norm(h))


def _trim(cache, target, allowed):
    diff = state_position(cache) - target
    if not 0 <= diff <= allowed:
        raise ValueError("Invalid lookahead in the attention cache")
    if diff:
        for layer in cache:
            layer.trim(diff)
        if state_position(cache) != target:
            raise ValueError("Attention cache trim failed")


def _tokens(model, prompt, cache, lookup, cap, eos, prefill, progress, sampler):
    import mlx.core as mx
    from mlx_lm.generate import generate_step, generation_stream

    def rng():
        return [mx.array(x) for x in mx.random.state]

    def restore(saved):
        for state, old in zip(mx.random.state, saved, strict=True):
            state[:] = old

    before_next = None

    def one(scores):
        nonlocal before_next
        before_next = rng()
        return sampler(scores)

    sampling = lookup.turn.temp > 0
    emitted = lookup.output
    source_len = len(lookup.ids)
    proposal = []
    while len(emitted) < cap:
        if not proposal:
            # Retain MLX-LM's pipelined one-token path when copying is unlikely.
            series = generate_step(
                prompt,
                model,
                generation_stream,
                prompt_cache=cache,
                sampler=one if sampling else sampler,
                max_tokens=cap - len(emitted),
                prefill_step_size=prefill,
                prompt_progress_callback=progress if not emitted else None,
            )
            try:
                for token, _ in series:
                    emitted.append(int(token))
                    yield int(token)
                    if token in eos or len(emitted) == cap:
                        return
                    proposal = lookup.propose(cap - len(emitted))
                    if proposal:
                        break
                else:
                    return
            finally:
                series.close()
            # The pipelined decoder may have submitted one extra evaluation.
            target = source_len + len(emitted) - 1
            if sampling and state_position(cache) > target:
                # The pipelined lookahead drew an extra random number.
                # Rewind it so the verified target sees the same draw.
                with mx.stream(generation_stream):
                    restore(before_next)
            _trim(cache, target, 1)

        with mx.stream(generation_stream):
            inputs = mx.array([[emitted[-1], *proposal]], dtype=mx.int32)
            logits = verify(model, inputs, cache)
            if sampling:
                states, draws = [], []
                for j in range(logits.shape[1]):
                    row = logits[:, j, :]
                    draws.append(sampler(row - mx.logsumexp(row, axis=-1, keepdims=True)))
                    states.append(rng())
                predicted = mx.concatenate(draws).tolist()
            else:
                scores = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
                predicted = mx.argmax(scores, axis=-1).reshape(-1).tolist()
            accepted = 0
            for j, value in enumerate(proposal):
                if value != predicted[j] or value in eos:
                    break
                accepted += 1
            if sampling:
                restore(states[accepted])
            _trim(cache, source_len + len(emitted) + accepted, len(proposal))

        lookup.record(len(proposal), accepted)
        for token in predicted[: accepted + 1]:
            emitted.append(token)
            yield token
            if token in eos or len(emitted) == cap:
                return
        proposal = lookup.propose(cap - len(emitted))
        if not proposal:
            prompt = mx.array([emitted[-1]])


def stream(model, tok, ids, used, state, turn, chunk, progress, sampler, width, stats):
    import mlx.core as mx
    from mlx_lm.generate import generation_stream, wired_limit

    lookup = Lookup(ids, turn, tok, width, stats)
    det = tok.detokenizer
    eos = tok.eos_token_ids
    with wired_limit(model, [generation_stream]):
        series = _tokens(
            model, mx.array(ids[used:]), state, lookup, turn.cap, eos, chunk, progress, sampler
        )
        try:
            for i, token in enumerate(series, 1):
                stop = token in eos
                last = stop or i == turn.cap
                if not stop:
                    det.add_token(token)
                if last:
                    det.finalize()
                yield token, det.last_segment, ("stop" if stop else "length") if last else None
        finally:
            series.close()
