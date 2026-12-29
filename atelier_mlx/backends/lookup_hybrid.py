"""Optional copy proposals interleaved with the existing Qwen MTP drafter.

Pinned to mlx-vlm 0.8.6. The first candidate can only replace a complete
round. All later rounds use the same target verifier, including GDN commit.
No replacement of global generation functions or tokenizer templates.
"""

from __future__ import annotations

from ..cache import state_position
from .lookup import Lookup


def stream(native, model, draft, cache, ids, turn, tok, block, width, stats):
    import mlx.core as mx
    from mlx_vlm.speculative.mtp import (
        _mtp_acceptance_walk,
        _mtp_draft_hidden,
        _mtp_verify_target,
        generation_stream,
    )

    def greedy(logits):
        return mx.argmax(logits, axis=-1)

    sampler = greedy
    if turn.temp:
        # Same sampler as the pinned MLX-VLM generator. Target draws are
        # indexed by emitted position, even if a candidate is rejected.
        from mlx_vlm.generate.ar import _PositionedTargetSampler

        sampler = _PositionedTargetSampler(
            temperature=turn.temp, top_p=turn.top_p, top_k=0, seed=turn.seed
        )

    lookup = Lookup(ids, turn, tok, width, stats)
    emitted = lookup.output
    eos = tok.eos_token_ids
    limit = turn.cap
    proposal = []
    try:
        for token, probs in native:
            emitted.append(int(token))
            yield token, probs
            if token in eos or len(emitted) >= limit:
                return
            # The target can be ahead of the streaming client within a
            # multi-token round. Do not switch while any tokens are pending.
            if state_position(cache) == len(ids) + len(emitted) - 1:
                proposal = lookup.propose(limit - len(emitted))
                if proposal:
                    break
        else:
            return
    finally:
        native.close()

    hidden = None
    while len(emitted) < limit:
        remaining = limit - len(emitted)
        cursor = len(ids) + len(emitted) - 1
        if state_position(cache) != cursor:
            raise ValueError("Uncommitted lookahead at the MTP boundary")
        count = len(proposal) if proposal else min(remaining, block - 1)
        draft.set_shared_kv({}, cursor, position=cursor - 1, kv_valid_len=cursor)
        bonus = emitted[-1]
        txn = None
        try:
            with mx.stream(generation_stream):
                if proposal:
                    guess = mx.array([proposal], dtype=mx.int32)
                else:
                    guess = draft.draft_block(
                        bonus, hidden, None, count + 1, sampler, mx.int32, greedy=True
                    )
                query = mx.concatenate([mx.array([[bonus]], dtype=mx.int32), guess], axis=1)
                txn = _mtp_verify_target(
                    model, query, cache, sampler, sample_target_tokens=turn.temp == 0
                )
            matched, approved = _mtp_acceptance_walk(
                model, txn, guess, sampler, remaining, row_id=0, base_position=len(emitted)
            )
            stop = next((j + 1 for j, t in enumerate(approved) if t in eos), len(approved))
            approved = approved[:stop]
            accepted = min(matched, len(approved) - 1)
            if not 0 <= accepted <= count or accepted + 1 != len(approved):
                raise ValueError("Inconsistent target verification")
            # The MTP assistant updates its own cache from *verified*
            # hidden states, even for a round proposed by prompt lookup.
            with mx.stream(generation_stream):
                draft.accept_verified_tokens(
                    txn.hidden, guess, accepted, approved, sampler, mx.int32, greedy=True
                )
                txn.commit(model, cache, accepted, count + 1)
        except BaseException:
            if txn is not None:
                txn.abort()
            raise
        if proposal:
            lookup.record(count, accepted)
        else:
            draft.draft_lens.append(count)
            draft.accept_lens.append(accepted)
        hidden = _mtp_draft_hidden(model, txn.hidden[:, accepted : accepted + 1, :])
        for t in approved:
            emitted.append(t)
            yield t, None
            if len(emitted) == limit or t in eos:
                return
        proposal = lookup.propose(limit - len(emitted))
        if len(emitted) % 256 == 0:
            mx.clear_cache()
