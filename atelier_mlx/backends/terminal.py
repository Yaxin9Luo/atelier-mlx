"""Keep speculative stops at a cursor the following tool turn can reuse.

Pinned mlx-vlm 0.8.6 commits the verified block before yielding its first
token. The consumer can encounter EOS before reaching the last committed
position. Reuse the verifier's own rejection path at that boundary, so it
restores attention and recurrence together. Never edit a GDN tensor here.
"""

from __future__ import annotations

import threading


def limit(accepted, tokens, stop, stats):
    """Restrict one single-worker decision only when it would commit past EOS.

    The previous bonus is already visible. A round consumes it plus A
    accepted draft tokens and emits A + 1 results. At stop index i, committing
    A > i + 1 would cache invisible tokens. Return the first i accepted tokens
    and EOS as the final bonus. The cache then ends immediately before EOS.
    """
    if accepted < 2:
        return accepted, tokens
    for i in range(min(accepted - 1, len(tokens))):
        if tokens[i] in stop:
            stats["stop_trim"] = accepted - i - 1
            return i, tokens[: i + 1]
    return accepted, tokens


def bounded(source, module, stop, stats):
    """Adapt the last pre-commit decision site in the isolated inference process.

    The pinned single-row path has no thinking-budget processor. Calls with
    custom criteria, other threads and batch paths remain untouched.
    The adapter never changes the prefix through the first stop token.
    """
    owner = threading.get_ident()
    original = module._apply_thinking_budget

    def constrain(accepted, token_rows, criteria, row_indices, *, uniform=False):
        counts, rows = original(accepted, token_rows, criteria, row_indices, uniform=uniform)
        if (
            threading.get_ident() == owner
            and not uniform
            and criteria == [None]
            and row_indices == [0]
            and len(counts) == len(rows) == 1
        ):
            kept, row = limit(counts[0], rows[0], stop, stats)
            if kept != counts[0]:
                return [kept], [row]
        return counts, rows

    try:
        module._apply_thinking_budget = constrain
        yield from source
    finally:
        module._apply_thinking_budget = original
