"""Prompt lookup. A match supplies proposals, never an answer.

The only sources are this request's rendered tokens and, where available,
JSON-escaped tool text. The index lives for one request. A model-specific
verifier must approve the rows in order and rewind to the *first* mismatch.
"""

from __future__ import annotations

import json
from array import array

MIN_MATCH = 12
MIN_DRAFT = 4


def enabled(turn, policy):
    return bool(
        policy.lookup
        and not turn.images
        and turn.cap >= MIN_MATCH + MIN_DRAFT + 1
        and policy.kv_bits == 16
    )


def escaped_sources(turn, tok, stats):
    # The backing messages can contain text intentionally omitted from
    # the rendered prompt. Do not re-expose that text to a draft mechanism.
    if not getattr(turn, "tools", None) or stats.get("excerpts"):
        return
    budget = 32768
    count = 0
    for message in reversed(turn.messages):
        if budget <= 0 or count == 6:
            break
        source = message.get("content")
        if message["role"] != "tool" or not isinstance(source, str) or len(source) < 56:
            continue
        source = source[:budget]
        budget -= len(source)
        escaped = json.dumps(source, ensure_ascii=False)[1:-1]
        if source != escaped:
            yield tok.encode(escaped, add_special_tokens=False)
            count += 1


class Lookup:
    """Search aligned token suffixes with a bounded, request-local index."""

    def __init__(self, ids, turn, tok, width, stats):
        self.ids = ids
        self.turn, self.tok = turn, tok
        self.stats, self.width = stats, width
        self.sources = None
        self.output = array("I")
        self.skip = 0
        self.penalty = 0

    def propose(self, remaining):
        # Always leave room for the target's own token after a full match.
        want = min(self.width, remaining) - 1
        # A short tool argument can end just after copying one line or
        # repeating the schema. Require a longer first match there.
        first = 4 if getattr(self.turn, "tools", None) and not self.stats.get("lookup_accepted") else 0
        n = MIN_MATCH + first + self.penalty * 4
        if len(self.output) < max(n, self.skip) or want < MIN_DRAFT:
            return []
        if self.sources is None:
            self.sources = [array("I", self.ids).tobytes()]
            for source in escaped_sources(self.turn, self.tok, self.stats):
                self.sources.append(array("I", source).tobytes())
        key = self.output[-n:].tobytes()
        stride = self.output.itemsize
        best = b""
        for source in self.sources:
            pos = source.rfind(key)
            for _ in range(4):
                if pos < 0:
                    break
                end = pos + len(key)
                if not pos % stride:
                    span = source[end : end + stride * want]
                    if len(span) > len(best):
                        best = span
                        if len(span) == stride * want:
                            break
                pos = source.rfind(key, 0, end - stride)
        return array("I", best).tolist() if len(best) >= MIN_DRAFT * stride else []

    def record(self, proposed, accepted):
        if not 0 <= accepted <= proposed < self.width:
            raise ValueError("Invalid lookup verification count")
        for field, delta in (
            ("lookup_rounds", 1),
            ("lookup_proposed", proposed),
            ("lookup_accepted", accepted),
        ):
            self.stats[field] = self.stats.get(field, 0) + delta
        if accepted * 3 >= proposed * 2:
            self.penalty = 0
        elif accepted <= 2:
            self.penalty = min(3, self.penalty + 1)
            self.skip = len(self.output) + MIN_MATCH * self.penalty
