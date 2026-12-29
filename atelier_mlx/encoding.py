"""Bounded CPU tokenization reuse for one admitted Qwen text prompt.

Always render the current template. Only independent text spans separated by
a non-normalizing special token can reuse their lexical encoding. They say
nothing about the KV or GDN state, which still requires a common prefix.
"""

from __future__ import annotations

import hashlib
from array import array

START = "<|im_start|>"
MAX_SPANS = 1024
MAX_CHARS = 2 * 1024**2
MIN_CHARS = 2048


def supports(tok):
    """Only enable the split on the two pinned, deterministic tokenizers."""
    try:
        base = tok._tokenizer
        if (
            type(base).__name__ not in ("Qwen2Tokenizer", "Qwen3_5Tokenizer")
            or tok._chat_template is not None
            or base.sanitize_control_tokens
            or base.split_special_tokens
        ):
            return False
        backend = base.backend_tokenizer
        if (
            backend.encode_special_tokens
            or type(backend.normalizer).__name__ != "NFC"
            or type(backend.model).__name__ != "BPE"
            or backend.model.dropout is not None
        ):
            return False
        found = False
        for token in base.added_tokens_decoder.values():
            if token.content == START:
                found = token.special and not (
                    token.normalized or token.single_word or token.lstrip or token.rstrip
                )
            elif START in token.content or any(
                token.content.endswith(START[:n]) for n in range(1, len(START))
            ):
                # An earlier added token could consume the intended boundary.
                return False
        return found
    except (AttributeError, TypeError):
        return False


class TextSpans:
    """Retain only token IDs and hashes of the last admitted text prompt."""

    def __init__(self, tok, context):
        self.tok = tok
        self.limit = min(context, 131072)
        self.clear()

    def clear(self):
        self.scope = None
        self.spans = {}

    def prepare(self, scope):
        return Encoding(self, scope)


class Encoding:
    """A request may render several alternatives including non-committing probes."""

    def __init__(self, owner, scope):
        self.owner = owner
        self.scope = scope
        self.pending = []
        self.previous = owner.spans if scope == owner.scope else {}

    def __call__(self, text):
        encode = self.owner.tok.encode
        if (
            not MIN_CHARS <= len(text) <= MAX_CHARS
            or text.count(START) > MAX_SPANS
            or not text.startswith(START)
        ):
            return list(encode(text, add_special_tokens=False))
        spans, ids = {}, []
        reused = 0
        start = 0
        while start < len(text):
            end = text.find(START, start + len(START))
            if end < 0:
                end = len(text)
            piece = text[start:end]
            key = hashlib.sha256(piece.encode()).digest()
            tokens = self.previous.get(key)
            if tokens is None:
                tokens = array("I", encode(piece, add_special_tokens=False))
            else:
                reused += len(tokens)
            ids.extend(tokens)
            if len(ids) <= self.owner.limit:
                spans[key] = tokens
            start = end
        if len(ids) <= self.owner.limit:
            self.pending.append((ids, spans, reused))
        return ids

    def commit(self, ids, stats):
        # Count-only requests and failed admission never reach this point.
        # Do not retain full logs when a different, shorter prompt was used.
        self.owner.clear()
        for rendered, spans, reused in self.pending:
            if ids is rendered:
                self.owner.scope, self.owner.spans = self.scope, spans
                if stats is not None:
                    stats["tokenizer_reused"] = reused
                break
        self.pending.clear()
