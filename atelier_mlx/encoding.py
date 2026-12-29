"""Bounded CPU tokenization reuse for admitted Qwen text prompts.

Always render the current template. Reuse at explicit message boundaries
and certified pre-tokenizer breaks inside large source files. This says
nothing about the KV or GDN state, which still requires a common prefix.
"""

from __future__ import annotations

import hashlib
import json
import re
import zlib
from array import array
from dataclasses import dataclass

START = "<|im_start|>"
MAX_SPANS = 1024
MAX_CHARS = 2 * 1024**2
MIN_CHARS = 2048
LINE_MIN = 4096
LINE_MAX = 16384
LINE = re.compile(r"\n(?=[ \t]*[!-~])")

# In these specific isolated Split rules no token can cross an LF followed
# by a new, nonempty ASCII-started line. Include indentation on the next
# line. Never cut a CRLF, run of blank lines, or an added token.
PATTERNS = {
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
}


def line_safe(tok):
    try:
        base = tok._tokenizer
        backend = base.backend_tokenizer
        if backend.truncation or backend.padding or not supports(tok):
            return False
        state = json.loads(backend.pre_tokenizer.__getstate__())
        first, last = state["pretokenizers"]
        return (
            state["type"] == "Sequence"
            and first["type"] == "Split"
            and first["behavior"] == "Isolated"
            and first["invert"] is False
            and first["pattern"]["Regex"] in PATTERNS
            and last["type"] == "ByteLevel"
            and last["add_prefix_space"] is False
            and last["use_regex"] is False
            and all(
                "\n" not in x.content and not (x.lstrip or x.rstrip or x.single_word)
                for x in base.added_tokens_decoder.values()
            )
        )
    except (AttributeError, TypeError, KeyError, ValueError):
        return False


def pieces(text, lines):
    """Prefer content-defined line boundaries so insertions can resynchronize."""
    start = 0
    while start < len(text):
        end = text.find(START, start + len(START))
        if end < 0:
            end = len(text)
        if lines and end - start >= LINE_MAX:
            for match in LINE.finditer(text, start + LINE_MIN, end):
                pos = match.end()
                if pos - start < LINE_MIN:
                    continue
                # Only a partition hint. All reuse requires a full SHA-256 match.
                if pos - start >= LINE_MAX or zlib.crc32(text[pos : pos + 64].encode()) & 31 == 0:
                    yield text[start:pos]
                    start = pos
        yield text[start:end]
        start = end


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


@dataclass(frozen=True, slots=True, repr=False)
class TokenIndex:
    """One admitted text rendering. No tokenizer, template or MLX references."""

    scope: str
    spans: dict
    files: dict
    charge: int


class TextSpans:
    """Retain only token IDs and hashes of the last admitted text prompt."""

    def __init__(self, tok, context):
        self.tok = tok
        self.limit = min(context, 131072)
        self.lines = line_safe(tok)
        self.clear()

    def clear(self):
        self.scope = None
        self.spans = {}
        self.files = {}

    def snapshot(self):
        if not self.spans or self.scope is None:
            return None
        # Reuse immutable arrays. Budget as if every page had its own copy,
        # including room for hash keys, containers and array over-allocation.
        charge = 4096 + sum(512 + 5 * len(v) for v in self.spans.values())
        charge += sum(512 + 128 * len(v) for v in self.files.values())
        return TokenIndex(self.scope, self.spans, self.files, charge)

    def prepare(self, scope, *, parked=()):
        return Encoding(self, scope, parked)


class Encoding:
    """A request may render several alternatives including non-committing probes."""

    def __init__(self, owner, scope, parked=()):
        self.owner = owner
        self.scope = scope
        self.pending = []
        self.previous = owner.spans if scope == owner.scope else {}
        self.files = owner.files if scope == owner.scope else {}
        self.borrowed = {}
        for index in parked:
            if index.scope != scope:
                continue
            if not self.borrowed:
                self.files = self.files.copy()
            self.borrowed.update(index.spans)
            self.files.update(index.files)
        self.staged = {}
        self.staged_size = 0

    def chunks(self, text, index):
        # A large file often stays identical for many turns. An ordered
        # list of its block hashes avoids scanning all lines on every retry.
        budget = MAX_SPANS
        for message in pieces(text, False):
            digest = hashlib.sha256(message.encode()).digest()
            if not self.owner.lines or len(message) < LINE_MAX:
                yield digest, message
                continue
            keys = self.files.get(digest)
            if keys is not None:
                for key in keys:
                    yield key, None
            else:
                keys = []
                for part in pieces(message, True):
                    key = digest if part is message else hashlib.sha256(part.encode()).digest()
                    if len(keys) <= budget:
                        keys.append(key)
                    yield key, part
            if len(keys) <= budget and digest not in index:
                index[digest] = keys
                budget -= len(keys)

    def __call__(self, text):
        encode = self.owner.tok.encode
        if (
            len(text) < MIN_CHARS
            or (not self.owner.lines and (len(text) > MAX_CHARS or text.count(START) > MAX_SPANS))
            or not text.startswith(START)
        ):
            return list(encode(text, add_special_tokens=False))
        spans, index, ids = {}, {}, []
        reused = 0
        local = 0
        parked = 0
        for key, piece in self.chunks(text, index):
            tokens = self.previous.get(key)
            if tokens is not None:
                reused += len(tokens)
            elif self.borrowed and (tokens := self.borrowed.get(key)) is not None:
                reused += len(tokens)
                parked += len(tokens)
            elif (tokens := self.staged.get(key)) is not None:
                local += len(tokens)
            else:
                tokens = array("I", encode(piece, add_special_tokens=False))
                if self.staged_size + len(tokens) <= self.owner.limit and len(self.staged) < MAX_SPANS:
                    self.staged[key] = tokens
                    self.staged_size += len(tokens)
            # Preflight can count over-budget drafts, and a later candidate
            # may still fit. Avoid a Python integer object per excess token.
            if isinstance(ids, list) and len(ids) + len(tokens) > 131072:
                ids = array("I", ids)
            ids.extend(tokens)
            if len(ids) <= self.owner.limit and len(spans) < MAX_SPANS:
                spans[key] = tokens
        if len(ids) <= self.owner.limit:
            files = {k: group for k, group in index.items() if all(key in spans for key in group)}
            self.pending.append((ids, spans, files, reused, local, parked))
        return ids

    def retain(self, ids):
        """Keep only the admitted rendering while a cold model loads."""
        self.pending = [entry for entry in self.pending if entry[0] is ids]
        self.staged.clear()
        self.staged_size = 0

    def commit(self, ids, stats):
        # Count-only requests and failed admission never reach this point.
        # Do not retain full logs when a different, shorter prompt was used.
        self.owner.clear()
        for rendered, spans, files, reused, local, parked in self.pending:
            if ids is rendered:
                self.owner.scope, self.owner.spans, self.owner.files = self.scope, spans, files
                if stats is not None:
                    stats["tokenizer_reused"] = reused
                    if parked:
                        stats["tokenizer_parked"] = parked
                    if local:
                        stats["tokenizer_local"] = local
                break
        self.pending.clear()
        self.staged.clear()
