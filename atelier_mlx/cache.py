"""Prefix checkpoints for a single immutable Qwen3.5-family MLX model.
Match exact rendered tokens and inline image identities. Never splice attention
from a different context. Attention precision is fixed before a session starts.
Never share caches across session scopes, models or edited weights.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass


def common(a, b):
    n = min(len(a), len(b))
    start = 0
    for stop in range(1024, n, 1024):
        if a[start:stop] != b[start:stop]:
            break
        start = stop
    for j in range(start, n):
        if a[j] != b[j]:
            return j
    return n


def signature(ids, images, pad=248056):
    anchors = []
    if images:
        positions = [i for i, t in enumerate(ids) if t == pad and (not i or ids[i - 1] != pad)]
        if len(images) != len(positions):
            raise ValueError("image token/attachment mismatch")
        for pos, im in zip(positions, images, strict=True):
            anchors.append(
                (
                    pos,
                    hashlib.sha256((im.get("media_type", "") + "\0" + im["data"]).encode()).digest(),
                )
            )
    return anchors


def compatible(old_ids, ids, old_images, new_images):
    n = common(old_ids, ids)
    for i in range(max(len(old_images), len(new_images))):
        p = old_images[i] if i < len(old_images) else (n, None)
        q = new_images[i] if i < len(new_images) else (n, None)
        if p != q:
            n = min(n, p[0], q[0])
            break
    return n


def attention_format(state, bits, group=64):
    """Select storage once, before writing the first token. Leave GDN intact."""
    if bits == 16:
        return state
    if bits not in (4, 8) or group not in (32, 64):
        raise ValueError("Unsupported attention precision")
    for i, layer in enumerate(state):
        if hasattr(layer, "offset"):
            if layer.offset or layer.keys is not None:
                raise ValueError("Cannot convert live attention state")
            state[i] = layer.to_quantized(group_size=group, bits=bits)
    return state


def capacity(layer):
    """Physical rows, including slack, for dense or affine packed attention."""
    first = layer.keys[0] if isinstance(layer.keys, (list, tuple)) else layer.keys
    return int(first.shape[2])


def state_position(state):
    offsets = {c.offset for c in state if hasattr(c, "offset")}
    if len(offsets) != 1:
        raise ValueError("nonuniform attention offsets")
    return int(offsets.pop())


def save_linear(state):
    # MLX replaces GatedDeltaNet's arrays on update. Copy the Python container.
    return [
        (type(c), list(c.cache), c.left_padding, c.lengths) for c in state if not hasattr(c, "offset")
    ]


@dataclass
class Reused:
    cache: list
    n: int
    common: int
    reason: str
    initial: list


class Checkpoints:
    def __init__(self, owner, extra=2, spacing=8192):
        self.owner = owner
        self.spacing = spacing
        self.extra = extra
        self.clear()

    def clear(self):
        self.state = None
        self.lean = False
        self.ids = []
        self.images = []
        self.marks = {}
        self.boundary = None
        self.anchor = None
        self.root = None
        self.parking = None
        self.prompt_end = 0
        self.pin = None

    def shed_spares(self):
        """Drop only optional history. Never touch the live KV or GDN cursor.

        Keep the latest safe stop and exact input retry for this request.
        New forks may be built from scratch on the next admitted request.
        """
        if not self.state or self.lean:
            return 0
        before = self.bytes()
        self.lean = True
        self.boundary = self.root = self.anchor = self.parking = self.pin = None
        self._prune()
        return max(0, before - self.bytes())

    def _mark(self, n):
        if n <= 0:
            return
        if state_position(self.state) != n:
            raise ValueError("checkpoint offset mismatch")
        self.marks[n] = save_linear(self.state)
        self._prune()

    def protect(self, anchor=None, root=None):
        """Keep a long system/tool prefix across both kinds of compaction.

        A text-only turn can spend the slot otherwise reserved for a picture
        boundary on the shared root. Never allocate both kinds of pin.
        """
        self.anchor = anchor or None
        self.root = (
            root
            if self.extra >= 2 and root and anchor and root < anchor and not self.images and not self.pin
            else None
        )
        self._prune()

    def _prune(self):
        if self.lean:
            keep = {self.prompt_end - 1, max(self.marks, default=0)}
            self.marks = {n: mark for n, mark in self.marks.items() if n in keep}
            return
        # Keep the original suffix boundary for edits and the final prefill
        # checkpoint for exact retries, even when a long decode adds marks.
        while len(self.marks) > self.extra + 2 + int(self.root in self.marks):
            protected = {self.boundary}
            if self.extra:
                protected.add(self.prompt_end - 1)
            if self.extra >= 2:
                protected.add(self.anchor)
                # If the whole retry would exceed the idle budget, retain
                # the deepest natural boundary we can actually park. Prefer
                # it to the 128-token tail when the regular slots are full.
                if self.parking:
                    protected = {self.prompt_end - 1, self.parking, self.anchor or self.boundary}
                protected.add(self.root)
            del self.marks[min(k for k in self.marks if k not in protected)]

    def _point(self, limit):
        n = max((pos for pos in self.marks if pos <= limit), default=0)
        if self.pin and n < self.pin[0] <= limit:
            return self.pin[0]
        return n

    def usable(self, ids, images):
        """Preview the real rollback cursor without changing the current branch."""
        prefix = compatible(self.ids, ids, self.images, images)
        return self._point(min(prefix, len(ids) - 1))

    def begin(self, owner, ids, images, make_empty):
        if owner is not self.owner or not ids:
            raise ValueError("Changed cache owner or empty input")
        self.lean = False
        prefix = compatible(self.ids, ids, self.images, images)
        limit = min(prefix, len(ids) - 1)
        if images and self.ids and not self.images:
            # The first visual turn is a particularly useful branch point.
            cut = min(limit, self.prompt_end, images[0][0])
            pt = max((n for n in self.marks if n <= cut), default=0)
            if pt:
                self.pin = (pt, self.marks[pt])
        choices = self.marks.copy()
        if self.pin:
            choices[self.pin[0]] = self.pin[1]
        n = self._point(limit)
        state = make_empty()
        if n:
            reason = "append" if n == len(self.ids) else "rewind"
            if len(self.state) != len(state):
                raise ValueError("Cache topology changed")
            # Validate first, then change any KV pointers. The GDN layers are
            # restored from the SAME boundary, never sliced at an arbitrary n.
            linear = iter(choices[n])
            for i, c in enumerate(self.state):
                if hasattr(c, "offset"):
                    if n > c.offset or type(c) is not type(state[i]):
                        raise ValueError("Invalid full-attention cursor")
                    state[i] = c
                else:
                    cls, buf, pad, lens = next(linear)
                    if type(state[i]) is not cls or pad is not None or lens is not None:
                        raise ValueError("Expected an unpadded recurrent checkpoint")
                    state[i].cache = list(buf)
            for c in state:
                if hasattr(c, "offset"):
                    c.offset = n
            self.marks = {k: v for k, v in self.marks.items() if k <= n}
            self.marks[n] = choices[n]
        else:
            reason = "cold" if self.state is None else "no_match"
            self.clear()
        if not images or (self.pin and self.pin[0] > n):
            self.pin = None
        # On a one-token replay the earlier boundary is still useful for
        # the *next* request if the client then edits its final question.
        if n != len(ids) - 1 or self.boundary not in self.marks:
            self.boundary = n or None
        self.prompt_end = len(ids)
        self.parking = None
        # Release an old text-only reservation on the transition to vision.
        # Keep the selected cursor even if another mark has to be evicted.
        if images:
            self.root = None
            self._prune()
        self.ids = list(ids)
        self.images = list(images)
        self.state = state
        self.begun = n
        self.next_mark = n + self.spacing
        return Reused(state, n, prefix, reason, sorted(choices))

    def progress(self, done, total, *, before_fork=False):
        n = self.begun + done
        if 0 < done < total and (
            done == total - 1 or (not self.lean and self.extra and (before_fork or n >= self.next_mark))
        ):
            self._mark(n)
            self.next_mark = n + self.spacing

    def rewind(self, pos):
        """Move both parts of a live cache to one checked recurrent boundary."""
        if pos not in self.marks or not 0 < pos <= state_position(self.state):
            raise ValueError("Invalid checkpoint position")
        linear = (c for c in self.state if not hasattr(c, "offset"))
        for c, (kind, buf, pad, lengths) in zip(linear, self.marks[pos], strict=True):
            if type(c) is not kind or pad is not None or lengths is not None:
                raise ValueError("Expected an unpadded recurrent checkpoint")
            c.cache = list(buf)
            c.left_padding = c.lengths = None
        for c in self.state:
            if hasattr(c, "offset"):
                c.offset = pos
        self.marks = {k: v for k, v in self.marks.items() if k <= pos}
        self.images = [pair for pair in self.images if pair[0] < pos]
        if self.pin and self.pin[0] > pos:
            self.pin = None

    def interrupt(self, ids):
        """Seal only evaluated prompt rows. No generation or image is reusable."""
        if not self.state or self.images or self.pin or self.ids[: len(ids)] != ids:
            return 0
        offset = state_position(self.state)
        if 0 < offset < len(ids) and offset not in self.marks:
            # A completed prefill chunk can serve as a new boundary. The
            # callback runs after all layers and recurrent arrays are ready.
            self._mark(offset)
        pos = max((n for n in self.marks if n < len(ids) and n <= offset), default=0)
        if not pos:
            return 0
        self.rewind(pos)
        self.ids = ids[:pos]
        self.prompt_end = pos + 1
        self.boundary = pos
        self.protect()
        self.parking = None
        return pos

    def close(self, generated, *, lookahead=2):
        pos = state_position(self.state)
        end = len(self.ids) + len(generated)
        if not len(self.ids) <= pos <= end + lookahead:
            self.clear()
            raise ValueError("Unexpected model cursor")
        if pos <= end:
            self._mark(pos)
        elif not self.marks:
            # Speculation can leave an unseen suffix past EOS, never index it.
            self.clear()
            return []
        else:
            # The speculative round committed beyond the first stop token.
            # Its live GDN state has no matching visible prefix. Release the
            # otherwise stranded extra copy, keeping the newest complete
            # checkpoint and its exact attention boundary for the next turn.
            pos = max(self.marks)
            if pos > end:
                self.clear()
                raise ValueError("Checkpoint beyond visible output")
            try:
                self.rewind(pos)
            except ValueError:
                self.clear()
                raise
        self.ids = (self.ids + list(generated))[:pos]
        return sorted(self.marks)

    def bytes(self):
        # Estimate payload and count shared arrays once. Excludes MLX workspaces.
        if not self.state:
            return 0
        memory = sum(c.nbytes for c in self.state if hasattr(c, "offset"))
        seen = {}
        copies = [*self.marks.values(), save_linear(self.state)]
        if self.pin:
            copies.append(self.pin[1])
        for block in copies:
            for _, buf, _, _ in block:
                for x in buf:
                    if x is not None:
                        seen[id(x)] = x.nbytes
        return int(memory + sum(seen.values()))
