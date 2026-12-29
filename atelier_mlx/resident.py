"""Bounded, single-worker ownership of idle text branches.

A branch owns its live attention arrays. No two active branches may mutate the
same storage. A hybrid entry carries matching recurrent checkpoints with it.
"""

from __future__ import annotations

from dataclasses import dataclass

from .cache import Checkpoints, common
from .config import MIB


@dataclass
class Prompt:
    ids: list
    payload: object
    size: int
    marks: tuple | None = None

    @property
    def charge(self):
        # Budget tensor payload, the ID list, and an allowance for Python objects.
        return self.size + 40 * len(self.ids) + 65536

    def usable(self, overlap, total):
        limit = min(overlap, total - 1)
        if self.marks is None:
            return limit
        return max((n for n in self.marks if n <= limit), default=0)

    def fit(self, limit):
        """Reduce an exclusively owned, idle cache to a useful exact prefix.

        Full attention can trim at a page. Hybrid needs a complete matching
        mark. Keep one recurrent state, preferably the exact retry boundary.
        Never manufacture a recurrent state from neighboring tokens.
        """
        if self.charge <= limit:
            return self
        bank = self.payload if isinstance(self.payload, Checkpoints) else None
        state = bank.state if bank else self.payload
        if not isinstance(state, list) or not state or limit <= 65536:
            return None
        layers = [c for c in state if hasattr(c, "offset")]
        if not layers or any(c.keys is None for c in layers):
            return None
        page = layers[0].step
        if any(c.step != page for c in layers):
            return None
        slope = sum((c.keys.nbytes + c.values.nbytes) // int(c.keys.shape[2]) for c in layers)
        if bank:
            if bank.images or bank.pin:
                return None
            # An exact retry needs the logits of the final token again.
            candidates = sorted(bank.marks, key=lambda n: (n == bank.prompt_end - 1, n), reverse=True)
            for n in candidates:
                mark = bank.marks[n]
                fixed = sum(x.nbytes for _, parts, _, _ in mark for x in parts if x is not None)
                needed = 65536 + 40 * n + ((n + page - 1) // page) * page * slope + fixed
                if 32 <= n <= len(self.ids) and needed <= limit:
                    break
            else:
                return None
            # This branch has left the active slot. Invalidate all later
            # positions before any of its attention buffers can be reused.
            saved = iter(mark)
            for layer in state:
                if hasattr(layer, "offset"):
                    if n > layer.offset:
                        raise ValueError("Invalid cache position during eviction")
                    layer.offset = n
                else:
                    cls, buf, pad, lengths = next(saved)
                    if type(layer) is not cls or pad is not None or lengths is not None:
                        raise ValueError("Unexpected recurrent state during eviction")
                    layer.cache = list(buf)
            bank.ids = bank.ids[:n]
            bank.marks = {n: mark}
            bank.anchor = None
            bank.boundary = n
            bank.prompt_end = min(bank.prompt_end, n + 1)
            shrink(state, n, force=True)
            return Prompt(bank.ids, bank, bank.bytes(), (n,))
        n = min(len(self.ids), ((limit - 65536) // (slope + 40) // page) * page)
        if n < page or any(not c.is_trimmable() or c.offset < n for c in layers):
            return None
        for layer in layers:
            layer.trim(layer.offset - n)
        shrink(state, n, force=True)
        return Prompt(self.ids[:n], state, sum(c.nbytes for c in layers))

    def layout(self):
        bank = self.payload if isinstance(self.payload, Checkpoints) else None
        state = bank.state if bank else self.payload
        if not isinstance(state, list):
            return {}
        layers = [c for c in state if hasattr(c, "offset") and c.keys is not None]
        if not layers:
            return {}
        kv = sum(c.nbytes for c in layers)
        return dict(
            kv_mib=round(kv / MIB, 2),
            recurrent_mib=round(max(0, self.size - kv) / MIB, 2),
            kv_capacity=min(int(c.keys.shape[2]) for c in layers),
            checkpoints=len(self.marks or ()),
        )


class Branches:
    def __init__(self, mib):
        self.budget = mib * MIB
        self.idle = []
        self.used = 0
        self.evictions = 0

    def clear(self):
        freed = self.used
        self.evictions += len(self.idle)
        self.idle.clear()
        self.used = 0
        return freed

    def park(self, scope, entry, stats=None):
        if not self.budget or scope is None or not entry or not entry.ids:
            return
        if entry.charge > self.budget:
            before = entry.charge
            entry = entry.fit(self.budget)
            if not entry or entry.charge > self.budget:
                self.evictions += 1
                return
            if stats is not None:
                stats.update(
                    park_saved_mib=round((before - entry.charge) / MIB, 2), parked_prefix=len(entry.ids)
                )
        while self.idle and (self.used + entry.charge > self.budget or len(self.idle) >= 8):
            _, victim = self.idle.pop(0)
            self.used -= victim.charge
            self.evictions += 1
        self.idle.append((scope, entry))
        self.used += entry.charge

    def switch(self, backend, previous, turn, ids, stats):
        """Activate only a verifiable match in this scope. An ordinary continuation
        keeps its active cache. Preserve unrelated forks without deep-copying KV.
        """
        same = previous == turn.scope
        if same and turn.images:
            return
        current = backend.prompt()
        overlap = common(current.ids, ids) if same and current else 0
        best = current.usable(overlap, len(ids)) if same and current else 0
        found = None
        if not turn.images:
            for i in range(len(self.idle) - 1, -1, -1):
                scope, entry = self.idle[i]
                if scope != turn.scope:
                    continue
                count = entry.usable(common(entry.ids, ids), len(ids))
                if count > best:
                    best, found = count, i
        # Short shared template openers are unlikely to belong to the same
        # branch. Don't throw away a long task for an unrelated side request.
        fork = current and len(current.ids) >= 256 and overlap < 32
        if found is None and same and not fork:
            return
        selected = None
        if found is not None:
            _, selected = self.idle.pop(found)
            self.used -= selected.charge
        self.park(previous, current, stats)
        backend.activate(selected)
        stats["hot_hit"] = int(selected is not None)

    def metrics(self):
        return dict(
            idle_mib=round(self.used / MIB, 2), idle_branches=len(self.idle), evictions=self.evictions
        )


def shrink(caches, wanted, *, force=False):
    """Physically release excess capacity after a large rewind, one layer at
    a time. Slicing alone leaves the old allocation alive. Never touch GDN.
    """
    import mlx.core as mx

    released = 0
    for layer in caches:
        if not hasattr(layer, "offset") or layer.keys is None:
            continue
        current = int(layer.keys.shape[2])
        page = layer.step
        capacity = ((max(wanted, layer.offset) + page - 1) // page) * page
        if capacity >= current or (not force and current - capacity < max(512, current // 4)):
            continue

        def resize(old, n=layer.offset, size=capacity):
            new = mx.zeros((*old.shape[:2], size, old.shape[-1]), dtype=old.dtype)
            if n:
                new[..., :n, :] = old[..., :n, :]
            return new

        keys, values = resize(layer.keys), resize(layer.values)
        mx.eval(keys, values)
        released += int(layer.nbytes - keys.nbytes - values.nbytes)
        layer.keys, layer.values = keys, values
    return released
