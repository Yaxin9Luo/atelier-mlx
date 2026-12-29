"""Bounded, single-worker ownership of idle text branches.

A branch owns its live attention arrays. No two active branches may mutate the
same storage. A hybrid entry carries matching recurrent checkpoints with it.
"""

from __future__ import annotations

import time
from copy import copy
from dataclasses import dataclass

from .cache import Checkpoints, capacity, common
from .config import MIB
from .encoding import TokenIndex

ENTRY_OVERHEAD = 65536
TOKEN_OVERHEAD = 40


def aligned_boundary(matched, previous, current):
    """Only reuse rows the cold pass would have produced in the same shape.

    previous and current describe prefill (length, step), excluding the
    token handled by the autoregressive loop. Decoded rows are never a
    prefill segment. A fork may have less state than its original prompt.
    """
    n, step = current
    if not previous or previous[1] != step:
        return 0
    if previous == current and matched >= n:
        return n
    end = min(matched, previous[0], n)
    return end - end % step


def parking_limit(state, budget):
    """How many whole pages and one actual recurrent snapshot fit while idle?"""
    if budget <= ENTRY_OVERHEAD:
        return 0
    kv = [layer for layer in state if hasattr(layer, "offset")]
    if not kv or any(x.keys is None or x.step != kv[0].step for x in kv):
        return 0
    fixed = sum(
        x.nbytes for layer in state if not hasattr(layer, "offset") for x in layer.cache if x is not None
    )
    per_token = TOKEN_OVERHEAD + sum(c.nbytes // capacity(c) for c in kv)
    page = kv[0].step
    return max(0, (budget - fixed - ENTRY_OVERHEAD) // (page * per_token)) * page


def _copy_kv(layer, n, rows):
    """Materialize an independent allocation, including affine metadata."""
    import mlx.core as mx

    def resize(old):
        if isinstance(old, (tuple, list)):
            return tuple(resize(part) for part in old)
        new = mx.zeros((*old.shape[:2], rows, old.shape[-1]), dtype=old.dtype)
        if n:
            new[..., :n, :] = old[..., :n, :]
        return new

    keys, values = resize(layer.keys), resize(layer.values)
    mx.eval(keys, values)
    return keys, values


@dataclass
class Prompt:
    ids: list
    payload: object
    size: int
    marks: tuple | None = None
    parked_at: float = 0
    # Length of the original full prompt prefill (excludes the last input
    # token), and its chunk size. Cropping never creates a new partial chunk.
    prefill: tuple[int, int] | None = None
    tokens: TokenIndex | None = None

    @property
    def charge(self):
        # Budget tensor payload, the ID list, and an allowance for Python objects.
        extra = self.tokens.charge if self.tokens else 0
        return self.size + TOKEN_OVERHEAD * len(self.ids) + ENTRY_OVERHEAD + extra

    def usable(self, overlap, total, aligned=None):
        limit = min(overlap, total - 1)
        if self.marks is None:
            if aligned is not None:
                return aligned_boundary(limit, self.prefill, (total - 1, aligned))
            return limit
        return max((n for n in self.marks if n <= limit), default=0)

    def fork(self, n):
        """Copy just the common prefix for a shorter same-session side task.

        Attention arrays will be overwritten on append, so never use a view.
        The immutable recurrent tensors can be shared at a *recorded* boundary.
        """
        bank = self.payload if isinstance(self.payload, Checkpoints) else None
        src = bank.state if bank else self.payload
        if not isinstance(src, list) or not 0 < n <= len(self.ids):
            raise ValueError("No branch storage at requested prefix")
        if bank and (n not in bank.marks or bank.images or bank.pin):
            raise ValueError("Expected an exact text-only recurrent checkpoint")
        linear = iter(bank.marks[n] if bank else ())
        state = []
        for original in src:
            layer = copy(original)
            if hasattr(layer, "offset"):
                if n > layer.offset:
                    raise ValueError("Invalid prefix length")
                size = ((n + layer.step - 1) // layer.step) * layer.step
                layer.keys, layer.values = _copy_kv(original, n, size)
                layer.offset = n
            else:
                cls, buf, pad, lengths = next(linear)
                if type(layer) is not cls or pad is not None or lengths is not None:
                    raise ValueError("Expected an unpadded recurrent checkpoint")
                layer.cache = list(buf)
            state.append(layer)
        ids = self.ids[:n]
        if not bank:
            return Prompt(ids, state, sum(c.nbytes for c in state), prefill=self.prefill)
        split = Checkpoints(bank.owner, bank.extra, bank.spacing)
        split.ids, split.state = ids, state
        split.marks = {n: bank.marks[n]}
        split.boundary, split.prompt_end = n, n + 1
        return Prompt(ids, split, split.bytes(), (n,))

    @staticmethod
    def _one_mark_bytes(n, mark, page, slope):
        fixed = sum(x.nbytes for _, parts, _, _ in mark for x in parts if x is not None)
        rows = ((n + page - 1) // page) * page
        return ENTRY_OVERHEAD + TOKEN_OVERHEAD * n + rows * slope + fixed

    def retry_charge(self):
        """Minimum reservation to keep the hybrid's final prefill checkpoint.

        Reclaim redundant recurrent states before evicting another session.
        Never promise savings based on a guessed GDN state size.
        """
        bank = self.payload
        if not isinstance(bank, Checkpoints) or bank.images or bank.pin:
            return self.charge
        n = bank.prompt_end - 1
        if n not in bank.marks or not 32 <= n <= len(self.ids):
            return self.charge
        layers = [c for c in bank.state if hasattr(c, "offset")]
        if not layers or any(c.keys is None or c.step != layers[0].step for c in layers):
            return self.charge
        slope = sum(c.nbytes // capacity(c) for c in layers)
        needed = self._one_mark_bytes(n, bank.marks[n], layers[0].step, slope)
        return min(self.charge, needed)

    def parkable(self, limit):
        """Preview the largest useful idle cursor, without allocating or trimming."""
        if self.charge <= limit:
            return len(self.ids)
        bank = self.payload if isinstance(self.payload, Checkpoints) else None
        state = bank.state if bank else self.payload
        if not isinstance(state, list) or not state or limit <= ENTRY_OVERHEAD:
            return 0
        layers = [c for c in state if hasattr(c, "offset")]
        if not layers or any(c.keys is None for c in layers):
            return 0
        page = layers[0].step
        if any(c.step != page for c in layers):
            return 0
        slope = sum(c.nbytes // capacity(c) for c in layers)
        if bank:
            if bank.images or bank.pin:
                return 0
            # An exact retry needs the logits of the final token again.
            candidates = sorted(bank.marks, key=lambda n: (n == bank.prompt_end - 1, n), reverse=True)
            for n in candidates:
                needed = self._one_mark_bytes(n, bank.marks[n], page, slope)
                if 32 <= n <= len(self.ids) and needed <= limit:
                    return n
            return 0
        n = min(len(self.ids), ((limit - ENTRY_OVERHEAD) // (slope + TOKEN_OVERHEAD) // page) * page)
        if n < page or any(not c.is_trimmable() or c.offset < n for c in layers):
            return 0
        return n

    def fit(self, limit):
        """Trim only an exclusively owned idle branch at the planned cursor."""
        if self.charge <= limit:
            return self
        n = self.parkable(limit)
        if not n:
            return None
        bank = self.payload if isinstance(self.payload, Checkpoints) else None
        state = bank.state if bank else self.payload
        if bank:
            mark = bank.marks[n]
            # This branch has left the active slot. Invalidate all later
            # positions before any of its attention buffers can be reused.
            bank.rewind(n)
            bank.ids = bank.ids[:n]
            bank.marks = {n: mark}
            bank.protect()
            bank.parking = None
            bank.boundary = n
            bank.prompt_end = min(bank.prompt_end, n + 1)
            shrink(state, n, force=True)
            return Prompt(bank.ids, bank, bank.bytes(), (n,))
        for layer in state:
            layer.trim(layer.offset - n)
        shrink(state, n, force=True)
        return Prompt(self.ids[:n], state, sum(c.nbytes for c in state), prefill=self.prefill)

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
            kv_capacity=min(capacity(c) for c in layers),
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

    def expire(self, seconds, now=None):
        """Other clients' activity must not refresh a parked branch's TTL."""
        if not seconds or not self.idle:
            return 0
        threshold = (time.monotonic() if now is None else now) - seconds
        before = self.used
        while self.idle and self.idle[0][1].parked_at <= threshold:
            _, victim = self.idle.pop(0)
            self.used -= victim.charge
            self.evictions += 1
        return before - self.used

    def indexes(self, scope):
        for owner, entry in self.idle:
            if owner == scope and entry.tokens is not None:
                yield entry.tokens

    def park(self, scope, entry, stats=None, *, spans=None):
        if not self.budget or scope is None or not entry or not entry.ids:
            return
        entry.tokens = None
        original = entry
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
        if len(self.idle) >= 8:
            _, victim = self.idle.pop(0)
            self.used -= victim.charge
            self.evictions += 1
        entry.parked_at = time.monotonic()
        self.idle.append((scope, entry))
        self.used += entry.charge
        # CPU indexes are strictly opportunistic. Never trim a GPU checkpoint
        # or reject a branch just to keep its tokenizer acceleration.
        if self.used > self.budget:
            for _, item in self.idle:
                if item.tokens is not None:
                    self.used -= item.tokens.charge
                    item.tokens = None
                if self.used <= self.budget:
                    break
        if self.used > self.budget:
            self._balance(stats)
        if spans is not None and spans.scope == scope and self.idle and self.idle[-1][1] is original:
            index = spans.snapshot()
            if index is not None and self.used + index.charge <= self.budget:
                original.tokens = index
                self.used += index.charge

    def _balance(self, stats):
        """Keep recent retries first, then use remaining space for a deep prefix.

        Plan in bytes before cutting. A branch that has to shrink does not
        become younger, and no paged tensor is shared with the active writer.
        """
        pool = self.idle
        floors = [entry.retry_charge() for _, entry in pool]
        newer_min = sum(floors)
        newer_full = self.used
        self.idle = []
        self.used = saved = 0
        for (scope, entry), floor in zip(pool, floors, strict=True):
            original = entry.charge
            newer_full -= original
            newer_min -= floor
            room = self.budget - self.used
            # If several exact retries fit, use older branches' extra
            # checkpoints first to pay for newer ones. Leave at most one
            # partial oldest branch when the exact retries cannot all fit.
            target = min(room - newer_min, max(floor, room - newer_full))
            if target < original:
                if target < floor and entry.parkable(target) < 512:
                    self.evictions += 1
                    continue
                reduced = entry.fit(target)
                if not reduced or reduced.charge > target:
                    self.evictions += 1
                    continue
                reduced.parked_at = entry.parked_at
                saved += original - reduced.charge
                entry = reduced
            self.idle.append((scope, entry))
            self.used += entry.charge
        if saved and stats is not None:
            stats["idle_trim_mib"] = round(saved / MIB, 2)

    def _route(self, current, previous, turn, ids, aligned):
        """Select a rollback without moving or copying any model state."""
        same = previous == turn.scope
        overlap = common(current.ids, ids) if same and current else 0
        best = current.usable(overlap, len(ids), aligned) if same and current else 0
        found = None
        if not turn.images:
            for i in range(len(self.idle) - 1, -1, -1):
                scope, entry = self.idle[i]
                if scope != turn.scope:
                    continue
                count = entry.usable(common(entry.ids, ids), len(ids), aligned)
                if count > best:
                    best, found = count, i
        # Short shared template openers are unlikely to belong to the same
        # branch. Don't throw away a long task for an unrelated side request.
        fork = (
            current
            and len(current.ids) >= 256
            and (overlap < 32 or (not best and overlap * 2 < len(current.ids)))
        )
        # A summary, file lookup or small parallel task can have the same
        # system/tools but diverge far before the active tip. A large original
        # may still have a much deeper *parkable* prefix than the fork itself.
        # Check this without moving either cursor or assigning a second owner.
        side = (
            found is None
            and same
            and current
            and best >= 32
            and len(current.ids) - overlap >= 512
            and 2 * (len(ids) - overlap) <= len(current.ids) - overlap
            and current.parkable(self.budget) - overlap >= 512
        )
        stay = found is None and same and not (fork or side)
        return best, found, stay, side

    def credit(self, current, previous, turn, ids, *, aligned=None):
        """Credit only a direct continuation or a no-copy branch exchange.

        Rebalancing or cropping a parked branch can allocate a new layer.
        Decline credit if the previous active entry cannot fit as-is. Never
        release a different branch or refresh its TTL just to admit a job.
        """
        if turn.images:
            return 0
        best, found, stay, _ = self._route(current, previous, turn, ids, aligned)
        if stay:
            return best
        if found is None:
            return 0
        _, selected = self.idle[found]
        if current and self.used - selected.charge + current.charge > self.budget:
            return 0
        return best

    def switch(self, backend, previous, turn, ids, stats, *, aligned=None, spans=None):
        """Activate only a verifiable match in this scope. An ordinary continuation
        keeps its active cache. Preserve unrelated forks without deep-copying KV.
        """
        if previous == turn.scope and turn.images:
            return
        current = backend.prompt()
        best, found, stay, side = self._route(current, previous, turn, ids, aligned)
        if stay:
            return
        selected = None
        if found is not None:
            _, selected = self.idle.pop(found)
            self.used -= selected.charge
            selected.tokens = None
        elif side:
            selected = current.fork(best)
            stats.update(fork_prefix=best)
        self.park(previous, current, stats, spans=spans)
        backend.activate(selected)
        stats["hot_hit"] = int(found is not None)

    def metrics(self):
        return dict(
            idle_mib=round(self.used / MIB, 2), idle_branches=len(self.idle), evictions=self.evictions
        )


def seal(caches, end):
    """Free unused pages and recreate the last page without generated rows."""
    for layer in caches:
        if not hasattr(layer, "offset"):
            continue
        if layer.offset != end or capacity(layer) < end:
            raise ValueError("Uncommitted attention rows")
        if capacity(layer) > end:
            target = ((end + layer.step - 1) // layer.step) * layer.step
            layer.keys, layer.values = _copy_kv(layer, end, target)


def grow_text(caches, wanted):
    """Reserve native or packed text KV without one deep copy per chunk.

    The pinned MLX-LM caches expose the layout only after the first chunk.
    Copy only live positions, materializing one layer before the next. An
    ordinary update_and_fetch remains legal for a partially reserved batch.
    """
    if not caches or caches[0].keys is None:
        return 0
    for layer in caches:
        page = layer.step
        target = ((wanted + page - 1) // page) * page
        if target > capacity(layer):
            layer.keys, layer.values = _copy_kv(layer, layer.offset, target)
    return min(capacity(layer) for layer in caches)


def shrink(caches, wanted, *, force=False):
    """Physically release excess capacity after a large rewind, one layer at
    a time. Slicing alone leaves the old allocation alive. Never touch GDN.
    """
    released = 0
    for layer in caches:
        if not hasattr(layer, "offset") or layer.keys is None:
            continue
        current = capacity(layer)
        page = layer.step
        target = ((max(wanted, layer.offset) + page - 1) // page) * page
        if target >= current or (not force and current - target < max(512, current // 4)):
            continue

        keys, values = _copy_kv(layer, layer.offset, target)
        before = layer.nbytes
        layer.keys, layer.values = keys, values
        released += int(before - layer.nbytes)
    return released
