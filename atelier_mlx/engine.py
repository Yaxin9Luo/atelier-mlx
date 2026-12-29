"""One worker owns one model, one active state and optional idle branches."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass

from .cache import common
from .config import MIB
from .context import ToolWindows
from .encoding import TextSpans, supports
from .memory import WorkerGuard, read_vm
from .protocol import ContextFull, Invalid, Visible, qwen_tokens
from .resident import Branches
from .snapshots import Snapshots


@dataclass
class Completion:
    parts: list
    stats: dict
    finish: str
    token_ids: tuple = ()


def noop(*args, **kwargs):
    pass


class Engine:
    spans = None
    retained_input = 0

    def __init__(self, spec, policy):
        if policy.aligned_prefill and spec.vision:
            raise ValueError("Full-attention text model required for aligned prefill")
        self.guard = WorkerGuard(spec)
        os.environ.update(
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            HF_HUB_DISABLE_TELEMETRY="1",
            TOKENIZERS_PARALLELISM="false",
        )
        import mlx.core as mx

        mx.set_cache_limit(384 * MIB)
        if spec.vision:
            from .backends.vision import Vision

            self.backend = Vision(spec)
        else:
            from .backends.text import Text

            self.backend = Text(spec)
        self.spec = spec
        self.policy = policy
        self.scope = None
        self.windows = ToolWindows()
        if supports(self.backend.tok):
            self.spans = TextSpans(self.backend.tok, policy.context)
        self.branches = Branches(policy.hot_mib)

    def reset(self):
        self.discard_active()
        self.windows.clear()
        if self.policy.hot_mib:
            self.branches.clear()

    def discard_active(self):
        """A cancelled generation may have partially advanced its active KV.
        Other parked branches are independently owned and remain valid.
        """
        self.backend.reset()
        if self.spans:
            self.spans.clear()
        self.scope = None
        self.retained_input = 0

    def _interrupt(self, ids, turn, stats):
        """Only real, evaluated input is eligible, only on a normal device."""
        if self.policy.resume_input and not turn.images and stats.get("input") == len(ids):
            import mlx.core as mx

            sample = read_vm()
            if sample and sample.pressure == 1 and sample.reclaimable > 1024:
                mx.synchronize()
                if self.spans:
                    self.spans.clear()
                self.retained_input = self.backend.interrupt(ids)
                if self.retained_input:
                    mx.clear_cache()
                    return
        self.discard_active()

    def close(self):
        self.backend.close()
        if self.spans:
            self.spans.clear()
        self.scope = None
        self.windows.clear()
        self.branches.clear()

    def shed_idle(self, older_than=0):
        freed = self.branches.expire(older_than) if older_than else self.branches.clear()
        # TTL only touches expired entries. A pressure event can also
        # reclaim dormant rollback points on the foreground project.
        if not older_than and self.spec.vision:
            freed += self.backend.bank.shed_spares()
        if freed:
            import mlx.core as mx

            mx.clear_cache()
        return freed

    def residency(self):
        """Read at a worker boundary only. Never inspect arrays on an HTTP thread."""
        stats = dict(cache_mib=0, kv_mib=0, kv_capacity=0, recurrent_mib=0, checkpoints=0)
        if self.spec.vision and self.backend.bank.images:
            stats.update(self.backend.picture_memory())
        elif active := self.backend.prompt():
            stats["cache_mib"] = round(active.size / MIB, 2)
            stats.update(active.layout())
            if self.spec.vision:
                bank = self.backend.bank
                if bank.parking and bank.parking in bank.marks:
                    stats["park_anchor"] = bank.parking
                if bank.root and bank.root in bank.marks:
                    stats["pinned_root"] = bank.root
        if self.policy.hot_mib:
            stats.update(self.branches.metrics())
        return stats

    def trim_working_set(self):
        """React once within a long request. Never evict its live prefix."""
        import mlx.core as mx

        freed = self.branches.clear()
        if self.spans:
            self.spans.clear()
        if self.spec.vision:
            self.backend.conserve = True
            freed += self.backend.bank.shed_spares()
        mx.clear_cache()
        return freed

    def release_prefixes(self):
        """Release token state on the worker thread. Leave the model loaded.

        Compaction cursors contain hashes only. Keep them so that expiry
        does not change how an accepted client history is rendered.
        """
        import mlx.core as mx

        before = mx.get_active_memory()
        self.discard_active()
        self.branches.clear()
        mx.synchronize()
        mx.clear_cache()
        return max(0, before - mx.get_active_memory())

    def prepare(self, turn, count=False, *, stats=None, accepted=None):
        encoding = self.spans.prepare(turn.scope) if self.spans and not turn.images else None

        def encode(messages):
            return qwen_tokens(self.backend.tok, messages, turn.tools, turn.mode, encoding=encoding)

        try:
            measured = {}
            if self.policy.compact_tools:
                disk = getattr(self.backend, "disk", None)
                source = {"resume": disk.resume_cut} if isinstance(disk, Snapshots) else {}
                ids, measured, cut = self.windows.plan(
                    turn, self.policy, encode, anchor=self.spec.vision and not count, **source
                )
            else:
                ids = encode(turn.messages)
            preview = count and turn.preflight
            if not preview and len(ids) > self.policy.context:
                raise ContextFull()
            # Counting must not evict a warm session or invoke the vision tower.
            n = self.backend.estimate(ids, turn.images) if self.spec.vision else len(ids)
            if not preview and n + (0 if count else turn.cap) > self.policy.context:
                raise ContextFull()
            if count:
                # An explicit preflight may count drafts that do not fit.
                # No KV allocation, model forward, eviction or cut is committed.
                if stats is not None:
                    stats.update(measured)
                return n
            self.policy.check(n, turn.cap)
            if (
                self.policy.cache_edits
                and self.spec.vision
                and stats is not None
                and not turn.images
                and turn.tools
            ):
                # A client handoff can replace everything after the system
                # and tool definitions. Compute a conservative, template-aware
                # boundary rather than subtracting a guessed message length.
                pos = next((i for i, m in enumerate(turn.messages) if m["role"] != "system"), 0)
                probe = encode(turn.messages[:pos] + [dict(role="user", content="")])
                fork = common(ids, probe)
                # When the next log edit needs its own recurrent mark, only
                # pin a second position for a substantial shared template.
                tool = measured.get("tool_anchor")
                if (512 if tool else 128) <= fork < (tool or n - 1):
                    stats["root_anchor"] = fork
            if self.policy.hot_mib:
                self.branches.switch(
                    self.backend,
                    self.scope,
                    turn,
                    ids,
                    stats if stats is not None else {},
                    aligned=self.policy.chunk(n) if self.policy.aligned_prefill else None,
                )
            elif self.scope != turn.scope:
                self.backend.reset()
            self.scope = turn.scope
            ids, anchors = self.backend.expand(ids, turn.images)
            if len(ids) != n:
                raise Invalid("Image token count changed during encoding")
            if encoding is not None:
                encoding.commit(ids, stats)
            elif self.spans:
                self.spans.clear()
            if self.policy.compact_tools:
                self.windows.commit(turn.scope, cut)
                if cut and accepted is not None:
                    accepted.append(cut)
                if stats is not None:
                    stats.update(measured)
            if stats is not None:
                stats.update(requested_output=turn.cap, headroom=self.policy.context - n - turn.cap)
        except (MemoryError, ContextFull):
            raise
        except Exception as e:
            if not count:
                self.reset()
            raise Invalid("Invalid template, media or input + output context budget") from e
        return ids, anchors

    def run(self, turn, update=noop, emit=noop, *, keep_tokens=False):
        import mlx.core as mx

        self.retained_input = 0

        def progress(**metrics):
            self.guard.check()
            update(**metrics)

        mx.synchronize()
        mx.clear_cache()
        mx.reset_peak_memory()
        start = time.monotonic()
        progress(phase="prepare")
        stats = {}
        before = self.windows.cuts.copy() if self.policy.compact_tools else None
        accepted = []
        ids, anchors = self.prepare(turn, stats=stats, accepted=accepted)
        prepared = time.monotonic()
        stats.update(phase="prefill", images=len(turn.images), prepare_s=round(prepared - start, 5))

        def on_answer(segment):
            if "visible_s" not in stats:
                stats["visible_s"] = round(time.monotonic() - start, 5)
                update(visible_s=stats["visible_s"])
            emit(segment)

        visible = Visible(turn.mode, turn.tools, on_answer)
        tokens = []
        first = None
        finish = None
        stream = self.backend.generate(ids, anchors, turn, self.policy, stats, progress)
        if self.policy.grouped_kv:
            from .backends.packed import stream as packed_stream

            stream = packed_stream(stream, self.spec.vision, self.policy.kv_bits, stats)
        try:
            for token, part, reason in stream:
                finish = reason
                now = time.monotonic()
                tokens.append(token)
                if first is None:
                    first = now
                    stats.update(ttft_s=round(first - start, 5))
                visible.add(part)
                progress(
                    phase="decode",
                    output=len(tokens),
                    ttft_s=stats["ttft_s"],
                    decode_tps=round((len(tokens) - 1) / max(now - first, 0.00001), 2),
                )
            if first is None or not finish:
                raise RuntimeError("No completion")
            parts = visible.finish(limited=finish == "length")
            if accepted and isinstance(self.backend.disk, Snapshots):
                self.backend.disk.remember_cut(turn.scope, accepted[0], stats)
            stats["prefill_done"] = stats["input"] - stats["reused"]
            end = time.monotonic()
            stats.update(self.residency())
            stats.update(
                phase="done",
                output_limit=int(finish == "length"),
                tool_rejected=int(
                    visible.tail is not None and not any(p["type"] == "tool_use" for p in parts)
                ),
                output=len(tokens),
                seconds=round(end - start, 5),
                decode_s=round(end - first, 5),
                decode_tps=round((len(tokens) - 1) / max(end - first, 0.00001), 2),
                peak_mib=round(mx.get_peak_memory() / MIB, 1),
                active_mib=round(mx.get_active_memory() / MIB, 1),
                calls=sum(p["type"] == "tool_use" for p in parts),
                tool_results=sum(m["role"] == "tool" for m in turn.messages),
            )
            return Completion(parts, stats, finish, tuple(tokens) if keep_tokens else ())
        except ConnectionAbortedError:
            if before is not None:
                self.windows.cuts = before
            try:
                stream.close()
                self._interrupt(ids, turn, stats)
            except Exception:
                # Never keep a partly rebuilt branch after a failed recovery.
                self.discard_active()
            raise
        except BaseException:
            try:
                stream.close()
            finally:
                self.reset()
            raise
