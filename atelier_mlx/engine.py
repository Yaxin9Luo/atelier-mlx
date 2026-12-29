"""One worker owns one model, one active state and optional idle branches."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass

from .cache import common
from .capacity import request_budget
from .config import MIB, load_json
from .context import ToolWindows
from .encoding import TextSpans, supports
from .memory import InsufficientRoom, ReserveLost, WorkerGuard, read_vm
from .protocol import ContextFull, Invalid, Visible, qwen_tokens
from .resident import Branches
from .snapshots import Snapshots


@dataclass
class Completion:
    parts: list
    stats: dict
    finish: str
    token_ids: tuple = ()


@dataclass(slots=True, repr=False)
class WakeInput:
    """Transient CPU work for exactly the pending job that requested a wake."""

    turn: object
    policy: object
    payload: tuple
    encoding: object


def noop(*args, **kwargs):
    pass


def _inputs(turn, policy, windows, backend, encode, *, vision, count):
    """Render the same prompt for a live forward and a CPU-only budget probe."""
    measured, cut = {}, None
    if policy.compact_tools:
        disk = getattr(backend, "disk", None)
        source = {"resume": disk.resume_cut} if isinstance(disk, Snapshots) else {}
        # Full-attention text can roll back in RAM. A segmented disk
        # snapshot still needs a durable parent before the next tool edit.
        segmented = isinstance(disk, Snapshots) and disk.interval > 0
        ids, measured, cut = windows.plan(
            turn, policy, encode, anchor=(vision or segmented) and not count, **source
        )
    else:
        ids = encode(turn.messages)
    preview = count and turn.preflight
    if not preview and len(ids) > policy.context:
        raise ContextFull()
    n = backend.estimate(ids, turn.images) if vision else len(ids)
    if not preview and n + (0 if count else turn.cap) > policy.context:
        raise ContextFull()
    return ids, n, measured, cut


def offline():
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        TOKENIZERS_PARALLELISM="false",
    )


class Counter:
    """Standby keeps only a tokenizer, image sizing rules and excerpt digests.

    Never capture a backend or a method bound to it. Either would keep the
    entire model alive. No previous token IDs or image features are needed.
    """

    def __init__(self, spec, policy, tok, disk, geometry):
        self.spec = spec
        self.policy = policy
        self.tok = tok
        self.disk = disk
        self.windows = ToolWindows()
        self.geometry = geometry

    @classmethod
    def detach(cls, engine):
        backend = engine.backend
        geometry = None
        if engine.spec.vision:
            config = backend.model.config
            geometry = config.video_token_id, config.image_token_id, backend.vision.pre
        counter = cls(engine.spec, engine.policy, backend.tok, backend.disk, geometry)
        counter.windows.cuts.update(engine.windows.cuts)
        return counter

    @classmethod
    def start(cls, spec, policy, disk):
        """No model creation, weight tensor mapping or accelerator forwards."""
        offline()
        from mlx_lm.utils import load_config, load_tokenizer

        # Match the respective native paths. The text checkpoint's
        # generation_config can extend the set of stop tokens.
        config = load_json(spec.path / "config.json") if spec.vision else load_config(spec.path)
        tok = load_tokenizer(spec.path, eos_token_ids=config.get("eos_token_id"))
        geometry = None
        if spec.vision:
            from .backends.pixels import load_processor

            geometry = config["video_token_id"], config["image_token_id"], load_processor(spec.path)
        return cls(spec, policy, tok, disk, geometry)

    def resources(self, spec, policy):
        """Only hand back this worker's CPU assets, after its file stamp check."""
        if self.spec is not spec or self.policy is not policy:
            raise ValueError("Standby counter belongs to another model or policy")
        if bool(self.geometry) != spec.vision:
            raise ValueError("Standby processor does not match this backend")
        return self.tok, self.geometry[2] if self.geometry else None

    def estimate(self, ids, images):
        from .backends.pixels import Pixels

        video, placeholder, processor = self.geometry
        if video in ids:
            raise ValueError("Unsupported video marker")
        return Pixels.measure(ids, images, placeholder, processor)

    def _render(self, turn, count, encoding=None):

        def encode(messages):
            return qwen_tokens(self.tok, messages, turn.tools, turn.mode, encoding=encoding)

        try:
            return _inputs(
                turn,
                self.policy,
                self.windows,
                self,
                encode,
                vision=self.geometry is not None,
                count=count,
            )
        except (MemoryError, ContextFull):
            raise
        except Exception as e:
            raise Invalid("Invalid template, media or input + output context budget") from e

    def _encoding(self, turn, *, counting=False):
        if turn.images:
            return None
        # Standby probes can receive the entire history of a project. Bound
        # temporary tokenizer buffers before the first cut. A small count is
        # cheaper as one call. Never commit IDs from a probe across requests.
        if counting and sum(len(m.get("content") or "") for m in turn.messages) < 65536:
            return None
        if supports(self.tok):
            return TextSpans(self.tok, self.policy.context).prepare(turn.scope)
        return None

    def prepare(self, turn, count=False, *, stats=None):
        if not count:
            raise Invalid("Standby only accepts token counts")
        _, n, measured, _ = self._render(turn, True, self._encoding(turn, counting=True))
        if stats is not None:
            stats.update(measured)
        return n

    def admit(self, turn):
        """Refuse a bad generation before creating a model or any GPU arrays."""
        encoding = self._encoding(turn)
        payload = self._render(turn, False, encoding)
        if encoding is not None:
            encoding.retain(payload[0])
        return WakeInput(turn, self.policy, payload, encoding)


class Engine:
    spans = None
    retained_input = 0
    windows = None
    reserve_mib = 0

    def __init__(self, spec, policy, *, resources=None, load_check=None):
        if policy.aligned_prefill and spec.vision:
            raise ValueError("Full-attention text model required for aligned prefill")
        tok, processor = resources if resources is not None else (None, None)
        self.guard = WorkerGuard(spec)
        offline()
        import mlx.core as mx

        mx.set_cache_limit(384 * MIB)
        if spec.vision:
            from .backends.vision import Vision

            self.backend = Vision(spec, tokenizer=tok, processor=processor, load_check=load_check)
        else:
            from .backends.text import Text

            self.backend = Text(spec, tokenizer=tok)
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

    def _credit(self, turn, ids):
        # Disk and image paths may need separate destination buffers.
        if turn.images or self.backend.disk is not None:
            return 0
        active = self.backend.prompt()
        aligned = self.policy.chunk(len(ids)) if self.policy.aligned_prefill else None
        if self.policy.hot_mib:
            return self.branches.credit(active, self.scope, turn, ids, aligned=aligned)
        if active is None or self.scope != turn.scope:
            return 0
        return active.usable(common(active.ids, ids), len(ids), aligned)

    def _admit_memory(self, turn, ids, n, stats):
        """Optional worker-side check before moving cursors or encoding images."""
        vm = read_vm()
        size = n + turn.cap
        gross = self.reserve_mib + request_budget(self.spec, self.policy, size)
        floor = gross
        if vm and vm.pressure == 1 and gross > vm.reclaimable:
            # Only pay for this extra prefix check when room is tight.
            floor = self.reserve_mib + request_budget(
                self.spec, self.policy, size, credit=self._credit(turn, ids)
            )
        if not vm or vm.pressure != 1 or vm.reclaimable < floor:
            raise InsufficientRoom(floor)
        if stats is not None:
            stats["request_floor_mib"] = floor
            if gross > floor:
                stats["credited_mib"] = gross - floor

    def prepare(self, turn, count=False, *, stats=None, accepted=None, wake=None):
        encoding = None
        if self.spans and not turn.images:
            parked = self.branches.indexes(turn.scope) if self.policy.hot_mib else ()
            encoding = self.spans.prepare(turn.scope, parked=parked)

        def encode(messages):
            return qwen_tokens(self.backend.tok, messages, turn.tools, turn.mode, encoding=encoding)

        try:
            if wake is None:
                ids, n, measured, cut = _inputs(
                    turn,
                    self.policy,
                    self.windows,
                    self.backend,
                    encode,
                    vision=self.spec.vision,
                    count=count,
                )
            else:
                if count or wake.turn is not turn or wake.policy is not self.policy:
                    raise Invalid("Standby input belongs to a different request")
                ids, n, measured, cut = wake.payload
                if wake.encoding is not None and self.spans is not None:
                    encoding = wake.encoding
                    encoding.owner = self.spans
            if count:
                # An explicit preflight may count drafts that do not fit.
                # No KV allocation, model forward, eviction or cut is committed.
                if stats is not None:
                    stats.update(measured)
                return n
            self.policy.check(n, turn.cap)
            if self.reserve_mib:
                self._admit_memory(turn, ids, n, stats)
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
                    spans=self.spans,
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
        except (MemoryError, ContextFull, InsufficientRoom):
            raise
        except Exception as e:
            if not count:
                self.reset()
            raise Invalid("Invalid template, media or input + output context budget") from e
        return ids, anchors

    def _running_guard(self, sample):
        """Give back optional state before ending an admitted turn."""
        if not self.reserve_mib or sample is None or sample.reclaimable >= self.reserve_mib:
            return None
        freed = self.trim_working_set()
        fresh = read_vm()
        if not fresh or fresh.pressure != 1 or fresh.reclaimable < self.reserve_mib:
            raise ReserveLost("Available memory fell below the active reserve")
        return freed

    def run(self, turn, update=noop, emit=noop, *, keep_tokens=False, wake=None):
        import mlx.core as mx

        self.retained_input = 0

        def progress(**metrics):
            sample = self.guard.check()
            if metrics.get("phase") in ("prefill", "decode"):
                if self.reserve_mib and metrics.get("prefill_checks") and sample is None:
                    # A short layer group can fall between the worker's
                    # rate-limited swap polls. Still check the opted-in margin.
                    sample = read_vm()
                released = self._running_guard(sample)
                if released is not None:
                    stats["reserve_trim"] = metrics["reserve_trim"] = 1
                    stats["reserve_freed_mib"] = metrics["reserve_freed_mib"] = round(
                        stats.get("reserve_freed_mib", 0) + released / MIB, 2
                    )
            update(**metrics)

        mx.synchronize()
        mx.clear_cache()
        mx.reset_peak_memory()
        start = time.monotonic()
        progress(phase="prepare")
        stats = {}
        before = self.windows.cuts.copy() if self.policy.compact_tools else None
        accepted = []
        ids, anchors = self.prepare(
            turn, stats=stats, accepted=accepted, **({"wake": wake} if wake else {})
        )
        del wake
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
        extra = {"guarded": True} if self.reserve_mib and self.spec.vision else {}
        stream = self.backend.generate(ids, anchors, turn, self.policy, stats, progress, **extra)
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
        except BaseException as exc:
            try:
                stream.close()
            finally:
                self.reset()
                if isinstance(exc, ReserveLost) and before is not None:
                    self.windows.cuts = before
            raise
