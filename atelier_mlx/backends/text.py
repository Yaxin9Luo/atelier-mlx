"""Full attention can resume at any shared token boundary."""

from __future__ import annotations

from ..cache import attention_format, common, state_position
from ..config import MIB
from ..resident import Prompt, aligned_boundary, grow_text, seal, shrink
from .lookup import enabled


def parent_end(prompt, cursor, interval, alignment):
    """An aligned page must also stop before a changing assistant opener."""
    end = min(cursor, max(0, prompt - 128)) if interval else cursor
    return end - end % alignment if alignment else end


class Text:
    disk = None

    def __init__(self, spec, *, tokenizer=None):
        if tokenizer is None:
            from mlx_lm import load

            self.model, self.tok = load(str(spec.path))
        else:
            from mlx_lm.utils import load_model

            self.model, _ = load_model(spec.path)
            self.tok = tokenizer
        self.model.eval()
        self.reset()

    def reset(self):
        self.state = None
        self.history = []
        self.prefill = None

    close = reset

    def prompt(self):
        if not self.state or not self.history:
            return None
        return Prompt(self.history, self.state, sum(c.nbytes for c in self.state), prefill=self.prefill)

    def interrupt(self, ids):
        if not self.state:
            return 0
        current = state_position(self.state)
        pos = min(current, len(ids) - 1)
        if pos <= 0:
            return 0
        for layer in self.state:
            if not layer.is_trimmable() or layer.trim(current - pos) != current - pos:
                raise ValueError("Unable to restore input cursor")
        seal(self.state, pos)
        self.history = ids[:pos]
        if self.disk:
            self.disk.rewind(self.state, pos)
        return pos

    def activate(self, entry):
        if entry is None:
            self.reset()
        else:
            self.state, self.history, self.prefill = entry.payload, entry.ids, entry.prefill

    def expand(self, ids, images):
        if images:
            raise ValueError("Text model does not accept images")
        return ids, []

    def generate(self, ids, anchors, turn, policy, stats, update):
        import mlx.core as mx
        from mlx_lm import stream_generate
        from mlx_lm.models.cache import make_prompt_cache
        from mlx_lm.sample_utils import make_sampler

        def create():
            return attention_format(make_prompt_cache(self.model), policy.kv_bits, policy.kv_group)

        n = common(self.history, ids)
        matched = n
        chunk = policy.chunk(len(ids))
        scope = turn.scope
        boundary = (len(ids) - 1, chunk)
        if policy.aligned_prefill:
            n = aligned_boundary(n, self.prefill, boundary)
            scope = f"aligned/{chunk}/{scope}"
            stats["aligned_replay"] = min(matched, len(ids) - 1) - n
            self.prefill = boundary
        else:
            self.prefill = None
        if self.disk:
            live = min(n, len(ids) - 1) if self.state is not None else None
            recovered = self.disk.load(scope, ids, [], create, stats, resident=live, source=self.state)
            if recovered:
                n, self.state = recovered
                self.history = ids[:n]
                if policy.aligned_prefill:
                    if n % chunk:
                        raise ValueError("Misaligned disk cache")
                    stats["aligned_replay"] = max(0, min(matched, len(ids) - 1) - n)
        used = min(n, len(ids) - 1)
        if self.state is None or not used:
            reason = "cold" if not self.history else "no_match"
            if stats.get("aligned_replay"):
                reason = "aligned_restart"
            self.state = create()
            used = 0
        else:
            if state_position(self.state) != len(self.history):
                raise ValueError("Unexpected text cache offsets")
            reason = "append" if used == len(self.history) else "rewind"
            for layer in self.state:
                if not layer.is_trimmable():
                    raise ValueError("Only exact full-attention caches are supported")
                layer.trim(len(self.history) - used)
            freed = shrink(self.state, len(ids) + min(256, turn.cap))
            if freed:
                stats["reclaimed_mib"] = round(freed / MIB, 2)
        if self.disk:
            self.disk.rewind(self.state, used)
        stats.update(
            input=len(ids),
            reused=used,
            common=max(matched, n) if policy.aligned_prefill else n,
            cache="restore" if stats.get("disk_hits") else reason,
            step=chunk,
            block=1,
        )
        update(**stats)
        mx.random.seed(turn.seed)
        generated = []
        max_positions = len(ids) + turn.cap
        reserved = 0

        def progress(done, total):
            nonlocal reserved
            update(phase="prefill", prefill_done=done)
            # Native append normally grows every 256 positions, and every
            # layer can hold the old and new rows at once. Reserve a known
            # long input once we know the actual KV geometry and dtype.
            if not reserved and (used or done) and len(ids) >= 2048:
                reserved = grow_text(self.state, min(max_positions, len(ids) + 256))
            if self.disk and (not used or self.disk.interval) and done == total - 1:
                # A changed message often replaces the template's trailing
                # assistant opener. Keep that tail out of a durable parent.
                alignment = chunk if policy.aligned_prefill else None
                end = parent_end(len(ids), used + done, self.disk.interval, alignment)
                # The next excerpt changes the beginning of the last tool
                # result, often thousands of rows before the volatile tail.
                # All layers here support taking a prefix of a later cache.
                tool = stats.get("tool_anchor")
                if tool and self.disk.interval:
                    pos = parent_end(len(ids), tool, self.disk.interval, alignment)
                    older = parent_end(
                        len(ids), stats.get("trim_anchor", 0), self.disk.interval, alignment
                    )
                    if used < older < pos:
                        self.disk.write_root(scope, ids, older, end, self.state, stats, following=2)
                    if used < pos:
                        self.disk.write_root(scope, ids, pos, end, self.state, stats)
                self.disk.write(scope, ids, [], end, self.state, stats)

        sampler = make_sampler(temp=turn.temp, top_p=turn.top_p)
        use_lookup = enabled(turn, policy)
        if use_lookup:
            from .lookup_text import compatible, stream

            if not compatible(self.model):
                raise ValueError("Prompt lookup requires affine Qwen3 text weights")
            seq = stream(
                self.model,
                self.tok,
                ids,
                used,
                self.state,
                turn,
                chunk,
                progress,
                sampler,
                policy.lookup,
                stats,
            )
        else:
            seq = stream_generate(
                self.model,
                self.tok,
                ids[used:],
                prompt_cache=self.state,
                sampler=sampler,
                max_tokens=turn.cap,
                prefill_step_size=chunk,
                prompt_progress_callback=progress,
            )
        try:
            for step in seq:
                part = step if use_lookup else (int(step.token), step.text, step.finish_reason)
                generated.append(part[0])
                yield part
                # Leave room for pipelined lookahead and a verified copy.
                # Never reserve the entire advertised output up front.
                pos = len(ids) + len(generated)
                if (
                    not part[2]
                    and pos >= 2048
                    and reserved < max_positions
                    and pos + max(2, policy.lookup) >= reserved
                ):
                    reserved = grow_text(self.state, min(max_positions, pos + 1024))
        finally:
            seq.close()
        mx.synchronize()
        held = state_position(self.state)
        if not len(ids) <= held <= len(ids) + len(generated):
            raise ValueError("Unexpected prompt cursor")
        self.history = (ids + generated)[:held]
