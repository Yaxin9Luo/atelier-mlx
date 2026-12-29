"""Full attention can resume at any shared token boundary."""

from __future__ import annotations

from ..cache import attention_format, common, state_position
from ..config import MIB
from ..resident import Prompt, shrink
from .lookup import enabled


class Text:
    disk = None

    def __init__(self, spec):
        from mlx_lm import load

        self.model, self.tok = load(str(spec.path))
        self.model.eval()
        self.reset()

    def reset(self):
        self.state = None
        self.history = []

    close = reset

    def prompt(self):
        if not self.state or not self.history:
            return None
        return Prompt(self.history, self.state, sum(c.nbytes for c in self.state))

    def activate(self, entry):
        if entry is None:
            self.reset()
        else:
            self.state, self.history = entry.payload, entry.ids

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
            return attention_format(make_prompt_cache(self.model), policy.kv_bits)

        if self.disk and self.state is None:
            recovered = self.disk.load(turn.scope, ids, [], create, stats)
            if recovered:
                n, self.state = recovered
                self.history = ids[:n]
        n = common(self.history, ids)
        used = min(n, len(ids) - 1)
        if self.state is None or not used:
            reason = "cold" if not self.history else "no_match"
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
        chunk = policy.chunk(len(ids))
        stats.update(
            input=len(ids),
            reused=used,
            common=n,
            cache="restore" if stats.get("disk_hits") else reason,
            step=chunk,
            block=1,
        )
        update(**stats)
        mx.random.seed(turn.seed)
        generated = []

        def progress(done, total):
            update(phase="prefill", prefill_done=done)
            if self.disk and (not used or self.disk.interval) and done == total - 1:
                # A changed message often replaces the template's trailing
                # assistant opener. Keep that tail out of a durable parent.
                end = len(ids) - 128 if self.disk.interval else used + done
                self.disk.write(turn.scope, ids, [], end, self.state, stats)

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
        finally:
            seq.close()
        mx.synchronize()
        held = state_position(self.state)
        if not len(ids) <= held <= len(ids) + len(generated):
            raise ValueError("Unexpected prompt cursor")
        self.history = (ids + generated)[:held]
