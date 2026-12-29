"""One worker owns one model and one session-scoped prompt state."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass

from .config import MIB
from .protocol import Invalid, Visible, qwen_tokens


@dataclass
class Completion:
    parts: list
    stats: dict
    finish: str
    token_ids: tuple = ()


def noop(*args, **kwargs):
    pass


class Engine:
    def __init__(self, spec, policy):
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

    def reset(self):
        self.backend.reset()
        self.scope = None

    def close(self):
        self.backend.close()
        self.scope = None

    def prepare(self, turn, count=False):
        try:
            ids = qwen_tokens(self.backend.tok, turn.messages, turn.tools, turn.mode)
            if len(ids) > self.policy.context:
                raise Invalid("Prompt exceeds the local context")
            # Counting must not evict a warm session or invoke the vision tower.
            n = self.backend.estimate(ids, turn.images) if self.spec.vision else len(ids)
            if n > self.policy.context:
                raise Invalid("Expanded input exceeds the local context")
            if count:
                return n
            self.policy.check(n, turn.cap)
            if self.scope != turn.scope:
                self.reset()
                self.scope = turn.scope
            ids, anchors = self.backend.expand(ids, turn.images)
            if len(ids) != n:
                raise Invalid("Image token count changed during encoding")
        except MemoryError:
            raise
        except Exception as e:
            if not count:
                self.reset()
            raise Invalid("Invalid template, media or input + output context budget") from e
        return ids, anchors

    def run(self, turn, update=noop, emit=noop, *, keep_tokens=False):
        import mlx.core as mx

        mx.synchronize()
        mx.clear_cache()
        mx.reset_peak_memory()
        start = time.monotonic()
        update(phase="prepare")
        ids, anchors = self.prepare(turn)
        prepared = time.monotonic()
        stats = dict(phase="prefill", images=len(turn.images), prepare_s=round(prepared - start, 5))

        def on_answer(segment):
            if "visible_s" not in stats:
                stats["visible_s"] = round(time.monotonic() - start, 5)
                update(visible_s=stats["visible_s"])
            emit(segment)

        visible = Visible(turn.mode, turn.tools, on_answer)
        tokens = []
        first = None
        finish = None
        try:
            for token, part, reason in self.backend.generate(
                ids, anchors, turn, self.policy, stats, update
            ):
                finish = reason
                now = time.monotonic()
                tokens.append(token)
                if first is None:
                    first = now
                    stats.update(ttft_s=round(first - start, 5))
                visible.add(part)
                update(
                    phase="decode",
                    output=len(tokens),
                    ttft_s=stats["ttft_s"],
                    decode_tps=round((len(tokens) - 1) / max(now - first, 0.00001), 2),
                )
            if first is None or not finish:
                raise RuntimeError("No completion")
            parts = visible.finish()
            end = time.monotonic()
            stats.update(
                phase="done",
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
        except BaseException:
            self.reset()
            raise
