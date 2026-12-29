"""Use the target's own GatedDeltaNet normalization when it verifies a draft.
Isolated MLX-VLM worker only. No change to the file tree of the library or checkpoint.
The stock verifier uses eps=1e-6 on the mean, the target uses that epsilon on the sum.
"""

from __future__ import annotations

from contextvars import ContextVar

_active = ContextVar("atelier_target_verifier", default=None)


def stream(source, stats):
    """Select the optional verifier only while advancing this one generator."""
    selected = verifier("tiled", stats=stats)
    try:
        while True:
            token = _active.set(selected)
            try:
                item = next(source)
            except StopIteration:
                return
            finally:
                _active.reset(token)
            yield item
    finally:
        source.close()


def verifier(kind="qk", *, stats=None):
    from mlx_vlm.models.qwen3_5.speculative_verifier import Qwen3_5BatchInvariantForward

    if kind == "stock":
        return Qwen3_5BatchInvariantForward()
    if kind not in ("qk", "tiled"):
        raise ValueError(kind)

    class SameMath(Qwen3_5BatchInvariantForward):
        @staticmethod
        def _normalize_gated_delta_qk(layer, q, k):
            return layer._normalize_qk(q, k)

    if kind == "qk":

        class Dispatch(SameMath):
            def verify(self, language_model, inputs, *, cache=None, **kwargs):
                selected = _active.get()
                if (
                    selected is not None
                    and inputs.ndim == 2
                    and inputs.shape[0] == 1
                    and 3 <= inputs.shape[1] <= 16
                ):
                    return selected.verify(language_model, inputs, cache=cache, **kwargs)
                return super().verify(language_model, inputs, cache=cache, **kwargs)

        return Dispatch()

    from . import recurrent, tiles

    class Tiled(SameMath):
        def _project(self, linears, x):
            out = tiles.project(linears, x)
            if out is not None:
                self.stats["tiled_calls"] = self.stats.get("tiled_calls", 0) + 1
            return out

        def _linear(self, linear, x):
            out = self._project((linear,), x)
            return super()._linear(linear, x) if out is None else out[0]

        def _linears(self, linears, x):
            out = self._project(linears, x)
            return super()._linears(linears, x) if out is None else out

        def _gated_delta(self, layer, inputs, mask, cache):
            if not recurrent.available(layer, inputs, mask, cache):
                return super()._gated_delta(layer, inputs, mask, cache)
            return recurrent.apply(self, layer, inputs, cache)

    instance = Tiled()
    instance.stats = stats if stats is not None else {}
    return instance


def enable(lm, kind):
    from mlx_vlm.models.qwen3_5 import language

    if type(lm) is not language.LanguageModel:
        raise TypeError("only the pinned dense decoder")
    if not all(hasattr(a.linear_attn, "_normalize_qk") for a in lm.layers if a.is_linear):
        raise ValueError("unsupported decoder")
    old = language._EXACT_SPECULATIVE_VERIFIER
    language._EXACT_SPECULATIVE_VERIFIER = verifier(kind)
    return lambda: setattr(language, "_EXACT_SPECULATIVE_VERIFIER", old)
