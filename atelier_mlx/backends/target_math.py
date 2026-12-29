"""Use the target's own GatedDeltaNet normalization when it verifies a draft.
Isolated MLX-VLM worker only. No change to the file tree of the library or checkpoint.
The stock verifier uses eps=1e-6 on the mean, the target uses that epsilon on the sum.
"""

from __future__ import annotations


def verifier(kind="qk"):
    from mlx_vlm.models.qwen3_5.speculative_verifier import Qwen3_5BatchInvariantForward

    if kind == "stock":
        return Qwen3_5BatchInvariantForward()
    if kind != "qk":
        raise ValueError(kind)

    class SameMath(Qwen3_5BatchInvariantForward):
        @staticmethod
        def _normalize_gated_delta_qk(layer, q, k):
            return layer._normalize_qk(q, k)

    return SameMath()


def enable(lm, kind):
    from mlx_vlm.models.qwen3_5 import language

    if type(lm) is not language.LanguageModel:
        raise TypeError("only the pinned dense decoder")
    if not all(hasattr(a.linear_attn, "_normalize_qk") for a in lm.layers if a.is_linear):
        raise ValueError("unsupported decoder")
    old = language._EXACT_SPECULATIVE_VERIFIER
    language._EXACT_SPECULATIVE_VERIFIER = verifier(kind)
    return lambda: setattr(language, "_EXACT_SPECULATIVE_VERIFIER", old)
