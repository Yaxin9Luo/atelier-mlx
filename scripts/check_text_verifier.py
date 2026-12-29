"""Verify full logits, KV contents and trimming against serial MLX-LM.

Without a model name this uses small, deterministic random Qwen3 weights.
Pass an existing local text model alias to check the actual target.
"""

from __future__ import annotations

import argparse
from types import SimpleNamespace
from unittest.mock import patch

from atelier_mlx.backends.lookup_text import _trim, compatible, verify
from atelier_mlx.cache import attention_format, capacity
from atelier_mlx.config import Hardware, pressure, require_runtime, resolve
from atelier_mlx.memory import WorkerGuard
from atelier_mlx.resident import grow_text, shrink
from atelier_mlx.telemetry import device_lock


def tiny(tied):
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_lm.models.qwen3 import Model, ModelArgs

    args = ModelArgs(
        model_type="qwen3",
        hidden_size=256,
        num_hidden_layers=3,
        intermediate_size=512,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        vocab_size=1024,
        max_position_embeddings=4096,
        rms_norm_eps=1e-6,
        tie_word_embeddings=tied,
        rope_theta=1000000,
    )
    model = Model(args)
    model.set_dtype(mx.bfloat16)
    nn.quantize(model, group_size=64, bits=4)
    model.eval()
    mx.eval(model.parameters())
    return model


def compare(model, guard=lambda: None):
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache

    if not compatible(model):
        raise ValueError("Expected a supported text model")
    for prefix, length in [(7, 5), (247, 8), (566, 16), (1019, 8), (1024, 16)]:
        guard()
        tokens = mx.random.randint(1, model.args.vocab_size, (1, prefix + length))
        reference = make_prompt_cache(model)
        trial = make_prompt_cache(model)
        for state in (reference, trial):
            model(tokens[:, :prefix], cache=state)
            mx.eval([layer.state for layer in state])
        outputs = []
        for j in range(length):
            guard()
            outputs.append(model(tokens[:, prefix + j : prefix + j + 1], cache=reference))
        expected = mx.concatenate(outputs, axis=1)
        mx.eval(expected)
        actual = verify(model, tokens[:, prefix:], trial)
        mx.eval(actual)
        if not mx.array_equal(actual, expected).item():
            raise RuntimeError(f"Verification logits differ at length {prefix}, width {length}")
        for a, b in zip(reference, trial, strict=True):
            # At a page boundary the block allocator and serial allocator
            # reserve different physical slack. Only rows before the cursor
            # are committed. Validate both cursors and *all* accessible bytes.
            if (
                a.offset != prefix + length
                or b.offset != a.offset
                or not all(
                    mx.array_equal(x.view(mx.uint8), y.view(mx.uint8)).item()
                    for x, y in zip(a.keys_and_values(), b.keys_and_values(), strict=True)
                )
            ):
                raise RuntimeError("Verification changed the committed attention state")
        _trim(trial, prefix + length - 2, 2)
        restored = model(tokens[:, -2:-1], cache=trial)
        if not mx.array_equal(restored, expected[:, -2:-1]).item():
            raise RuntimeError("Rejected rows remained visible")
        print(
            f"prefix {prefix}, width {length}, layers {len(trial)}: logits, KV and retry matched",
            flush=True,
        )
        del reference, trial, actual, expected, restored, outputs
        mx.clear_cache()


def sampled(model):
    """Reject parts of a deliberately noisy fixture, checking the RNG cursor."""
    import mlx.core as mx
    from mlx_lm.generate import generate_step
    from mlx_lm.models.cache import make_prompt_cache
    from mlx_lm.sample_utils import make_sampler

    from atelier_mlx.backends.lookup import Lookup
    from atelier_mlx.backends.lookup_text import _tokens

    ids = list(range(91))
    cap = 53
    for temp, top_p in ((0, 1.0), (0.65, 1.0), (0.9, 0.87)):
        sampler = make_sampler(temp=temp, top_p=top_p)
        mx.random.seed(23456)
        baseline = [v for v, _ in generate_step(mx.array(ids), model, max_tokens=cap, sampler=sampler)]
        for width in (8, 16):

            def propose(self, remaining, ref=baseline):
                n = len(self.output)
                if n < 8 or n % 4 == 0 or remaining < 5:
                    return []
                tokens = ref[n : n + min(self.width, remaining) - 1]
                m = n % 7
                return [v if j < m else (v + 17) % 512 for j, v in enumerate(tokens)]

            mx.random.seed(23456)
            lookup = Lookup(ids, SimpleNamespace(temp=temp), None, width, {})
            with patch.object(Lookup, "propose", propose):
                values = list(
                    _tokens(
                        model,
                        mx.array(ids),
                        make_prompt_cache(model),
                        lookup,
                        cap,
                        set(),
                        256,
                        None,
                        sampler,
                    )
                )
            if values != baseline or not lookup.stats.get("lookup_accepted", 0):
                raise RuntimeError(f"Sampling drift at T={temp}, p={top_p}, width {width}")
        print(
            f"target token replay with alternating rejection at T={temp}, p={top_p} passed", flush=True
        )


def growth():
    """Check live rows, including affine scales and biases, over a fork."""
    import mlx.core as mx
    from mlx_lm.models.cache import KVCache

    def rows(layer):
        for tree in (layer.keys, layer.values):
            for a in tree if isinstance(tree, (list, tuple)) else (tree,):
                yield a[..., : layer.offset, :]

    for bits in (16, 8, 4):
        reference, reserved = attention_format([KVCache(), KVCache()], bits)
        if grow_text([reserved], 1024) != 0:
            raise RuntimeError("Cannot guess the geometry of an empty cache")
        for i, length in enumerate((251, 257, 1925, 42, 1025)):
            if i == 3:
                for layer in (reference, reserved):
                    layer.trim(layer.offset - 195)
                if not shrink([reserved], 300):
                    raise RuntimeError("Expected a physical rewind")
            data = [mx.random.normal((1, 2, length, 128), dtype=mx.bfloat16) for _ in range(2)]
            for layer in (reference, reserved):
                layer.update_and_fetch(*data)
            if i in (0, 3):
                limit = 3031 if not i else 2200
                amount = grow_text([reserved], limit)
                if not limit <= amount < limit + 256 or capacity(reserved) != amount:
                    raise RuntimeError("Bad text reservation")
                identity = reserved.keys
                if grow_text([reserved], 8) != amount or reserved.keys is not identity:
                    raise RuntimeError("Unexpected copy")
            if reference.offset != reserved.offset or not all(
                mx.array_equal(a, b).item() for a, b in zip(rows(reference), rows(reserved), strict=True)
            ):
                raise RuntimeError("Text KV storage changed after reserve, trim or append")
        print(f"reserve, append, rewind and branch matched at {bits} bits")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", nargs="?")
    args = p.parse_args()
    if pressure() != 1:
        raise RuntimeError("Requires normal memory pressure on Apple Silicon")
    with device_lock():
        import mlx.core as mx

        mx.random.seed(4432)
        growth()
        if args.model:
            from mlx_lm import load

            spec = resolve(args.model)
            require_runtime(spec, Hardware.detect())
            if spec.vision or spec.bits != 4:
                raise ValueError("Use an affine 4-bit Qwen3 text alias")
            guard = WorkerGuard(spec)
            model, _ = load(str(spec.path))
            compare(model, guard.check)
        else:
            for tied in (False, True):
                model = tiny(tied)
                compare(model)
                sampled(model)


if __name__ == "__main__":
    main()
