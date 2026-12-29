"""Smoke real MLX kernels on a tiny, randomly initialized hybrid model.

No user weights, network, training or tokenizer download. The token stream
is synthetic. This is an implementation check, not a 27B measurement.
"""

from __future__ import annotations

import base64
import io
import json
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from atelier_mlx.backends.vision import Vision
from atelier_mlx.config import Policy, pressure
from atelier_mlx.snapshots import Snapshots, pack
from atelier_mlx.telemetry import device_lock


def pixel(color):
    from PIL import Image

    b = io.BytesIO()
    Image.new("RGB", (64, 64), color).save(b, "PNG")
    return dict(
        type="base64", media_type="image/png", data=base64.b64encode(b.getvalue()).decode("ascii")
    )


def construct(path):
    import mlx.core as mx
    from mlx_vlm.models.qwen3_5 import Model, ModelConfig
    from mlx_vlm.speculative.drafters.qwen3_5_mtp.config import Qwen3_5MTPConfig
    from mlx_vlm.speculative.drafters.qwen3_5_mtp.qwen3_5_mtp import Qwen3_5MTPDraftModel

    mx.random.seed(1729)
    text = dict(
        model_type="qwen3_5_text",
        hidden_size=128,
        num_hidden_layers=4,
        intermediate_size=256,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=64,
        full_attention_interval=4,
        linear_num_value_heads=2,
        linear_num_key_heads=1,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        vocab_size=1024,
        rms_norm_eps=1e-6,
        max_position_embeddings=4096,
        rope_parameters=dict(
            type="default", mrope_section=[3, 3, 2], rope_theta=100000, partial_rotary_factor=0.25
        ),
    )
    vision = dict(
        model_type="qwen3_5",
        depth=1,
        hidden_size=64,
        out_hidden_size=128,
        intermediate_size=128,
        num_heads=2,
        image_size=64,
        patch_size=16,
        spatial_patch_size=16,
        temporal_patch_size=2,
        spatial_merge_size=2,
        num_position_embeddings=16,
        fullatt_block_indexes=[0],
        deepstack_visual_indexes=[],
    )
    conf = dict(
        model_type="qwen3_5",
        text_config=text,
        vision_config=vision,
        vocab_size=1024,
        image_token_id=1000,
        vision_start_token_id=1001,
        vision_end_token_id=1002,
        video_token_id=1003,
        eos_token_id=[1023],
    )
    pre = dict(
        size=dict(shortest_edge=4096, longest_edge=16384),
        patch_size=16,
        temporal_patch_size=2,
        merge_size=2,
        image_mean=[0.5] * 3,
        image_std=[0.5] * 3,
    )
    (path / "preprocessor_config.json").write_text(json.dumps(pre))
    (path / "config.json").write_text(json.dumps(conf))
    model = Model(ModelConfig.from_dict(conf))
    draft = Qwen3_5MTPDraftModel(
        Qwen3_5MTPConfig.from_dict(dict(text_config=text, model_type="qwen3_5_mtp", block_size=3))
    )
    # Exercise the real loader on local random tensors. The only stub is detokenization.
    dummy = SimpleNamespace(
        detokenizer=SimpleNamespace(add_token=lambda *_: None, finalize=lambda: None, last_segment=""),
        eos_token_ids=set(),
    )
    spec = SimpleNamespace(path=path, draft=path / "draft")
    spec.draft.mkdir()
    (spec.draft / "config.json").write_text(
        json.dumps(dict(text_config=text, model_type="qwen3_5_mtp", block_size=3))
    )
    model.save_weights(str(path / "model.safetensors"))
    draft.save_weights(str(spec.draft / "model.safetensors"))
    with patch("mlx_lm.utils.load_tokenizer", return_value=dummy):
        return Vision(spec)


def exercise(path):
    import mlx.core as mx

    backend = construct(path)

    def window(ids, width, images=()):
        turn = SimpleNamespace(images=list(images), temp=0, seed=77, top_p=1.0, cap=8, scope="fixture")
        policy = Policy(2048, 32, 128, width, width)
        estimated = backend.estimate(ids, turn.images)
        full, anchors = backend.expand(ids, turn.images)
        assert estimated == len(full)
        row = {}
        tokens = [v[0] for v in backend.generate(full, anchors, turn, policy, row, lambda **k: None)]
        assert len(tokens) == turn.cap
        return tokens, row

    seq = [(i % 127) + 10 for i in range(720)]
    first, _ = window(seq, 1)
    for width in (2, 3):
        backend.reset()
        agree, stats = window(seq, width)
        assert agree == first and stats["block"] == width
    print("single, MTP 2, MTP 3: identical greedy tokens")
    green, blue = pixel((10, 130, 50)), pixel((20, 100, 250))
    picture = seq + [1001, 1000, 1002, 33, 55]
    _, r = window(picture, 3, [green])
    assert r["reused"] > 0 and r["image_runs"] == 1
    pair = picture + [1001, 1000, 1002, 45, 67]
    _, r = window(pair, 3, [green, blue])
    assert r["image_hits"] == 1 and r["image_runs"] == 1
    changed, r = window(pair, 3, [blue, green])
    assert r["image_hits"] == 2 and r["image_runs"] == 0 and 0 < r["reused"] <= len(seq) + 1
    backend.reset()
    cold, _ = window(pair, 3, [blue, green])
    assert cold == changed
    print("image append/reorder: exact greedy answer after a hybrid rewind")
    backend.reset()
    backend.disk = Snapshots("fixture", 32)
    one, s = window(seq, 2)
    assert s.get("disk_saved", 0) > 0
    n = len(seq) - 128
    # MLX keeps the newest KV allocation, while recurrence needs a saved state.
    state = backend.model.language_model.make_cache()
    j = iter(backend.bank.marks[n])
    for c, previous in zip(state, backend.bank.state, strict=True):
        if hasattr(c, "offset"):
            c.keys, c.values, c.offset = previous.keys, previous.values, n
        else:
            c.cache = list(next(j)[1])
    original = pack(state, n)
    backend.reset()
    length, readback = backend.disk.load("fixture", seq, [], backend.model.language_model.make_cache, {})
    assert n == length
    restored = pack(readback, n)
    assert set(original) == set(restored) and all(
        mx.array_equal(original[k].view(mx.uint8), restored[k].view(mx.uint8)).item() for k in original
    )
    two, r = window(seq, 2)
    assert one == two and r["disk_hits"] == n and r["reused"] == n
    print("verified", len(original), "KV and GDN tensors byte-for-byte, restored output identical")
    backend.close()


if __name__ == "__main__":
    if pressure() != 1:
        raise SystemExit("requires normal memory pressure on Apple Silicon")
    with (
        device_lock(),
        tempfile.TemporaryDirectory() as t,
        patch.dict(os.environ, ATELIER_HOME=t, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1"),
    ):
        exercise(Path(t))
