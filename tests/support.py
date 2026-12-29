"""Small fixtures. No MLX import, model weights, or downloads."""

import json
import os
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from atelier_mlx.config import GIB, Hardware, Model, Policy
from atelier_mlx.protocol import CHAT, parse

MAC = Hardware("Test Mac", 36 * GIB, True)
TEXT = Model("spec", Path("/unused"), None, "qwen3", 4, 2 * GIB, 131072, 147456, "test-4")
HYBRID = replace(
    TEXT,
    family="qwen3_5",
    draft=Path("/unused-draft"),
    size=16 * GIB,
    kv_bytes=65536,
    identity="test-27",
)
PLAN = Policy(2048, 128, 512, 1, 1)
BODY = {"messages": [{"role": "user", "content": "synthetic private prompt"}]}


def request(**kwargs):
    return parse(CHAT, dict(BODY, **kwargs), TEXT, PLAN)


class HomeTest(TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.folder = Path(self.temporary.name).resolve()
        env = patch.dict(os.environ, ATELIER_HOME=str(self.folder), HF_HUB_OFFLINE="1")
        env.start()
        self.addCleanup(env.stop)
        pressure = patch("atelier_mlx.telemetry.pressure", return_value=1)
        pressure.start()
        self.addCleanup(pressure.stop)

    def model(self, hybrid=False, draft=False):
        path = self.folder / ("draft" if draft else "vlm" if hybrid else "text")
        path.mkdir()
        cfg = dict(
            model_type="qwen3",
            hidden_size=128,
            num_hidden_layers=8,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=32,
            vocab_size=1000,
            max_position_embeddings=32768,
        )
        if draft:
            cfg = dict(model_type="qwen3_5_mtp", text_config=cfg)
        elif hybrid:
            cfg.update(full_attention_interval=4)
            cfg = dict(model_type="qwen3_5", text_config=cfg, vision_config=dict(image_size=16))
            (path / "preprocessor_config.json").write_text("{}")
        cfg["quantization"] = {"bits": 4}
        (path / "config.json").write_text(json.dumps(cfg))
        (path / "model.safetensors").write_bytes(b"fixture")
        (path / "tokenizer.json").write_text("{}")
        return path
