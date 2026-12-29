"""Explicit public downloads only. No sign-in, credential, or model fetch in serve."""

import os
from pathlib import Path

from .config import Model, link, registry
from .snapshots import checksum

PRESETS = {
    "qwen4": (
        "mlx-community/Qwen3-4B-Instruct-2507-4bit",
        "50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b",
        {"model.safetensors": "2a73c6c248601ab904e035548abd8e6abb65ea27dcb5f342fb0a8910eb44173f"},
    ),
    "qwen27": (
        "mlx-community/Qwen3.8-27B-4bit",
        "b935172e4bb5dcd0543774a34748fb92422e3027",
        {
            "model-00001-of-00003.safetensors": "6cc1508e96fb5d0865dfd5753a79f4ec60651bf3e2a82844a7e8ae9c60528c0d",
            "model-00002-of-00003.safetensors": "83f2a20ca8058f486a3634a27faf99587f4cd3c156a83dee34fb99e6ac178670",
            "model-00003-of-00003.safetensors": "31b8c91ef899f79efaaa69e3d2c096f6e2ebeb2ff20e29222abbd9ebc79e560a",
        },
    ),
    "mtp": (
        "mlx-community/Qwen3.8-27B-MTP-4bit",
        "745ac04da2f19acd24e1f23b88385e3aade93129",
        {"model.safetensors": "76663c101e7e8ea9c0ae17bcb95183cd7f733ce424c912b8b264a7b1c48e4cc6"},
    ),
}


def verify_preset(name, path):
    expected = PRESETS[name][2]
    if {p.name for p in path.glob("*.safetensors")} != set(expected):
        raise ValueError("Unexpected set of weight files")
    for file, sha in expected.items():
        if checksum(path / file) != sha:
            raise ValueError("Weight file does not match the pinned revision")


def download(name):
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    from huggingface_hub import snapshot_download

    repo, rev, _ = PRESETS[name]
    try:
        path = Path(
            snapshot_download(
                repo_id=repo,
                revision=rev,
                token=False,
                max_workers=2,
                allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja", "LICENSE*", "README.md"],
            )
        )
    except Exception as exc:
        raise ValueError(
            f"Public model download failed ({type(exc).__name__}); try link with a local directory"
        ) from None
    verify_preset(name, path)
    return path


def fetch(name):
    if name in registry():
        raise ValueError("Alias already linked; no files downloaded")
    path = download(name)
    draft = download("mtp") if name == "qwen27" else None
    link(Model.inspect(name, path, draft))
