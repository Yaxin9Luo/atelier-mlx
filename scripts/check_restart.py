"""Opt-in live test with synthetic text in three fresh subprocesses.

Keeps temporary KV out of the project tree and removes it after the test.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from atelier_mlx.config import Hardware, Model, policy, require_runtime, resolve
from atelier_mlx.telemetry import device_lock, timing_window


def check(model, scope, bits):
    from atelier_mlx.engine import Engine
    from atelier_mlx.protocol import CHAT, parse
    from atelier_mlx.snapshots import Snapshots, namespace

    h = Hardware.detect()
    require_runtime(model, h)
    plan = replace(policy(model, h, 4096, 64), kv_bits=bits)
    disk = Snapshots(namespace(model, h, plan), 512)
    prompt = "Read this list, then answer only OK.\n" + "\n".join(
        f"sample {i}: grid red" for i in range(100)
    )
    turn = parse(
        CHAT,
        dict(messages=[dict(role="user", content=prompt)], temperature=0, max_tokens=14),
        model,
        plan,
        scope=scope,
    )
    from atelier_mlx.startup import loaded_engine

    with loaded_engine(model, plan, Engine) as e:
        e.backend.disk = disk
        res = e.run(turn, keep_tokens=True)
    print(json.dumps({"tokens": res.token_ids, "stats": res.stats}))


def test(alias, bits=16):
    spec = resolve(alias)
    with device_lock(), TemporaryDirectory() as folder, timing_window() as system:
        data = []
        for scope in ("first", "first", "separate"):
            raw = subprocess.check_output(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    str(spec.path),
                    "--scope",
                    scope,
                    "--kv-bits",
                    str(bits),
                    *(["--draft", str(spec.draft)] if spec.draft else []),
                ],
                env={**os.environ, "ATELIER_HOME": folder},
                text=True,
                timeout=180,
            )
            current = json.loads(raw.strip().splitlines()[-1])
            data.append(current)
            row = current["stats"]
            print(
                scope,
                row["cache"],
                "input",
                row["input"],
                "SSD positions",
                row.get("disk_hits", 0),
                "MiB written",
                row.get("disk_saved", 0),
                "errors",
                row.get("disk_errors", 0),
                "TTFT",
                row["ttft_s"],
                "disk seconds",
                row.get("disk_s", 0),
                flush=True,
            )
        before, after, other = data
        assert before["tokens"] and before["tokens"] == after["tokens"] == other["tokens"]
        assert before["stats"]["disk_saved"] > 0
        assert after["stats"]["disk_hits"] == before["stats"]["input"] - (128 if spec.vision else 1)
        assert other["stats"]["reused"] == 0
        assert not any(v["stats"].get("disk_errors") for v in data)
        print("Identical output IDs after restart and scope change.")
    print("System timing window", system)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--scope")
    p.add_argument("--draft")
    p.add_argument("--kv-bits", type=int, choices=(4, 8, 16), default=16)
    a = p.parse_args()
    if a.scope:
        check(Model.inspect("test", a.model, a.draft), a.scope, a.kv_bits)
    else:
        test(a.model, a.kv_bits)
