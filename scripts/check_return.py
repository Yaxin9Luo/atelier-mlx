"""Offline A→B→A replay in one project. No weights, prompts or replies recorded.

Compare the same warm resident rollback with and without a deeper on-disk
checkpoint. All cache files live under a unique temporary directory.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import replace
from tempfile import TemporaryDirectory
from unittest.mock import patch

from atelier_mlx.config import Hardware, policy, pressure, require_runtime, resolve
from atelier_mlx.engine import Engine
from atelier_mlx.protocol import CHAT, parse
from atelier_mlx.snapshots import Snapshots
from atelier_mlx.startup import loaded_engine
from atelier_mlx.telemetry import device_lock, sample, sanitize, timing_window


def check(alias, bits=16):
    hardware = Hardware.detect()
    spec = resolve(alias)
    require_runtime(spec, hardware)
    plan = replace(policy(spec, hardware, 4096, 64), kv_bits=bits, hot_mib=0)
    prefix = "Read this build log and reply with OK only.\n" + "\n".join(
        f"package_{i} built" for i in range(45)
    )

    def task(count, scope="same", name="test"):
        msg = prefix + "\n" + "\n".join(f"{name} {i} succeeded" for i in range(count))
        return parse(
            CHAT,
            dict(messages=[dict(role="user", content=msg)], temperature=0, max_tokens=14),
            spec,
            plan,
            scope=scope,
        )

    with (
        device_lock(),
        TemporaryDirectory() as directory,
        patch.dict(os.environ, ATELIER_HOME=directory),
        loaded_engine(spec, plan, Engine) as engine,
        timing_window() as system,
    ):
        # One model, one format, one private directory for this invocation.
        disk = Snapshots("offline-fixture", 768, interval=512)
        start = sample()
        target, side = task(241), task(15, name="unrelated")

        def run(label, turn):
            if pressure() != 1 or sample().get("swap_mib", 0) - start.get("swap_mib", 0) > 128:
                raise RuntimeError("Insufficient headroom")
            result = engine.run(turn, keep_tokens=True)
            print(json.dumps(dict(case=label, **sanitize(result.stats))), flush=True)
            return result

        engine.backend.disk = disk
        run("parent", task(104))
        original = run("leaf", target)
        assert original.token_ids and original.stats["disk_base"] > 0
        engine.backend.disk = None
        run("side-control", side)
        baseline = run("ram-only", target)
        engine.backend.disk = disk
        run("side-return", side)
        recovered = run("ram-and-ssd", target)
        retry = run("warm-retry", target)
        other = run("other-scope", task(241, scope="other"))
        assert all(r.token_ids == original.token_ids for r in (baseline, recovered, retry, other)), (
            "Different output on replay"
        )
        assert baseline.stats["reused"] < recovered.stats["reused"]
        assert recovered.stats["disk_delta"] >= 512 and recovered.stats["disk_parts"] == 2
        assert retry.stats["reused"] == retry.stats["input"] - 1 and not retry.stats.get("disk_hits")
        assert other.stats["reused"] == 0 and not other.stats.get("disk_hits")
    print(json.dumps(dict(complete=True, same_ids=True, bits=bits, **system)), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("--kv-bits", type=int, choices=(4, 8, 16), default=16)
    args = p.parse_args()
    check(args.model, args.kv_bits)
