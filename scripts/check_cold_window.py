"""Test a real process restart in the middle of a compacted tool history.

All prompts, activations and excerpt metadata use synthetic data under a
temporary home. The two restarted arms read the exact same checkpoint. Only
the treatment can recover the previous tool-window decision. Model startup
and weight hashing are outside the request timer.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from atelier_mlx.config import Hardware, Model, policy, require_runtime, resolve
from atelier_mlx.engine import Engine
from atelier_mlx.protocol import MESSAGE, parse, qwen_tokens
from atelier_mlx.snapshots import Snapshots, namespace
from atelier_mlx.startup import loaded_engine
from atelier_mlx.telemetry import device_lock, sample, timing_window

if __package__:
    from .check_context import EXPECTED, INSPECT, trace
else:
    from check_context import EXPECTED, INSPECT, trace


def fixture(spec, plan, step, scope="retention"):
    return parse(
        MESSAGE,
        dict(
            model=spec.alias,
            system="Answer user questions based on the recorded build results.",
            tools=[INSPECT],
            messages=trace(step),
            max_tokens=32,
            temperature=0,
            top_p=1,
            seed=919,
        ),
        spec,
        plan,
        scope=scope,
    )


def fingerprint(items):
    return hashlib.sha256(json.dumps(items, separators=(",", ":")).encode()).hexdigest()


def measure(model, mode, bits, step, aligned, group):
    hw = Hardware.detect()
    require_runtime(model, hw)
    plan = replace(
        policy(model, hw, 4096, 512, kv_bits=bits, kv_group=group),
        compact_tools=True,
        aligned_prefill=aligned,
    )
    disk = Snapshots(namespace(model, hw, plan), 768, interval=512)
    target = fixture(model, plan, step, "isolated" if mode == "other" else "retention")
    start = sample()

    def guard(**_):
        now = sample()
        if now["pressure"] != 1 or now.get("swap_mib") != start.get("swap_mib"):
            raise RuntimeError("Memory changed during replay")

    class Capture(Engine):
        def prepare(self, turn, count=False, **kwargs):
            payload = super().prepare(turn, count, **kwargs)
            if not count:
                self.signature = fingerprint(payload[0])
            return payload

    with loaded_engine(model, plan, Capture) as engine:
        engine.backend.disk = disk
        if mode == "uninterrupted":
            # Save the first request that needs a cut. The next step is
            # eligible to reuse it but would cut a different set if cold.
            parent = engine.run(fixture(model, plan, step - 1))
            assert parent.stats.get("disk_cut_saved") and parent.stats["compacted"]
        if mode == "control":
            disk.resume_cut = lambda *_: None
        info = {}
        count = engine.prepare(target, count=True, stats=info)
        # Compute a reference fingerprint with full retokenization. This
        # planning call never commits a new cut or prepares the model state.
        ids, _, _ = engine.windows.plan(
            target,
            plan,
            lambda msgs: qwen_tokens(engine.backend.tok, msgs, target.tools, target.mode),
            resume=disk.resume_cut,
        )
        assert count == len(ids)
        guard()
        with patch.object(disk, "write", return_value=None):
            reply = engine.run(target, keep_tokens=True)
        guard()
        stats = reply.stats
        assert stats["input"] == count and not stats.get("disk_errors")
        assert info.get("disk_cut_restored") == stats.get("disk_cut_restored")
        assert engine.signature == fingerprint(ids)
        answer = "".join(p.get("text", "") for p in reply.parts).strip()
        return dict(
            prompt_hash=engine.signature,
            output_hash=fingerprint(reply.token_ids),
            aligned=aligned,
            mode=mode,
            bits=bits,
            group=group,
            step=step,
            input=count,
            excerpts=stats["excerpts"],
            output=stats["output"],
            restored=stats.get("disk_cut_restored", 0),
            reused=stats["reused"],
            disk=stats.get("disk_hits", 0),
            ttft_s=stats["ttft_s"],
            disk_s=stats.get("disk_s", 0),
            exact=answer == EXPECTED,
        )


def test(alias, bits, step, aligned, observe, group=64):
    model = resolve(alias)
    with device_lock(), TemporaryDirectory() as folder, timing_window() as system:
        seed = sample()
        rows = {}
        for mode in ("uninterrupted", "control", "restored", "other"):
            if sample().get("swap_mib") != seed.get("swap_mib"):
                raise RuntimeError("Swap increased")
            raw = subprocess.check_output(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    str(model.path),
                    "--arm",
                    mode,
                    "--kv-bits",
                    str(bits),
                    "--kv-group",
                    str(group),
                    "--step",
                    str(step),
                    *(["--aligned"] if aligned else []),
                    *(["--draft", str(model.draft)] if model.draft else []),
                ],
                env={**os.environ, "ATELIER_HOME": folder},
                text=True,
                timeout=300,
            )
            result = json.loads(raw.strip().splitlines()[-1])
            if not rows:
                first = result["prompt_hash"], result["output_hash"]
            result["same_input"] = result.pop("prompt_hash") == first[0]
            result["same_output"] = result.pop("output_hash") == first[1]
            rows[mode] = result
            print(json.dumps(result), flush=True)
        cold, after, other = (rows[k] for k in ("control", "restored", "other"))
        assert not cold["same_input"] and cold["restored"] == 0
        assert after["same_input"] and after["restored"] == 1
        assert after["disk"] == after["reused"] > cold["reused"]
        assert other["reused"] == other["restored"] == 0 and not other["same_input"]
    print(json.dumps(system))
    if not observe:
        assert after["same_output"] and after["exact"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--step", type=int, choices=(4, 6), default=4)
    parser.add_argument("--kv-bits", type=int, choices=(16, 8, 4), default=16)
    parser.add_argument("--kv-group", type=int, choices=(32, 64), default=64)
    parser.add_argument("--aligned", action="store_true", help="Use aligned text prefill")
    parser.add_argument(
        "--observe",
        action="store_true",
        help="Report rather than assert identical output IDs and a correct answer. All input and isolation checks still apply.",
    )
    parser.add_argument(
        "--arm", choices=("uninterrupted", "control", "restored", "other"), help=argparse.SUPPRESS
    )
    parser.add_argument("--draft", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.arm:
        result = measure(
            Model.inspect("fixture", args.model, args.draft),
            args.arm,
            args.kv_bits,
            args.step,
            args.aligned,
            args.kv_group,
        )
        print(json.dumps(result))
    else:
        test(args.model, args.kv_bits, args.step, args.aligned, args.observe, args.kv_group)
