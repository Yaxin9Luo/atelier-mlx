"""Pair exact inputs across single and double tool forks with one model load.

All logs are synthetic. Before each request discard the live KV, recurrent
marks, text index and in-memory cut history. Reopen a private disk directory.
The original split uses only the first candidate tool boundary. Both arms
plan the same optional excerpts and compare every input and output token.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from atelier_mlx.config import Hardware, policy, require_runtime, resolve
from atelier_mlx.engine import Engine
from atelier_mlx.memory import read_vm
from atelier_mlx.protocol import MESSAGE, parse
from atelier_mlx.snapshots import Snapshots, namespace
from atelier_mlx.startup import loaded_engine
from atelier_mlx.telemetry import device_lock, timing_window

if __package__:
    from .check_standby import log_request
    from .symbol_cases import SETTINGS
else:
    from check_standby import log_request
    from symbol_cases import SETTINGS


class Single(Snapshots):
    def write_root(self, scope, ids, n, end, state, stats, *, following=1):
        if not stats.get("reused") and following == 1:
            super().write_root(scope, ids, n, end, state, stats)


class Observed(Engine):
    def prepare(self, turn, count=False, **kwargs):
        prepared = super().prepare(turn, count, **kwargs)
        if not count:
            self.measured_ids = tuple(prepared[0])
        return prepared


def paired(alias):
    spec, hw = resolve(alias), Hardware.detect()
    require_runtime(spec, hw)
    plan = replace(
        policy(spec, hw, 4096, 512, block=1), compact_tools=True, keep_symbols=True, trim_excerpts=True
    )
    identity = namespace(spec, hw, plan)
    setting = SETTINGS[0]
    last = 16 if spec.vision else 19
    steps = (*range(14, last + 1), last)
    modes = {"single": Single, "two": Snapshots}
    baseline = read_vm()

    def guard(**_):
        state = read_vm()
        if (
            not baseline
            or not state
            or state.pressure != 1
            or state.swapped != baseline.swapped
            or state.reclaimable < 3072
        ):
            raise RuntimeError("Unstable memory during paired replay")

    guard()
    with device_lock(), loaded_engine(spec, plan, Observed) as engine, timing_window() as system:
        # Equalize first-use compilation without supplying any measured KV.
        start = parse(MESSAGE, log_request(alias, 1, setting), spec, plan, scope="warm")
        engine.run(start, update=guard)
        for lap in range(2):
            with TemporaryDirectory() as temp:
                for i, step in enumerate(steps):
                    reference = None
                    for order, mode in enumerate(reversed(modes) if (lap + i) % 2 else modes):
                        guard()
                        engine.reset()
                        sub = Path(temp) / mode
                        with patch.dict(os.environ, ATELIER_HOME=str(sub)):
                            disk = modes[mode](identity, 768, interval=512)
                            engine.backend.disk = disk
                            t = parse(
                                MESSAGE, log_request(alias, step, setting), spec, plan, scope="project"
                            )
                            reply = engine.run(t, update=guard, keep_tokens=True)
                            stats = reply.stats
                            assert not stats.get("disk_errors") and stats["reused"] == stats.get(
                                "disk_hits", 0
                            )
                            assert stats["excerpts"] == step - 1 and stats["symbol_lines"] == 1
                            exact = (
                                "".join(p.get("text", "") for p in reply.parts).strip() == setting.exact
                            )
                            assert len(engine.measured_ids) == stats["input"]
                            if reference is None:
                                reference = (engine.measured_ids, reply.token_ids)
                            same_input = engine.measured_ids == reference[0]
                            same_output = reply.token_ids == reference[1]
                            if not same_input:
                                raise RuntimeError("Pair received different input tokens")
                            row = dict(
                                lap=lap,
                                index=i,
                                order=order,
                                step=step,
                                policy=mode,
                                exact=exact,
                                same_input=same_input,
                                same_output=same_output,
                                **{
                                    k: stats.get(k, 0)
                                    for k in (
                                        "input",
                                        "output",
                                        "reused",
                                        "ttft_s",
                                        "seconds",
                                        "disk_s",
                                        "disk_mib",
                                        "disk_saved",
                                        "disk_parts",
                                        "disk_cut_restored",
                                        "disk_trim_saved",
                                        "trim_anchor",
                                        "trimmed_excerpts",
                                        "trim_saved",
                                    )
                                },
                            )
                            print(json.dumps(row), flush=True)
                            engine.backend.disk = None
                guard()
    print(json.dumps(dict(system=system)), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", nargs="?", default="qwen4")
    paired(p.parse_args().model)
