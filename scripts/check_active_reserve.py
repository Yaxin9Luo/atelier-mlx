"""Interrupt a live loopback prefill at a real progress callback.

The injected reading can only reduce the worker's estimate, after at least
one completed chunk or group. It allocates no artificial pressure. The VM,
startup, cancellation and swap watchdogs remain in force. The optional manual
retry is a separate HTTP request and may load the model a second time.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from unittest.mock import patch

from atelier_mlx.config import Hardware, policy, require_runtime, resolve
from atelier_mlx.memory import WorkerGuard, read_vm
from atelier_mlx.protocol import COUNT, MESSAGE
from atelier_mlx.server import Gateway, serve, session_path
from atelier_mlx.telemetry import device_lock, timing_window

if __package__:
    from .check_coding import Local
    from .check_context import EXPECTED, INSPECT, trace
else:
    from check_coding import Local
    from check_context import EXPECTED, INSPECT, trace


def observe(alias, reserve, retry):
    spec, hw = resolve(alias), Hardware.detect()
    require_runtime(spec, hw)
    if reserve <= 0:
        raise ValueError("A positive reserve is required")
    plan = replace(policy(spec, hw, 4096, 512), compact_tools=True, resume_input=True)
    body = dict(
        model=alias,
        system="Answer user questions based on the recorded build results.",
        tools=[INSPECT],
        messages=trace(3),
        max_tokens=32,
        temperature=0,
        top_p=1,
    )
    app = Gateway(spec, plan, hw, start_standby=True, reserve_mib=reserve, record=False, idle=150)
    guard = WorkerGuard.check
    loss = None

    def limited():
        vm = read_vm()
        if loss is not None and app.monitor.current is not None and app.monitor.total == 1 and vm:
            return vm._replace(reclaimable=min(vm.reclaimable, reserve - 1))
        return vm

    def during(self):
        nonlocal loss
        sample = guard(self)
        row = app.monitor.current
        key = "prefill_checks" if spec.vision else "prefill_done"
        if loss is None and row and row.get("phase") == "prefill" and row.get(key, 0) > 0:
            original = sample or read_vm()
            if not original or original.reclaimable <= reserve or original.pressure != 1:
                raise RuntimeError("Real headroom could not be confirmed")
            loss = time.monotonic()
            return limited()
        return sample

    def wait_for(fn):
        deadline = time.monotonic() + 120
        while not fn():
            if task.done():
                task.result()
                raise RuntimeError("The worker stopped")
            if time.monotonic() >= deadline:
                raise TimeoutError("Worker state did not change")
            app.stopping.wait(0.05)

    ports = []
    with (
        device_lock(),
        tempfile.TemporaryDirectory() as d,
        patch.dict(os.environ, ATELIER_HOME=d),
        patch.object(WorkerGuard, "check", during),
        patch("atelier_mlx.engine.read_vm", side_effect=limited),
        ThreadPoolExecutor(max_workers=1) as pool,
        timing_window() as system,
    ):
        task = pool.submit(serve, app, 0, announce=ports.append)
        try:
            wait_for(lambda: ports and app.monitor.state == "standby")
            client = Local(ports[0])
            count = client.call(COUNT, body)["input_tokens"]
            try:
                client.call(MESSAGE, body)
            except RuntimeError as exc:
                if "HTTP 429" not in str(exc):
                    raise
            else:
                raise AssertionError("The generation escaped the reserve test")
            if loss is None:
                raise RuntimeError("No active prefill intervention occurred")
            wait_for(lambda: app.monitor.state == "standby" and app.monitor.info.get("unloads") == 1)
            elapsed = time.monotonic() - loss
            assert client.call(COUNT, body)["input_tokens"] == count
            snapshot = client.status()
            row = snapshot["rows"][-1]
            info = snapshot["info"]
            assert row["status"] == 429 and row["reserve_lost"] and not row.get("retained_input")
            assert row.get("prefill_done", 0) < count and not row.get("output", 0)
            assert info["reserve_interruptions"] == info["pressure_parks"] == info["reloads"] == 1
            assert info["standby_active_mib"] < 64 and not info["resident"]["cache_mib"]
            report = dict(
                model=alias,
                input=count,
                reserve_mib=reserve,
                done=row.get("prefill_done", 0),
                checks=row.get("prefill_checks", 0),
                prefill_interval_s=row.get("prefill_interval_s"),
                status=row["status"],
                counts=2,
                remaining_mib=info["standby_active_mib"],
                to_standby_s=round(elapsed, 4),
                reloads=1,
                retry=retry,
            )
            if retry:
                response = client.call(MESSAGE, body)
                text = "".join(p.get("text", "") for p in response["content"]).strip()
                after = client.status()
                assert text == EXPECTED and after["info"]["reloads"] == 2
                final = after["rows"][-1]
                assert final["status"] == 200 and final["reused"] == 0 and final["input"] == count
                report.update(reloads=2, correct=True, reused=0)
        finally:
            app.stopping.set()
            app.pending.set()
            task.result(timeout=90)
            if ports:
                assert not session_path(ports[0]).exists()
    print(json.dumps(dict(report, **system)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("--reserve-mib", type=int, default=4096)
    p.add_argument("--retry", action="store_true")
    args = p.parse_args()
    observe(args.model, args.reserve_mib, args.retry)
