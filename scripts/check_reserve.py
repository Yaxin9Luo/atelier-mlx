"""Reject two jobs without allocating artificial memory or executing tools.

A real local HTTP client and model handle the accepted turns. Only the
admission reader sees the smaller test allowance. Actual memory watchdogs
continue to sample the Mac, and the test can only *lower* reported room.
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
from atelier_mlx.memory import read_vm
from atelier_mlx.protocol import COUNT, MESSAGE
from atelier_mlx.server import Gateway, serve, session_path
from atelier_mlx.telemetry import device_lock, timing_window

if __package__:
    from .check_coding import Local
    from .check_context import EXPECTED, INSPECT, trace
else:
    from check_coding import Local
    from check_context import EXPECTED, INSPECT, trace


def observe(alias, reserve=1024, *, parked=False, yield_idle=False):
    spec = resolve(alias)
    hw = Hardware.detect()
    require_runtime(spec, hw)
    plan = replace(policy(spec, hw, 4096, 512, hot_mib=1024 if parked else 0), compact_tools=True)
    body = dict(
        model=alias,
        system="Answer user questions based on the recorded build results.",
        tools=[INSPECT],
        messages=trace(3),
        max_tokens=32,
        temperature=0,
        top_p=1,
    )
    preview = dict(body, atelier_preflight=True)
    limit = None

    def limited():
        real = read_vm()
        if limit is None or real is None:
            return real
        return real._replace(reclaimable=min(limit, real.reclaimable))

    def denied(scope):
        try:
            client.call(MESSAGE, dict(body, stream=True), scope)
        except RuntimeError as exc:
            if "HTTP 429" not in str(exc):
                raise
        else:
            raise AssertionError("Request unexpectedly succeeded")

    def answer(scope="primary"):
        response = client.call(MESSAGE, body, scope)
        text = "".join(p.get("text", "") for p in response["content"]).strip()
        assert text == EXPECTED
        return client.status()

    with (
        device_lock(),
        tempfile.TemporaryDirectory() as d,
        patch.dict(os.environ, ATELIER_HOME=d),
        patch("atelier_mlx.server.read_vm", side_effect=limited),
        patch("atelier_mlx.engine.read_vm", side_effect=limited),
        ThreadPoolExecutor(max_workers=1) as pool,
        timing_window() as system,
    ):
        app = Gateway(
            spec,
            plan,
            hw,
            start_standby=True,
            reserve_mib=reserve,
            standby_after=60 if yield_idle else 0,
            record=False,
            idle=90,
        )
        ports = []
        worker = pool.submit(serve, app, 0, announce=ports.append)
        try:
            deadline = time.monotonic() + 60
            while not ports or app.monitor.state != "standby":
                if worker.done():
                    worker.result()
                if time.monotonic() > deadline:
                    raise TimeoutError("CPU counter startup")
                app.stopping.wait(0.05)
            client = Local(ports[0])
            cold = client.call(COUNT, preview, "primary")["atelier"]["wake"]
            assert cold["estimated_room"]
            limit = cold["minimum_mib"] - 1
            denied("primary")
            idle = client.status()
            assert idle["state"] == "standby" and not idle["total"]
            assert not idle["info"].get("reloads") and idle["info"]["wake_refusals"] == 1
            limit = None
            first = answer()
            n = first["rows"][-1]["input"]
            assert first["info"]["host_reuses"] == 1
            warm = client.call(COUNT, preview, "secondary")["atelier"]["resident"]
            assert warm["estimated_room"]
            limit = warm["fresh_mib"] - 1
            for scope in ("primary", "secondary"):
                summary = client.call(COUNT, preview, scope)["atelier"]["resident"]
                assert not summary["estimated_room"] and summary["fresh_mib"] == limit + 1
            denied("secondary")
            mid = client.status()
            assert mid["info"]["resident"] == first["info"]["resident"]
            assert mid["rows"][-1]["memory_refused"] == 1
            last = answer()
            assert [r["status"] for r in last["rows"]] == [200, 429, 200]
            row = last["rows"][-1]
            assert row["input"] == n and row["reused"] == n - 1
            assert row["request_floor_mib"] + row["credited_mib"] == warm["fresh_mib"]
            assert last["info"]["room_refusals"] == 1 and last["info"]["reloads"] == 1
            report = dict(
                model=alias,
                reserve_mib=reserve,
                wake_mib=cold["minimum_mib"],
                fresh_mib=warm["fresh_mib"],
                applied_mib=row["request_floor_mib"],
                credited_mib=row["credited_mib"],
                input=n,
                reused=row["reused"],
                reloads=last["info"]["reloads"],
                cold_rejections=last["info"]["wake_refusals"],
                resident_rejections=last["info"]["room_refusals"],
                correct=2,
            )
            if parked:
                limit = None
                second = answer("secondary")
                assert second["rows"][-1]["reused"] == 0
                limit = row["request_floor_mib"] - 1
                denied("primary")
                limit += 1
                denied("unseen")
                assert client.status()["info"]["resident"] == second["info"]["resident"]
                restored = []
                for scope, hit in (("primary", 1), ("primary", 0), ("secondary", 1)):
                    last = answer(scope)
                    entry = last["rows"][-1]
                    assert entry["reused"] == n - 1 and entry.get("hot_hit", 0) == hit
                    assert entry["request_floor_mib"] == limit
                    assert entry["credited_mib"] == row["credited_mib"]
                    restored.append(entry["reused"])
                assert last["info"]["room_refusals"] == 3 and last["info"]["reloads"] == 1
                report.update(
                    hot_mib=plan.hot_mib, returns=restored, hot_hits=2, resident_rejections=3, correct=6
                )
            if yield_idle:
                # Model real contention by lowering only the service's view
                # of available memory. Never allocate dummy pressure buffers.
                limit = reserve - 1
                started = time.monotonic()
                while app.monitor.state != "standby":
                    if worker.done():
                        worker.result()
                        raise RuntimeError("Worker quit before yielding its reserve")
                    if time.monotonic() > started + 20:
                        raise TimeoutError("Idle weights did not leave memory")
                    app.stopping.wait(0.05)
                delay = time.monotonic() - started
                info = client.status()["info"]
                assert info["last_park"] == "reserve" and info["pressure_parks"] == 1
                assert info["standby_active_mib"] < 64
                assert not client.call(COUNT, preview, "primary")["atelier"]["wake"]["estimated_room"]
                denied("primary")
                assert client.status()["info"]["reloads"] == 1
                limit = None
                final = answer()
                assert final["info"]["reloads"] == 2 and final["info"]["wake_refusals"] == 2
                assert final["rows"][-1]["reused"] == 0
                report.update(
                    reloads=2,
                    correct=report["correct"] + 1,
                    cold_rejections=2,
                    idle_release_s=round(delay, 3),
                    freed_mib=info["standby_freed_mib"],
                    live_mib=info["standby_active_mib"],
                    after_wake_reused=0,
                )
        finally:
            app.stopping.set()
            app.pending.set()
            worker.result(timeout=90)
            if ports:
                assert not session_path(ports[0]).exists()
    print(json.dumps(dict(report, **system)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", nargs="?", default="qwen4")
    parser.add_argument(
        "--parked", action="store_true", help="Return to two projects at the credited memory floor"
    )
    parser.add_argument(
        "--yield-idle",
        action="store_true",
        help="Exercise the idle reserve, a refused cold turn, then a second load at normal headroom.",
    )
    args = parser.parse_args()
    observe(args.model, parked=args.parked, yield_idle=args.yield_idle)
