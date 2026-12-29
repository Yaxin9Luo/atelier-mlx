"""End actual lazy decoder loading after the first group, before a forward."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from atelier_mlx.backends import vision
from atelier_mlx.config import MIB, Hardware, policy, require_runtime, resolve
from atelier_mlx.engine import Engine
from atelier_mlx.protocol import COUNT, MESSAGE
from atelier_mlx.server import Gateway, accelerator_bytes, serve, session_path
from atelier_mlx.startup import loaded_engine
from atelier_mlx.telemetry import Monitor, device_lock, timing_window

if __package__:
    from .check_coding import Local
else:
    from check_coding import Local


def reserved(alias):
    """Inject only a warning reading, keeping the real VM watchdog active."""
    hw, spec = Hardware.detect(), resolve(alias)
    require_runtime(spec, hw)
    if not spec.vision:
        raise ValueError("This exercise is for the hybrid model")
    app = Gateway(
        spec, policy(spec, hw, 4096, 512), hw, reserve_mib=1024, start_standby=True, record=False
    )
    materialize = vision.materialize_text
    checks = []

    def warn(model, evaluate, check):
        def note(done, n):
            checks.append((done, n, accelerator_bytes()))
            if not done:
                return check(done, n)
            pulse = app.monitor.pulse

            def warning():
                data = pulse()
                if data is None:
                    raise RuntimeError("No VM counters")
                return dict(data, pressure=max(2, data["pressure"]))

            with patch.object(app.monitor, "pulse", warning):
                check(done, n)
            raise AssertionError("Reserved reload did not stop on pressure")

        materialize(model, evaluate, note)

    with (
        device_lock(),
        tempfile.TemporaryDirectory() as d,
        patch.dict(os.environ, ATELIER_HOME=d),
        patch.object(vision, "materialize_text", warn),
        ThreadPoolExecutor(max_workers=1) as pool,
        timing_window() as system,
    ):
        ports = []
        worker = pool.submit(serve, app, 0, announce=ports.append)
        try:
            deadline = time.monotonic() + 60
            while not ports or app.monitor.state != "standby":
                if worker.done():
                    worker.result()
                if time.monotonic() > deadline:
                    raise TimeoutError("No standby service")
                app.stopping.wait(0.05)
            client = Local(ports[0])
            msg = dict(
                model=alias,
                messages=[dict(role="user", content="What color is the sky?")],
                max_tokens=16,
            )
            count = client.call(COUNT, msg)["input_tokens"]
            try:
                client.call(MESSAGE, msg)
            except RuntimeError as exc:
                if "HTTP 429" not in str(exc):
                    raise
            else:
                raise AssertionError("Generation unexpectedly ran")
            assert client.call(COUNT, msg)["input_tokens"] == count
            status = client.status()
            info = status["info"]
            assert status["state"] == "standby" and not status["total"]
            assert info["standby_counts"] == 2 and "loading" not in info and "startup" not in info
            assert info["deferred_loads"] == info["wake_refusals"] == 1
            assert info["standby_active_mib"] < 64 and not info.get("reloads")
            assert len(checks) == 2
            done, layers, memory = checks[-1]
            assert 0 < done < layers and memory > checks[0][2]
            result = dict(
                model=alias,
                evaluated=done,
                layers=layers,
                status=429,
                counts=2,
                input=count,
                jobs=status["total"],
                added_mib=round((memory - checks[0][2]) / MIB, 2),
                remaining_mib=info["standby_active_mib"],
            )
        finally:
            app.stopping.set()
            app.pending.set()
            worker.result(timeout=90)
            if ports:
                assert not session_path(ports[0]).exists()
    print(json.dumps(dict(result, **system)))


def exercise(alias):
    hw = Hardware.detect()
    spec = resolve(alias)
    require_runtime(spec, hw)
    if not spec.vision:
        raise ValueError("This exercise is for the hybrid model")
    plan = policy(spec, hw, 4096, 512)
    mon = Monitor({}, record=False)
    stop = threading.Event()
    actual = vision.materialize_text
    checks = []

    def interrupt(model, evaluate, check):
        def note(done, n):
            checks.append((done, n, accelerator_bytes()))
            if done:
                stop.set()
            check(done, n)

        actual(model, evaluate, note)

    with device_lock(), timing_window() as system:
        before = accelerator_bytes(reclaim=True)
        with patch.object(vision, "materialize_text", interrupt):
            try:
                with loaded_engine(spec, plan, Engine, mon, stop):
                    raise AssertionError("Unexpected full model load")
            except RuntimeError as exc:
                if not stop.is_set() or "Startup interrupted" not in str(exc):
                    raise
        after = accelerator_bytes(reclaim=True)
    if len(checks) != 2 or "loading" in mon.info or "startup" in mon.info:
        raise RuntimeError("Load state did not clear")
    done, total, during = checks[-1]
    if not 0 < done < total or during <= before or after - before >= 64 * MIB:
        raise RuntimeError("Unexpected partial weight allocation")
    print(
        json.dumps(
            dict(
                model=alias,
                evaluated=done,
                layers=total,
                checks=len(checks),
                added_mib=round((during - before) / MIB, 2),
                remaining_mib=round((after - before) / MIB, 2),
                **system,
            )
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", nargs="?", default="qwen27")
    parser.add_argument(
        "--wake-warning",
        action="store_true",
        help="Test a transient warning during a reserved wake over loopback",
    )
    args = parser.parse_args()
    (reserved if args.wake_warning else exercise)(args.model)
