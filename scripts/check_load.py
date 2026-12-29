"""Cancel actual lazy decoder loading after the first group. No prompt or draft."""

from __future__ import annotations

import argparse
import json
import threading
from unittest.mock import patch

from atelier_mlx.backends import vision
from atelier_mlx.config import MIB, Hardware, policy, require_runtime, resolve
from atelier_mlx.engine import Engine
from atelier_mlx.server import accelerator_bytes
from atelier_mlx.startup import loaded_engine
from atelier_mlx.telemetry import Monitor, device_lock, timing_window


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
    exercise(parser.parse_args().model)
