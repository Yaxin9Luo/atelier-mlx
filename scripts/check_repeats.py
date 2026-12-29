"""Real Claude Code reads against a scripted, loopback-only model.

Exercise identical missing files, repeated successful reads and a file
whose contents change. No user data, API credentials or model weights.
"""

from __future__ import annotations

import json
import os
import tempfile
import threading
from pathlib import Path
from unittest.mock import patch

from atelier_mlx.config import Hardware, Model, Policy
from atelier_mlx.engine import Completion
from atelier_mlx.server import Gateway, serve

if __package__:
    from .check_clients import Echo, claude_options, executable, invoke
else:
    from check_clients import Echo, claude_options, executable, invoke


def exercise(case, limit, failures=0):
    if case not in ("missing", "same", "changing", "different", "changing-errors", "recovery"):
        raise ValueError("Unknown read control")
    path = executable("claude")
    rows = []
    with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, ATELIER_HOME=folder):
        top = Path(folder).resolve()
        for name in ("config", "work", "tmp"):
            (top / name).mkdir(mode=0o700)
        target = top / "work" / "entry.txt"
        if case != "missing":
            target.write_text("first observation\n")

        class Probe(Echo):
            def run(self, turn, update, emit):
                i = len(rows)
                if i > 6 or turn.scope != "fixture":
                    raise RuntimeError("Unexpected conversation")
                rows.append(
                    (turn.repeated_batches, turn.identical_rounds, turn.tool_errors, turn.failed_rounds)
                )
                if i == 6:
                    return super().run(turn, update, emit)
                file = target
                if case == "changing":
                    target.write_text("new value " + str(i) + "\n" + "x" * i)
                if case in ("different", "changing-errors", "recovery"):
                    file = target.with_name("file-" + str(i) + ".txt")
                    if case == "different" or (case == "recovery" and i in (2, 5)):
                        file.write_text("same value\n")
                parts = [
                    dict(
                        type="tool_use", id=f"fixture_{i}", name="Read", input=dict(file_path=str(file))
                    )
                ]
                update(phase="prefill", input=5)
                return Completion(parts, dict(input=5, output=3, phase="done", seconds=0.01), "stop")

        spec = Model("qwen27", Path("."), None, "qwen3", 4, 1, 262144, 4096, "fixture")
        app = Gateway(
            spec,
            Policy(32768, 1024, 512, 1, 1),
            Hardware("fixture", 1, True),
            record=False,
            max_identical_rounds=limit,
            max_failed_rounds=failures,
        )
        ports = []
        worker = threading.Thread(target=serve, args=(app, 0, Probe, ports.append), daemon=True)
        worker.start()
        try:
            for _ in range(250):
                if ports and app.monitor.state == "ready":
                    break
                threading.Event().wait(0.02)
            if not ports or app.monitor.state != "ready":
                raise RuntimeError("Loopback worker was not ready")
            port = ports[0]
            env, args = claude_options(
                path, top, f"http://127.0.0.1:{port}", spec.alias, app.token, 1024
            )
            env.update(
                ANTHROPIC_CUSTOM_HEADERS="X-Atelier-Session: fixture", CLAUDE_CODE_ATTRIBUTION_HEADER="0"
            )
            args += [
                "--tools",
                "Read",
                "--allowedTools",
                "Read",
                "-p",
                "Check the files in this folder. When finished say apricot.",
            ]
            code, out, _ = invoke(path, top, port, env, args, timeout=45)
            refused = app.monitor.info.get("repeat_refusals", 0)
            stopped = app.monitor.info.get("failed_refusals", 0)
            success = not code and out.strip().lower() == b"apricot"
        finally:
            app.stopping.set()
            app.pending.set()
            worker.join(6)
        if worker.is_alive() or not rows:
            raise RuntimeError("Client or server did not finish")
    result = dict(
        case=case,
        limit=limit,
        generations=len(rows),
        same_calls=max(r[0] for r in rows),
        identical=max(r[1] for r in rows),
        errors=max(r[2] for r in rows),
        refused=refused,
        exit=code,
        finished=success,
    )
    if case in ("changing-errors", "recovery") or failures:
        result.update(
            failure_limit=failures, failed_refusals=stopped, max_failed_seen=max(r[3] for r in rows)
        )
    print(json.dumps(result), flush=True)
    if failures and case == "changing-errors":
        if success or not code or refused or not stopped or len(rows) != failures:
            raise RuntimeError("Changing errors were not stopped")
    elif limit and case in ("missing", "same"):
        if success or not code or not refused or len(rows) != limit:
            raise RuntimeError("Duplicate requests were not stopped")
    elif not success or refused or stopped or len(rows) != 7:
        raise RuntimeError("Fresh work was blocked")
    if case == "recovery" and (result["max_failed_seen"] != 2 or result["errors"] != 4):
        raise RuntimeError("The intervening successes were not tracked")
    return result


if __name__ == "__main__":
    for pair in (
        ("missing", 0),
        ("missing", 3),
        ("same", 0),
        ("same", 3),
        ("changing", 3),
        ("different", 3),
        ("changing-errors", 3),
        ("changing-errors", 3, 3),
        ("recovery", 3, 3),
    ):
        exercise(*pair)
