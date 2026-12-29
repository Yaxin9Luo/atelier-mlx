"""One real Claude Code process, one real local model, four files and a ticket.

Only synthetic Read/Edit work is allowed. Nothing in the working tree is read.
All completions (including summaries) come from the same local engine. Report
code tests, ticket retention and strict format independently. --stress lowers
the client's trigger for this small project, not the server's admission limit.
"""

from __future__ import annotations

import argparse
import json
import tempfile
import threading
import time
from dataclasses import replace
from pathlib import Path

from atelier_mlx.cli import claude_limits
from atelier_mlx.config import Hardware, policy, require_runtime, resolve
from atelier_mlx.engine import Engine
from atelier_mlx.server import Gateway, serve
from atelier_mlx.telemetry import device_lock, timing_window

if __package__:
    from .check_clients import claude_options, executable, invoke
    from .check_long_agent import RULES, Release
else:
    from check_clients import claude_options, executable, invoke
    from check_long_agent import RULES, Release

TICKET = "CORMORANT-417"
CONTRACT = f"Approved release ticket {TICKET}\n" + RULES


def prepare(work):
    project = Release(work)
    (work / "release.txt").write_text(CONTRACT)
    headers = {}
    for path, case in project.targets.items():
        headers[path] = "".join(
            f"# Audit batch {j:03d} for {path}: configuration intact; archived.\n" for j in range(25)
        )
        (work / path).write_text(headers[path] + case.source)
    return project, headers


def check(project, headers):
    root = project.root
    clean = (
        not root.is_symlink()
        and {f.name for f in root.iterdir()} == project.paths
        and all(not f.is_symlink() and f.is_file() and f.stat().st_size <= 2048 for f in root.iterdir())
        and (root / "release.txt").read_bytes() == CONTRACT.encode()
    )
    return {
        name: clean
        and (root / name).read_bytes().startswith(headers[name].encode())
        and project.test(name, final=True) == "PASS"
        for name in project.targets
    }


def exercise(model, *, stress=False, bits=16, cap=1536):
    path = executable("claude")
    hw = Hardware.detect()
    spec = resolve(model)
    require_runtime(spec, hw)
    plan = replace(policy(spec, hw, 12288, cap), cache_edits=spec.vision, kv_bits=bits)
    app = Gateway(spec, plan, hw, record=False, idle=160)
    requests = []

    class Observer(Engine):
        def run(self, turn, *a, **kw):
            if turn.scope == "startup":
                return super().run(turn, *a, **kw)
            if turn.scope != "release" or len(requests) >= 28:
                raise RuntimeError("Unexpected CLI conversation or request count")
            last = turn.messages[-1]
            # Client versions may phrase their summary request differently.
            summary = (
                last["role"] == "user"
                and "summar" in last["content"].lower()
                and any(m["role"] == "tool" for m in turn.messages)
            )
            result = super().run(turn, *a, **kw)
            row = {
                "request": len(requests) + 1,
                "summary_request": summary,
                "has_ticket": any(TICKET in m["content"] for m in turn.messages),
                "output_ticket": any(TICKET in r.get("text", "") for r in result.parts),
                "truncated": result.finish == "length",
                "reads": sum(p.get("name") == "Read" for p in result.parts),
                "edits": sum(p.get("name") == "Edit" for p in result.parts),
                **{
                    name: result.stats.get(name)
                    for name in (
                        "input",
                        "reused",
                        "output",
                        "seconds",
                        "ttft_s",
                        "cache_mib",
                        "peak_mib",
                    )
                },
            }
            requests.append(row)
            print(json.dumps(row), flush=True)
            return result

    with device_lock(), tempfile.TemporaryDirectory() as folder:
        top = Path(folder).resolve()
        for name in ("work", "config", "tmp"):
            (top / name).mkdir(mode=0o700)
        work = top / "work"
        project, headers = prepare(work)
        ports = []
        thread = threading.Thread(target=serve, args=(app, 0, Observer, ports.append), daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + 120
            while app.monitor.state != "ready" and thread.is_alive() and time.monotonic() < deadline:
                app.stopping.wait(0.1)
            if not ports or app.monitor.state != "ready":
                raise RuntimeError("Could not load the local model")
            port = ports[0]
            env, args = claude_options(path, top, f"http://127.0.0.1:{port}", model, app.token, cap)
            env.update(
                ANTHROPIC_CUSTOM_HEADERS="X-Atelier-Session: release",
                CLAUDE_CODE_ATTRIBUTION_HEADER="0",
                **claude_limits(plan.context, plan.output),
            )
            if stress:
                env["CLAUDE_AUTOCOMPACT_PCT_OVERRIDE"] = "3"
            args.extend(
                [
                    "--tools",
                    "Read,Edit",
                    "--allowedTools",
                    "Read",
                    "Edit",
                    "-p",
                    f"Process this release in {work}. First read release.txt, which has the authoritative rules and a ticket ID. "
                    "Then open and fix shipping.py, booking.py, quota.py and renewal.py, in that order, finishing each before moving to the next. "
                    "Edit only comparison operators to match the approved rules. Keep validation and comments intact. Never modify release.txt. "
                    "I run the tests. After all four edits reply only with the ticket ID.",
                ]
            )
            with timing_window() as system:
                start = time.monotonic()
                code, stdout, _ = invoke(path, top, port, env, args, timeout=780)
                tests = check(project, headers)
                dt = round(time.monotonic() - start, 3)
            return dict(
                exit=code,
                stress=stress,
                kv_bits=bits,
                tests=tests,
                retained=TICKET.encode() in stdout,
                strict=stdout.strip() == TICKET.encode(),
                summary_requests=sum(r["summary_request"] for r in requests),
                summary_cap_hits=sum(r["summary_request"] and r["truncated"] for r in requests),
                summary_s=round(sum(r["seconds"] for r in requests if r["summary_request"]), 3),
                elapsed_s=dt,
                **system,
            )
        finally:
            app.stopping.set()
            thread.join(40)
            if thread.is_alive():
                raise RuntimeError("Model worker did not release in time")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", nargs="?", default="qwen27")
    p.add_argument("--stress", action="store_true")
    p.add_argument("--kv-bits", type=int, choices=(4, 8, 16), default=16)
    p.add_argument("--max-output", type=int, default=1536)
    a = p.parse_args()
    result = exercise(a.model, stress=a.stress, bits=a.kv_bits, cap=a.max_output)
    print(json.dumps(result))
    if (
        result["exit"]
        or not result["strict"]
        or not all(result["tests"].values())
        or (a.stress and not result["summary_requests"])
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
