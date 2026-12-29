"""Native Claude Code with one local model, four files and a ticket.

Only synthetic Read/Edit work is allowed. Nothing in the working tree is read.
All completions (including summaries) come from the same local engine. Report
code tests, ticket retention and strict format independently. --stress lowers
the client's trigger for this small project, not the server's admission limit.
An opt-in follow-up launches a second clean client on the edited directory.
Only public tests can trigger or guide the follow-up.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import threading
import time
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from atelier_mlx.cli import claude_limits
from atelier_mlx.config import Hardware, policy, require_runtime, resolve
from atelier_mlx.engine import Engine
from atelier_mlx.handoff import Handoff
from atelier_mlx.project import continuation
from atelier_mlx.server import Gateway, serve
from atelier_mlx.telemetry import device_lock, timing_window

if __package__:
    from .check_clients import claude_options, executable, invoke
    from .check_coding import shape
    from .check_long_agent import RULES, Release
else:
    from check_clients import claude_options, executable, invoke
    from check_coding import shape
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


def intact(project):
    root = project.root
    return (
        not root.is_symlink()
        and {f.name for f in root.iterdir()} == project.paths
        and all(not f.is_symlink() and f.is_file() and f.stat().st_size <= 2048 for f in root.iterdir())
        and (root / "release.txt").read_bytes() == CONTRACT.encode()
    )


def check(project, headers, *, final=True):
    clean = intact(project)
    return {
        name: clean
        and (project.root / name).read_bytes().startswith(headers[name].encode())
        and project.test(name, final=final) == "PASS"
        for name in project.targets
    }


def outcomes(project, headers, results):
    """Public counters only, computed after the follow-up message has been frozen."""
    if not intact(project):
        return dict.fromkeys(project.targets, "invalid_tree")
    causes = {}
    for name, task in project.targets.items():
        data = (project.root / name).read_bytes()
        if results[name]:
            causes[name] = "pass"
        elif data == (headers[name] + task.source).encode():
            causes[name] = "unchanged"
        elif not data.startswith(headers[name].encode()):
            causes[name] = "header"
        else:
            try:
                allowed = shape(data.decode()) == shape(task.source)
            except (ValueError, SyntaxError, RecursionError):
                allowed = False
            causes[name] = "comparison" if allowed else "structure"
    return causes


def followup(project, headers, mode, original):
    """Make a fresh user request with no generated prose, source or private tests."""
    if mode == "stop" or not intact(project):
        return None
    public = check(project, headers, final=False)
    failed = [name for name, passed in public.items() if not passed]
    if not failed:
        return None
    if mode == "retry":
        return original
    if mode not in {"handoff", "examples", "brief", "minimal"}:
        raise ValueError("Unknown follow-up mode")
    memory = Handoff(
        "release",
        f"Finish this release in {project.root}. First read release.txt for the authoritative rules "
        "and ticket ID. Never edit it. Keep all comments and validation intact. Only change "
        "comparison operators in the failed files. I run the tests.",
    )
    for path in sorted(project.paths):
        memory.observe(path, (project.root / path).read_bytes())
    for name, passed in public.items():
        memory.tested(Path(name).stem, passed)
    focus = "Public checks failed for " + ", ".join(failed) + ". "
    if mode == "examples":
        # Only the fixture author's public assertions. Never read the candidate
        # as an instruction or include the held-out checks here.
        for name in failed:
            examples = project.targets[name].tests.splitlines()
            focus += "\n" + name + "\n" + "\n".join(s for s in examples if s.startswith("assert "))
    focus += "\nRead each failing file in order and use Edit to correct it before moving to the next. "
    if mode == "minimal":
        focus += (
            "For each failure, use the exact text of the smallest complete expression from Read as old_string. "
            "Copy it to new_string and change only comparison operators. Preserve every identifier, operand, "
            "validation check, operator joining conditions and whitespace. "
            "Check each comparison in that expression against the contract before committing the edit. "
        )
    focus += "Do not edit passing files. After all fixes return only the ticket ID."
    if mode in {"brief", "minimal"}:
        return memory.contract + "\n\n" + continuation(memory, "release.txt", failed) + "\n\n" + focus
    return memory.begin(focus, single_request=True, inspect=["release.txt", *failed])[0]["content"]


def exercise(
    model,
    *,
    stress=False,
    bits=16,
    cap=1536,
    reserve=0,
    context=12288,
    compact_tools=False,
    client_percent=None,
    on_failure="stop",
):
    path = executable("claude")
    hw = Hardware.detect()
    spec = resolve(model)
    require_runtime(spec, hw)
    plan = replace(
        policy(spec, hw, context, cap, kv_bits=bits),
        cache_edits=spec.vision,
        compact_tools=compact_tools,
    )
    if stress and client_percent is not None:
        raise ValueError("Use one client trigger")
    if reserve < 0:
        raise ValueError("Expected a nonnegative memory reserve")
    limits = claude_limits(plan.context, plan.output, percent=3 if stress else client_percent)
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
                    name: result.stats.get(name, 0)
                    for name in (
                        "input",
                        "reused",
                        "output",
                        "seconds",
                        "ttft_s",
                        "cache_mib",
                        "peak_mib",
                        "compacted",
                        "excerpts",
                        "saved_tokens",
                        "cut_suffix",
                        "prefill_checks",
                    )
                },
            }
            requests.append(row)
            print(json.dumps(row), flush=True)
            return result

    with (
        device_lock(),
        tempfile.TemporaryDirectory() as folder,
        tempfile.TemporaryDirectory() as local,
        patch.dict(os.environ, ATELIER_HOME=local),
    ):
        app = Gateway(spec, plan, hw, record=False, idle=160, reserve_mib=reserve)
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
                **limits,
            )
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
                first_wall = round(time.monotonic() - start, 3)
                first_end = len(requests)
                first_strict = stdout.strip() == TICKET.encode()
                next_request = followup(project, headers, on_failure, args[-1]) if code == 0 else None
                # The reentry decision and message are fixed before any final checks.
                initial = tests = check(project, headers)
                first_outcomes = outcomes(project, headers, initial)
                protected = {}
                if next_request:
                    protected = {name: (work / name).read_bytes() for name in initial if initial[name]}
                    code, stdout, _ = invoke(
                        path, top, port, env, [*args[:-1], next_request], timeout=780
                    )
                    tests = check(project, headers)
                dt = round(time.monotonic() - start, 3)
            return dict(
                exit=code,
                stress=stress,
                kv_bits=bits,
                context=context,
                cap=cap,
                reserve_mib=reserve,
                compact_tools=compact_tools,
                client_percent=int(limits["CLAUDE_AUTOCOMPACT_PCT_OVERRIDE"]),
                cuts=sum(r["compacted"] for r in requests),
                requests=len(requests),
                on_failure=on_failure,
                first_requests=first_end,
                first_client_s=first_wall,
                first_strict=first_strict,
                initial=initial,
                initial_outcomes=first_outcomes,
                outcomes=outcomes(project, headers, tests),
                followed=bool(next_request),
                untouched=intact(project)
                and all((work / k).read_bytes() == v for k, v in protected.items()),
                new_input=sum(r["input"] - r["reused"] for r in requests),
                output=sum(r["output"] for r in requests),
                peak_mib=max((r["peak_mib"] for r in requests), default=0),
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
    trigger = p.add_mutually_exclusive_group()
    trigger.add_argument("--stress", action="store_true")
    trigger.add_argument("--client-percent", type=int, help="Override the client's trigger only (1-100)")
    p.add_argument("--kv-bits", type=int, choices=(4, 8, 16), default=16)
    p.add_argument("--max-output", type=int, default=1536)
    p.add_argument("--context", type=int, default=12288)
    p.add_argument("--reserve-mib", type=int, default=0)
    p.add_argument("--compact-tools", action="store_true")
    p.add_argument(
        "--on-failure",
        choices=("stop", "retry", "handoff", "examples", "brief", "minimal"),
        default="stop",
        help="Allow one fresh client request after a public test failure",
    )
    a = p.parse_args()
    result = exercise(
        a.model,
        stress=a.stress,
        bits=a.kv_bits,
        cap=a.max_output,
        context=a.context,
        reserve=a.reserve_mib,
        compact_tools=a.compact_tools,
        client_percent=a.client_percent,
        on_failure=a.on_failure,
    )
    print(json.dumps(result))
    if (
        result["exit"]
        or not result["strict"]
        or not all(result["tests"].values())
        or not result["untouched"]
        or (a.stress and not result["summary_requests"])
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
