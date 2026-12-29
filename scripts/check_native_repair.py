"""Measure a native local coding client on isolated copies of Atelier files.

The parent fixture recreates the real volatile-tail failure. The two other
fixtures are controlled mutations. Only the trusted original tests run.
A model patch is compared as data, never imported or evaluated. Equivalent
but structurally different fixes can miss the strict reference score.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from unittest.mock import patch

from atelier_mlx.cli import claude_limits
from atelier_mlx.config import Hardware, policy, require_runtime, resolve
from atelier_mlx.engine import Engine
from atelier_mlx.memory import MemoryStop
from atelier_mlx.server import Gateway, serve, session_path
from atelier_mlx.telemetry import device_lock, timing_window

if __package__:
    from .check_clients import claude_options, executable, invoke
else:
    from check_clients import claude_options, executable, invoke

BASE = Path(__file__).resolve().parents[1]


def dependency_names():
    """Copy only the package's Python sources and the trusted test helpers."""
    for source in (BASE / "atelier_mlx").rglob("*.py"):
        yield source.relative_to(BASE)
    yield Path("tests/__init__.py")
    yield Path("tests/support.py")


@dataclass(frozen=True)
class Repair:
    source: str
    test: str
    expected: str
    bad: str
    issue: str
    assertion: str

    @property
    def tests(self):
        return f"tests/{self.test.split('.')[1]}.py"

    def original(self):
        return (BASE / self.source).read_text(encoding="utf-8")

    def broken(self):
        body = self.original()
        if body.count(self.expected) != 1:
            raise ValueError("Update the regression fixture for this source revision")
        return body.replace(self.expected, self.bad)

    def stage(self, work, dependencies=False):
        for path, content in [
            (self.source, self.broken()),
            (self.tests, (BASE / self.tests).read_text()),
        ]:
            dest = work / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(content, encoding="utf-8")
        extras = {}
        if dependencies:
            for path in dependency_names():
                if str(path) == self.source:
                    continue
                origin = BASE / path
                if origin.resolve(strict=True) != origin or not origin.is_file():
                    raise RuntimeError("Expected regular package sources")
                dest = work / path
                dest.parent.mkdir(parents=True, exist_ok=True)
                extras[dest] = origin.read_bytes()
                dest.write_bytes(extras[dest])
        return extras

    def prompt(self, work, test_line=False, full_read=False, report=None):
        if report:
            if test_line or full_read:
                raise ValueError("Choose one repair prompt")
            return (
                f"Fix a failing test in {work}. {self.issue} "
                f"The implementation is in {self.source}. The failing test is {self.test}.\n"
                f"{report}\n"
                "Read the implementation and use Edit to repair the affected calculation only. "
                "Keep unrelated lines and tests intact. I run the tests. Finish by briefly explaining the fix."
            )
        location = ""
        if test_line:
            body = (BASE / self.tests).read_text()
            number = body[: body.index(self.assertion)].count("\n") + 1
            location = f" (failing assertion on line {number})"
        read = "Read both files in full without offset or limit before editing. " if full_read else ""
        return (
            f"Fix a failing test in {work}. {self.issue} "
            f"Read the failing test {self.test} in {self.tests}{location} and the implementation in {self.source}. "
            f"{read}Use Edit to repair the affected calculation only. Keep unrelated lines and tests intact. "
            "There are no other inputs. I run the tests. Finish by briefly explaining the fix."
        )

    def target_class(self, work, part):
        """Classify a requested path without opening, logging or resolving it."""
        value = part.get("input", {}).get("file_path")
        if not isinstance(value, str):
            return "unclassified"
        path = Path(value)
        if path.is_absolute():
            if not path.is_relative_to(work):
                return "outside"
            path = path.relative_to(work)
        if ".." in path.parts:
            return "unclassified"
        if str(path) == self.tests:
            return "test"
        if str(path) == self.source:
            return "source"
        if path in dependency_names():
            return "dependency"
        return "other"

    def score(self, work, extras=None):
        def valid(path):
            return not path.is_symlink() and path.is_file() and path.stat().st_size <= 100_000

        extras = extras or {}
        files = list(work.rglob("*"))
        test = work / self.tests
        target = work / self.source
        intact = (
            not work.is_symlink()
            and all(
                not p.is_symlink() and (p.is_dir() or p in (test, target) or p in extras) for p in files
            )
            and all(valid(p) and p.read_bytes() == content for p, content in extras.items())
            and valid(test)
            and test.read_bytes() == (BASE / self.tests).read_bytes()
        )
        same = changed = syntax = False
        if intact and valid(target):
            try:
                body = target.read_text(encoding="utf-8")
                changed = body != self.broken()
                candidate = ast.dump(ast.parse(body))
                syntax = True
                same = candidate == ast.dump(ast.parse(self.original()))
            except (UnicodeError, SyntaxError, RecursionError, ValueError):
                pass
        return dict(intact=intact, changed=changed, parseable=syntax, reference=same and intact)

    def observed(self, work, messages, failures=None, evidence=None):
        """Count only calls with a paired, non-error receipt from this client.

        A subsequent request can repeat the entire transcript. Return flags
        to union across requests, never contents, generated code or paths.
        """
        flags = set()
        for index, message in enumerate(messages):
            if message["role"] != "assistant":
                continue
            for i, call in enumerate(message.get("tool_calls", ()), index + 1):
                if i >= len(messages) or messages[i]["role"] != "tool":
                    break
                body = messages[i].get("content", "")
                if not isinstance(body, str) or not body:
                    continue
                fn = call["function"]
                if body.startswith("[tool_result is_error=true]"):
                    if failures is not None:
                        failures.add(failure_kind(fn["name"], body))
                    continue
                path = fn["arguments"].get("file_path")
                if path in (self.source, str(work / self.source)):
                    if fn["name"] == "Edit":
                        flags.add("edited_source")
                    elif fn["name"] == "Read":
                        flags.add("read_source")
                        if evidence is not None and self.bad in body:
                            evidence.add("fault")
                elif fn["name"] == "Read" and path in (self.tests, str(work / self.tests)):
                    flags.add("read_test")
                    if evidence is not None and self.assertion in body:
                        evidence.add("assertion")
        return flags


def failure_kind(name, body):
    """Keep a closed set of diagnostics, never the returned text or arguments."""
    if name not in ("Read", "Edit"):
        return "other"
    lower = body.lower()
    for kind, markers in (
        ("not_read", ("has not been read", "must be read", "read it first")),
        ("stale", ("modified since", "changed since")),
        ("ambiguous", ("multiple matches", "more than one match", "found multiple")),
        ("unchanged", ("no changes", "exactly the same", "identical")),
        ("missing_text", ("string to replace not found", "old_string not found")),
        ("invalid", ("validation", "invalid input", "required parameter")),
        ("missing_file", ("does not exist", "no such file", "file not found")),
        ("denied", ("permission", "denied", "not allowed")),
    ):
        if any(marker in lower for marker in markers):
            return name.lower() + "_" + kind
    return name.lower() + "_other"


TASKS = {
    "parent": Repair(
        "atelier_mlx/backends/text.py",
        "tests.test_resident.BranchTests.test_durable_parent_preserves_both_a_tail_margin_and_chunk_alignment",
        "return end - end % alignment if alignment else end",
        "return cursor - cursor % alignment if alignment else end",
        "An aligned disk parent includes a volatile template tail. With a 1,562-token prompt, the parent ends at 1,536 and misses a 1,523-position common prefix.",
        "self.assertEqual(parent_end(1562, 1561, 512, 512), 1024)",
    ),
    "budget": Repair(
        "atelier_mlx/capacity.py",
        "tests.test_capacity.Capacity.test_wake_budget_reserves_rounded_input_and_reply_plus_one_page",
        "rows = (positions + PAGE_ROWS - 1) // PAGE_ROWS * PAGE_ROWS + PAGE_ROWS",
        "rows = (positions + PAGE_ROWS - 1) // PAGE_ROWS * PAGE_ROWS",
        "A cold wake underestimates attention memory. Reserve the next allocation page in addition to the whole pages needed for the request.",
        "self.assertEqual(wake_budget(hybrid, plan, 256), floor + 32 + 147)",
    ),
    "fork": Repair(
        "atelier_mlx/resident.py",
        "tests.test_resident.BranchTests.test_aligned_reuse_only_counts_cold_prefill_rows",
        "end = min(matched, previous[0], n)",
        "end = min(matched, n)",
        "An edited prompt can reuse positions generated by the previous decode as if they had come from a full prefill chunk. Respect the earlier prefill boundary.",
        "self.assertEqual(aligned_boundary(608, (419, 128), (700, 128)), 384)",
    ),
}


def failure_report(task, stderr):
    """Minimal observed diagnostics. Exclude paths outside the fixture and all patches."""
    output = stderr.decode("utf-8", errors="replace")
    result = re.findall(r"^AssertionError: (-?[0-9]+) != (-?[0-9]+)$", output, re.M)
    if task.assertion not in output or len(result) != 1:
        raise ValueError("Expected the known failing assertion and one numeric comparison")
    actual, expected = result[0]
    text = (BASE / task.tests).read_text()
    line = text[: text.index(task.assertion)].count("\n") + 1
    return f"{task.tests}:{line}\n{task.assertion}\nAssertionError: {actual} != {expected}"


def check_references(cases):
    """Prove the bundled tests reject each known defect before starting a CLI.

    No application of the generated patch enters this process. Only stage
    trusted project files and the fixed mutation from TASKS.
    """
    reports = {}
    for name in cases:
        task = TASKS[name]
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            extras = task.stage(root, dependencies=True)
            if (root / task.tests).read_text().count(task.assertion) != 1:
                raise ValueError("Update the expected test line for " + name)
            assert not task.score(root, extras)["reference"]
            (root / task.source).write_text(task.original())
            assert task.score(root, extras)["reference"]
            (root / task.source).write_text(task.broken())
            failure = subprocess.run(
                [sys.executable, "-E", "-B", "-S", "-m", "unittest", "-q", task.test],
                cwd=root,
                capture_output=True,
                timeout=30,
            )
            if failure.returncode != 1 or b"FAILED (failures=1)" not in failure.stderr:
                raise RuntimeError("Bundled test did not detect the known defect in " + name)
            reports[name] = failure_report(task, failure.stderr)
    result = subprocess.run(
        [
            sys.executable,
            "-E",
            "-B",
            "-S",
            "-m",
            "unittest",
            "-q",
            *(TASKS[name].test for name in cases),
        ],
        cwd=BASE,
        capture_output=True,
        timeout=30,
    )
    if result.returncode:
        raise RuntimeError("Trusted reference tests failed, run them independently")
    return reports


def exercise(
    alias,
    cases,
    context=16384,
    cap=768,
    *,
    excerpts=False,
    standby=False,
    bits=16,
    max_identical_rounds=0,
    max_failed_rounds=0,
    tiled_verify=False,
    reserve_mib=0,
    trace_counts=False,
    dependencies=False,
    test_line=False,
    full_read=False,
    reports=None,
):
    path = executable("claude")
    hw = Hardware.detect()
    spec = resolve(alias)
    require_runtime(spec, hw)
    plan = replace(
        policy(spec, hw, context, cap, kv_bits=bits),
        cache_edits=spec.vision,
        compact_tools=excerpts,
        tiled_verify=tiled_verify,
    )
    requests = []
    receipts = set()
    evidence = set()
    failures = set()
    active = None

    class Observed(Engine):
        def run(self, turn, *args, **kwargs):
            if turn.scope == "startup":
                return super().run(turn, *args, **kwargs)
            if turn.scope != active or len(requests) >= 18:
                raise MemoryStop("Unexpected request or trial cap reached")
            # Collect only lines actually returned before the first Edit
            # attempt. A combined Read+Edit batch cannot see its own results.
            markers = None if any(row["edits"] for row in requests) else evidence
            receipts.update(task.observed(work, turn.messages, failures, markers))
            result = super().run(turn, *args, **kwargs)
            names = [p.get("name") for p in result.parts]
            if trace_counts:
                print(
                    json.dumps(
                        dict(
                            step=len(requests) + 1,
                            read=[
                                task.target_class(work, p)
                                for p in result.parts
                                if p.get("name") == "Read"
                            ],
                            edit=[
                                task.target_class(work, p)
                                for p in result.parts
                                if p.get("name") == "Edit"
                            ],
                            repeats=turn.repeated_batches,
                            identical=turn.identical_rounds,
                            failed=turn.failed_rounds,
                            errors=turn.tool_errors,
                            before_edit=sorted(evidence),
                            failures=sorted(failures),
                            **{
                                k: result.stats.get(k, 0)
                                for k in ("input", "reused", "output", "seconds")
                            },
                        )
                    ),
                    flush=True,
                )
            requests.append(
                dict(
                    reads=names.count("Read"),
                    edits=names.count("Edit"),
                    truncated=int(result.finish == "length"),
                    **{
                        k: result.stats.get(k, 0)
                        for k in (
                            "input",
                            "reused",
                            "output",
                            "excerpts",
                            "compacted",
                            "ttft_s",
                            "seconds",
                            "cache_mib",
                            "peak_mib",
                        )
                    },
                )
            )
            return result

    with (
        device_lock(),
        tempfile.TemporaryDirectory() as local,
        patch.dict(os.environ, ATELIER_HOME=local),
        ThreadPoolExecutor(max_workers=1) as pool,
        timing_window() as system,
    ):
        app = Gateway(
            spec,
            plan,
            hw,
            record=False,
            idle=180,
            start_standby=standby,
            standby_after=2 if standby else 0,
            max_identical_rounds=max_identical_rounds,
            max_failed_rounds=max_failed_rounds,
            reserve_mib=reserve_mib,
        )
        ports = []
        worker = pool.submit(serve, app, 0, Observed, ports.append)

        def wait(state):
            deadline = time.monotonic() + 120
            while app.availability != state or not ports:
                if worker.done():
                    worker.result()
                    raise RuntimeError("Worker ended before the trial")
                if time.monotonic() > deadline:
                    raise TimeoutError("Server did not reach requested state")
                app.stopping.wait(0.03)

        try:
            for case in cases:
                wait("standby" if standby else "ready")
                if app.availability not in ("ready", "standby"):
                    raise RuntimeError("Wait for local memory to recover")
                active = "repair-" + case
                task = TASKS[case]
                requests.clear()
                receipts.clear()
                evidence.clear()
                failures.clear()
                before = app.monitor.total
                stops = app.monitor.info.get("repeat_refusals", 0)
                error_stops = app.monitor.info.get("failed_refusals", 0)
                with tempfile.TemporaryDirectory() as directory:
                    top = Path(directory).resolve()
                    for name in ("work", "config", "tmp"):
                        (top / name).mkdir(mode=0o700)
                    work = top / "work"
                    extras = task.stage(work, dependencies=dependencies)
                    port = ports[0]
                    env, args = claude_options(
                        path, top, f"http://127.0.0.1:{port}", alias, app.token, cap
                    )
                    env.update(
                        ANTHROPIC_CUSTOM_HEADERS=f"X-Atelier-Session: {active}",
                        CLAUDE_CODE_ATTRIBUTION_HEADER="0",
                        **claude_limits(context, cap),
                    )
                    args.extend(
                        [
                            "--tools",
                            "Read,Edit",
                            "--allowedTools",
                            "Read",
                            "Edit",
                            "-p",
                            task.prompt(work, test_line, full_read, reports[case] if reports else None),
                        ]
                    )
                    start = time.monotonic()
                    code, _, _ = invoke(path, top, port, env, args, timeout=480)
                    elapsed = time.monotonic() - start
                    result = task.score(work, extras)
                rows = [r for r in app.monitor.snapshot()["rows"] if r["id"] > before]
                if not rows or not requests:
                    raise RuntimeError("No completed local forward")
                refused = app.monitor.info.get("repeat_refusals", 0) - stops
                stopped = app.monitor.info.get("failed_refusals", 0) - error_stops
                item = dict(
                    model=alias,
                    case=case,
                    dependencies=dependencies,
                    test_line=test_line,
                    full_read=full_read,
                    failure_report=bool(reports),
                    bits=bits,
                    standby=standby,
                    excerpts_enabled=excerpts,
                    context=context,
                    cap=cap,
                    exit=code,
                    read_source="read_source" in receipts,
                    read_test="read_test" in receipts,
                    edited_source="edited_source" in receipts,
                    fault_returned="fault" in evidence,
                    assertion_returned="assertion" in evidence,
                    failure_kinds=sorted(failures),
                    max_identical_rounds=max_identical_rounds,
                    repeat_refusals=refused,
                    max_failed_rounds=max_failed_rounds,
                    failed_refusals=stopped,
                    max_failed_seen=max(r.get("failed_rounds", 0) for r in rows),
                    tiled_verify=tiled_verify,
                    reserve_mib=reserve_mib,
                    reserve_lost=sum(r.get("reserve_lost", 0) for r in rows),
                    prefill_checks=sum(r.get("prefill_checks", 0) for r in rows),
                    prefill_interval_s=max(r.get("prefill_interval_s", 0) for r in rows),
                    max_repeated_batches=max(r.get("repeated_batches", 0) for r in rows),
                    max_identical_seen=max(r.get("identical_rounds", 0) for r in rows),
                    complete=(
                        code == 0
                        and not refused
                        and not stopped
                        and all(r["status"] == 200 for r in rows)
                        and bool(result["reference"])
                        and receipts == {"read_source", "read_test", "edited_source"}
                        and not requests[-1]["truncated"]
                    ),
                    requests=len(requests),
                    wall_s=round(elapsed, 3),
                    first_wait_s=rows[0].get("wait_s"),
                    status_errors=sum(r["status"] != 200 for r in rows),
                    max_cache_mib=max(r["cache_mib"] for r in requests),
                    max_input=max(r["input"] for r in requests),
                    first_reused=requests[0]["reused"],
                    **{
                        k: round(sum(r[k] for r in requests), 4)
                        for k in (
                            "input",
                            "output",
                            "reused",
                            "compacted",
                            "excerpts",
                            "reads",
                            "edits",
                            "truncated",
                            "ttft_s",
                            "seconds",
                        )
                    },
                    **result,
                )
                assert not item["first_reused"]
                print(json.dumps(item), flush=True)
                if worker.done():
                    worker.result()
                    raise RuntimeError("Worker stopped early")
            if standby:
                wait("standby")
                if app.monitor.info["standby_active_mib"] >= 64:
                    raise RuntimeError("Unexpected live arrays after the last trial")
        finally:
            app.stopping.set()
            app.pending.set()
            worker.result(timeout=90)
            if ports:
                assert not session_path(ports[0]).exists()
    print(json.dumps(system), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", nargs="?", default="qwen4")
    p.add_argument("--cases", nargs="+", default=list(TASKS), choices=TASKS)
    p.add_argument(
        "--check-only", action="store_true", help="validate the trusted fixtures without a model or CLI"
    )
    p.add_argument("--context", type=int, default=16384)
    p.add_argument("--cap", type=int, default=768)
    p.add_argument("--kv-bits", type=int, choices=(4, 8, 16), default=16)
    p.add_argument("--compact-tools", action="store_true")
    p.add_argument(
        "--failure-report",
        action="store_true",
        help="Supply the failing assertion with the actual and expected numbers from the trusted test.",
    )
    p.add_argument("--standby", action="store_true")
    p.add_argument(
        "--full-read",
        action="store_true",
        help="Explicitly ask for complete reads of these two small files. Changes only this fixture request.",
    )
    p.add_argument(
        "--test-line",
        action="store_true",
        help="Add the line number of the failing assertion to the user request. No source locations or fix.",
    )
    p.add_argument(
        "--dependencies",
        action="store_true",
        help="Include package sources and test helpers alongside the two-file fixture. Verify all are untouched.",
    )
    p.add_argument("--max-identical-rounds", type=int, default=0)
    p.add_argument("--max-failed-rounds", type=int, default=0)
    p.add_argument("--tiled-verify", action="store_true")
    p.add_argument("--reserve-mib", type=int, default=0)
    p.add_argument(
        "--trace-counts",
        action="store_true",
        help="Print numeric turn counters and a closed set of file categories",
    )
    a = p.parse_args()
    if len(a.cases) != len(set(a.cases)):
        p.error("Use each case at most once per process")
    if a.failure_report and (a.full_read or a.test_line):
        p.error("--failure-report is a separate prompt, omit --test-line and --full-read")
    reports = check_references(a.cases)
    if a.check_only:
        print(json.dumps(dict(verified=a.cases)))
    else:
        exercise(
            a.model,
            a.cases,
            a.context,
            a.cap,
            standby=a.standby,
            excerpts=a.compact_tools,
            bits=a.kv_bits,
            max_identical_rounds=a.max_identical_rounds,
            max_failed_rounds=a.max_failed_rounds,
            tiled_verify=a.tiled_verify,
            reserve_mib=a.reserve_mib,
            trace_counts=a.trace_counts,
            dependencies=a.dependencies,
            test_line=a.test_line,
            full_read=a.full_read,
            reports=reports if a.failure_report else None,
        )
