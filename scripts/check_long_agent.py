"""Live local coding across short contexts, with optional client restarts.

A client-driven integration test, not a benchmark of general coding ability.
Atelier receives plain Messages requests. The model must inspect the release
policy, read and edit each target and call tests. Only validated comparison
changes run in an isolated Python interpreter. No external services or files.
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path

from atelier_mlx.handoff import Handoff, ReadReceipts, WindowBudget

if __package__:
    from .check_coding import TASKS, Local, Task, check, tool
else:
    from check_coding import TASKS, Local, Task, check, tool

RULES = """service   | approved contract
shipping  | Fee waived starting at 5000 cents inclusive. Express add-on unchanged.
booking   | Two non-empty intervals that touch do not overlap. Strictly positive overlap only.
quota     | A batch may fill the last free slot exactly. Keep invalid inputs rejected.
renewal   | The old agreement remains valid on the final day itself. Expire it the next day.
"""
CASES = {
    **TASKS,
    "quota": Task(
        "Fix the batch size limit.",
        """def allowed(free, size):
    if free < 0 or size < 1:
        raise ValueError("bad inputs")
    return size < free
""",
        "assert allowed(2, 2)\nassert not allowed(1, 2)\n",
        """for f in range(12):
    for n in range(1, 15):
        assert allowed(f,n) == (n <= f)
for pair in ((-1,2), (4,0)):
    try:
        allowed(*pair)
    except ValueError:
        continue
    raise AssertionError("invalid input accepted")
""",
    ),
    "renewal": Task(
        "Fix expiration at the date boundary.",
        """def expired(today, end_day):
    if today < 0 or end_day < 0:
        raise ValueError("invalid date")
    return today >= end_day
""",
        "assert not expired(2, 2)\nassert expired(3, 2)\n",
        """for n in range(23):
    for end in range(23):
        assert expired(n, end) == (n > end)
for pair in ((-1,2), (0,-1)):
    try:
        expired(*pair)
    except ValueError:
        continue
    raise AssertionError("invalid input accepted")
""",
    ),
}
GOAL = (
    "Update this release one Python file at a time. The only source of truth is release.txt. "
    "Read it and the current file before changing anything in each phase. "
    "Edit only comparison operators in the requested file. Do not touch the release contract "
    "or other files. Keep input validation. Run tests after editing. "
    "When tests pass reply briefly and wait."
)
SYSTEM = "You are a coding agent. Use the available tools. Do not guess the policy."
TOOLS = [
    tool("read_file", "Read one project file.", path="Filename, including extension"),
    tool(
        "edit_file",
        "Replace one unique substring of the current Python file.",
        path="Filename",
        old="Exact existing text",
        new="Replacement",
    ),
    tool("run_tests", "Run regression tests on the current file."),
]


class Release:
    def __init__(self, root):
        self.root = root
        self.scope = "release"
        self.events = []
        self.targets = {name + ".py": task for name, task in CASES.items()}
        self.paths = {"release.txt", *self.targets}
        self.memory = Handoff(self.scope, GOAL)
        (root / "release.txt").write_text(RULES)
        for path, task in self.targets.items():
            (root / path).write_text(task.source)
        self.reconcile()

    def reconcile(self):
        # Only re-open the client's fixed path allowlist, never persisted paths.
        for name in self.paths:
            self.memory.observe(name, (self.root / name).read_bytes())

    def restart(self):
        store = self.root / ".checkpoints"
        self.memory.write(store)
        self.memory = Handoff.restore(store, self.scope, GOAL)
        self.reconcile()

    def start(self, target, *, verify_reads=False):
        self.focus = target
        self.events = []
        self.reads = ReadReceipts(("release.txt", target)) if verify_reads else None
        self.awaiting = {}
        return f"Apply the approved {target[:-3]} rule to {target} now."

    def delivered(self):
        if self.reads:
            for path, data in self.awaiting.items():
                self.reads.delivered(path, data)
        self.awaiting.clear()

    def test(self, path, *, final=False):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "rules.py").write_bytes((self.root / path).read_bytes())
            return check(
                Path(tmp),
                self.targets[path],
                final=final,
                failure_hint=f"Check {path} against the rule in release.txt.",
            )

    def perform(self, name, args):
        path = args.get("path")
        if name == "read_file" and isinstance(path, str) and path in self.paths:
            self.events.append(
                "policy" if path == "release.txt" else ("source" if path == self.focus else "other")
            )
            data = (self.root / path).read_bytes()
            if self.reads and path in self.reads.paths:
                self.awaiting[path] = data
            return data.decode()
        if name == "edit_file" and path == self.focus:
            if self.reads:
                # This fixture owns its temp directory exclusively. A real
                # editor would compare and write under its workspace lock.
                current = {p: (self.root / p).read_bytes() for p in self.reads.paths}
                missing = self.reads.missing(current)
                if missing:
                    self.events.append("blocked")
                    return (
                        f"No change made to {path}. Call read_file on each missing input first: "
                        + ", ".join(missing)
                        + ". Then submit the edit against the unchanged file."
                    )
            old, new = args.get("old"), args.get("new")
            source = (self.root / path).read_text()
            if (
                isinstance(old, str)
                and isinstance(new, str)
                and old
                and old != new
                and source.count(old) == 1
                and len(new) < 1024
            ):
                data = source.replace(old, new, 1).encode()
                if len(data) <= 2048:
                    (self.root / path).write_bytes(data)
                    self.memory.observe(path, data, edited=True)
                    self.events.append("edit")
                    return "File updated."
            self.events.append("invalid")
            if isinstance(old, str) and old and source.count(old) != 1:
                return (
                    f"No change made to {path}. The old text matched {source.count(old)} times. "
                    "Use read_file to copy a unique, exact substring, including whitespace."
                )
            return f"No change made to {path}. Use a nonempty old substring and a short replacement."
        if name == "run_tests":
            result = self.test(self.focus)
            self.events.append("pass" if result == "PASS" else "fail")
            self.memory.tested(self.focus, result == "PASS")
            return result
        self.events.append("invalid")
        return "Invalid request. Check filename and exact source."

    def result(self, call):
        content = self.perform(call["name"], call["input"])
        return dict(
            type="tool_result",
            tool_use_id=call["id"],
            content=content,
            is_error=self.events[-1] in ("blocked", "invalid"),
        )

    def passed(self):
        if "edit" not in self.events:
            return False
        before = self.events[: self.events.index("edit")]
        last = len(self.events) - self.events[::-1].index("edit")
        return (
            "policy" in before
            and "source" in before
            and "pass" in self.events[last:]
            and self.memory.verified(self.focus)
            and self.test(self.focus, final=True) == "PASS"
        )

    def outstanding(self):
        """Only report visible, verified client facts. No holdout in the loop."""
        if self.focus in self.memory.checks and not self.memory.checks[self.focus]:
            return (
                f"The last run_tests for {self.focus} failed. The task is not complete. "
                "Check the current code against the release rule, correct it and run_tests again."
            )
        if "edit" in self.events and not self.memory.verified(self.focus):
            return (
                f"No test pass is recorded for the current {self.focus}. Run the tests before finishing."
            )
        return None


def trial(
    client,
    *,
    phases=4,
    restart=True,
    cut=True,
    adaptive=False,
    emit=None,
    max_turns=8,
    cap=384,
    focused=False,
    verify_reads=False,
    single_request=False,
    reverse=False,
    follow_up=False,
):
    """Explicit task boundaries, no automatic insertion of text by the server."""
    if not 1 <= phases <= len(CASES):
        raise ValueError("Invalid phase count")
    with tempfile.TemporaryDirectory() as tmp:
        project = Release(Path(tmp))
        status = client.status()
        policy = status["info"]["policy"]
        window = WindowBudget(policy["context"], cap)
        limit = window.input_limit
        if cap > policy["output"]:
            raise ValueError("Use a larger context or output cap")
        total = status["total"]
        history = [dict(role="user", content=GOAL)]
        reports = []
        scope = "release-0"
        targets = list(project.targets)[:phases]
        if reverse:
            targets.reverse()
        for i, target in enumerate(targets):
            start = time.monotonic()
            task = project.start(target, verify_reads=verify_reads)
            start_over = bool(i and cut and restart and i == phases // 2)
            if start_over:
                project.restart()
                scope = "release-1"
            options = dict(
                model=client.model, system=SYSTEM, tools=TOOLS, max_tokens=cap, temperature=0, top_p=1
            )

            forecast = window.reserve
            probes = 0
            pending = None
            measured = None

            def size(messages, scope=scope, options=options, forecast=forecast):
                nonlocal probes, pending, measured
                # begin() already counted its returned list. Only reuse the
                # result until this exact list goes out on the wire.
                if pending is messages:
                    return measured
                response = client.call(
                    "/v1/messages/count_tokens",
                    dict(
                        options,
                        messages=messages,
                        atelier_preflight=True,
                        atelier_next_tokens=forecast,
                    ),
                    scope,
                )
                n, budget = response["input_tokens"], response["atelier"]
                if budget["fits"] != (n <= limit) or (
                    (budget["action"] != "continue") != window.rotate(n)
                ):
                    raise RuntimeError("Client and server disagree about the input budget")
                probes += 1
                pending, measured = messages, n
                return n

            candidate = history + [dict(role="user", content=task)]
            inspect = ("release.txt", target) if focused else ()
            # Never send forgotten history after a cold restoration.
            if cut and i and (start_over or not adaptive or window.rotate(size(candidate))):
                history = project.memory.begin(
                    task, count=size, budget=limit, inspect=inspect, single_request=single_request
                )
            else:
                history = candidate
            del candidate
            rows = []
            stop = "turn_limit"
            rescues = 0
            followups = 0
            for _ in range(max_turns):
                n = size(history)
                if n > limit and cut and adaptive and rows and rescues < 2:
                    try:
                        history = project.memory.begin(
                            task,
                            count=size,
                            budget=limit,
                            last_exchange=history[-2:],
                            inspect=inspect,
                            single_request=single_request,
                        )
                    except ValueError:
                        stop = "protected_group_too_large"
                        break
                    rescues += 1
                    if project.reads:
                        # Only the last complete pair was carried forward.
                        project.reads = ReadReceipts(project.reads.paths)
                    n = size(history)
                if n > limit:
                    stop = "window"
                    break
                pending = None
                reply = client.call("/v1/messages", dict(options, messages=history), scope)
                status = client.status()
                row = status["rows"][-1]
                total += 1
                if row["input"] != n or status["total"] != total or row["id"] != total:
                    raise RuntimeError("Count mismatch or another client used the dedicated port")
                rows.append(row)
                if reply["stop_reason"] == "max_tokens":
                    stop = "output_limit"
                    break
                parts = reply["content"]
                # Calls issued together have not seen one another's results.
                project.delivered()
                history.append(dict(role="assistant", content=parts))
                calls = [p for p in parts if p["type"] == "tool_use"]
                if not calls:
                    stop = "done" if any(p.get("text", "").strip() for p in parts) else "empty"
                    # The example client may make one more request within the
                    # original turn limit. Never dispatch on a length stop or
                    # malformed tool output. A follow-up never executes tools.
                    if (
                        follow_up
                        and not followups
                        and len(rows) < max_turns
                        and stop == "done"
                        and not row.get("tool_rejected")
                        and (note := project.outstanding())
                    ):
                        continued = history + [dict(role="user", content=note)]
                        if size(continued) <= limit:
                            history = continued
                            followups += 1
                            stop = "turn_limit"
                            continue
                    break
                if len(calls) > 6:
                    stop = "call_limit"
                    break
                results = [project.result(p) for p in calls]
                history.append(dict(role="user", content=results))
            checks_passed = project.passed()
            passed = stop == "done" and checks_passed
            if passed and rows:
                window.observe(rows[0]["input"], max(r["input"] for r in rows))
            info = dict(
                phase=i + 1,
                target=target,
                single_request=single_request,
                reverse=reverse,
                followups=followups,
                checks_passed=checks_passed,
                focused=focused,
                verify_reads=verify_reads,
                passed=passed,
                cuts=project.memory.cuts,
                restored=start_over,
                forecast=forecast,
                probes=probes,
                rescues=rescues,
                events=project.events,
                stop=stop,
                elapsed=round(time.monotonic() - start, 4),
                rows=rows,
            )
            reports.append(info)
            if emit:
                emit(info)
            if not passed:
                break
        success = (
            len(reports) == phases
            and all(r["passed"] for r in reports)
            and (project.root / "release.txt").read_text() == RULES
            and all(project.test(path, final=True) == "PASS" for path in targets)
        )
        return dict(success=success, phases=len(reports), cuts=project.memory.cuts)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--phases", type=int, choices=range(1, 5), default=4)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--no-handoff", action="store_true")
    group.add_argument("--adaptive", action="store_true", help="use recent tool growth to choose cuts")
    p.add_argument("--max-tokens", type=int, default=384)
    p.add_argument("--no-restart", action="store_true")
    p.add_argument("--reverse", action="store_true", help="Reverse the selected phases")
    p.add_argument(
        "--follow-up",
        action="store_true",
        help="Allow one reminder per phase after an unverified early finish, within the same request limit",
    )
    p.add_argument(
        "--single-request",
        action="store_true",
        help="Put the client checkpoint between the contract and task in one user turn",
    )
    p.add_argument("--verify-reads", action="store_true", help="reject edits on unseen or stale inputs")
    p.add_argument(
        "--focused", action="store_true", help="list the current phase's required files at handoff"
    )
    a = p.parse_args()
    if a.no_handoff and a.single_request:
        p.error("Select a handoff mode before changing the request layout")
    result = trial(
        Local(a.port),
        phases=a.phases,
        restart=not a.no_restart,
        single_request=a.single_request,
        reverse=a.reverse,
        follow_up=a.follow_up,
        cut=not a.no_handoff,
        adaptive=a.adaptive,
        focused=a.focused,
        verify_reads=a.verify_reads,
        cap=a.max_tokens,
        emit=lambda r: print(json.dumps(r), flush=True),
    )
    print(json.dumps(result))
    return int(not result["success"])


if __name__ == "__main__":
    raise SystemExit(main())
