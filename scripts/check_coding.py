"""A live, local coding check. Run against a dedicated Atelier port.

The client owns the tools. The server gets no file access or shell. The two
tiny repositories are created from scratch for every run. Only operator edits
on known integer comparisons can run in the test subprocess.
"""

from __future__ import annotations

import argparse
import ast
import copy
import http.client
import json
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from atelier_mlx.server import session_path


@dataclass(frozen=True)
class Task:
    request: str
    source: str
    tests: str
    holdout: str


TASKS = {
    "shipping": Task(
        "Shipping should be free at 5000 cents or more. Express still costs 300 extra. "
        "Fix the threshold bug in rules.py. Preserve all other behavior.",
        """def delivery(cents, express=False):
    if cents < 0:
        raise ValueError("negative total")
    base = 0 if cents > 5000 else 650
    return base + (300 if express else 0)
""",
        """from rules import delivery
assert delivery(4999) == 650
assert delivery(5000) == 0
assert delivery(5100, True) == 300
""",
        """from rules import delivery
for n in (0, 20, 4999, 5000, 5001, 9000):
    for express in (True, False):
        assert delivery(n, express) == (650 if n < 5000 else 0) + 300 * express
try:
    delivery(-1)
except ValueError:
    pass
else:
    raise AssertionError("negative total accepted")
""",
    ),
    "booking": Task(
        "Two nonempty room bookings may touch but must never overlap. "
        "Fix both boundary cases in rules.py. Preserve validation of bad intervals.",
        """def conflicts(a, b, c, d):
    if a >= b or c >= d:
        raise ValueError("empty interval")
    return a <= d and c <= b
""",
        """from rules import conflicts
assert conflicts(1, 4, 2, 6)
assert not conflicts(1, 4, 4, 6)
assert not conflicts(4, 6, 1, 4)
""",
        """from rules import conflicts
for a in range(7):
    for b in range(a+1, 9):
        for c in range(7):
            for d in range(c+1, 9):
                assert conflicts(a, b, c, d) == (max(a, c) < min(b, d))
for bad in ((1,1,2,4), (3,7,5,4)):
    try:
        conflicts(*bad)
    except ValueError:
        continue
    raise AssertionError("bad interval accepted")
""",
    ),
}


def materialize(root, task):
    (root / "rules.py").write_text(task.source)
    (root / "checks.py").write_text(task.tests)


def shape(source):
    if len(source) > 2048:
        raise ValueError("File too large")
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Compare):
            if not all(isinstance(op, (ast.Lt, ast.LtE, ast.Gt, ast.GtE)) for op in node.ops):
                raise ValueError("Expected integer comparisons")
            node.ops = [ast.Lt() for _ in node.ops]
    return ast.dump(tree)


def check(root, task, *, final=False, failure_hint="Review the boundary assertions in checks.py."):
    # Never import an arbitrary model patch. Copy only the validated AST into
    # a separate temporary directory containing our unmodified test code.
    try:
        source = (root / "rules.py").read_text()
        if shape(source) != shape(task.source):
            return "Only change comparison operators in the existing source."
        canonical = ast.unparse(ast.parse(source)) + "\n"
    except (ValueError, OSError, RecursionError, SyntaxError):
        return "Invalid source. Restore the original structure and change comparisons only."
    with tempfile.TemporaryDirectory() as d:
        code = task.tests + (task.holdout if final else "")
        # -I excludes the current directory, so replace the one known import.
        source = canonical + "\n".join(
            s for s in code.splitlines() if not s.startswith("from rules import ")
        )
        result = subprocess.run(
            [sys.executable, "-I", "-S", "-B", "-c", source],
            cwd=d,
            env={},
            timeout=4,
            capture_output=True,
            stdin=subprocess.DEVNULL,
        )
        if result.returncode:
            return "FAIL. " + failure_hint
    return "PASS"


def tool(name, help_text, **props):
    return dict(
        name=name,
        description=help_text,
        input_schema={
            "type": "object",
            "properties": {k: {"type": "string", "description": v} for k, v in props.items()},
            "required": list(props),
            "additionalProperties": False,
        },
    )


TOOLS = [
    tool("read_file", "Read one repository file.", path="rules.py or checks.py"),
    tool(
        "edit_file",
        "Replace exactly one occurrence in rules.py.",
        old="Exact substring",
        new="Replacement",
    ),
    tool("run_tests", "Run the regression checks on the current rules.py."),
]
INSTRUCTION = (
    "You are working in a tiny Python repository. Use the provided tools to read rules.py, "
    "edit only the faulty comparison operators, and run tests. Do not stop until tests pass. "
    "Then answer in one short sentence."
)


class Project:
    def __init__(self, root, task):
        self.task = task
        self.root = root
        materialize(root, task)
        self.events = []
        self.verified = False

    def perform(self, name, args):
        if name == "read_file" and args.get("path") in ("rules.py", "checks.py"):
            self.events.append("read")
            return (self.root / args["path"]).read_text()
        if name == "edit_file":
            old, new = args.get("old"), args.get("new")
            path = self.root / "rules.py"
            current = path.read_text()
            if (
                isinstance(old, str)
                and old
                and isinstance(new, str)
                and current.count(old) == 1
                and len(new) < 1024
            ):
                path.write_text(current.replace(old, new, 1))
                self.events.append("edit")
                self.verified = False
                return "Edited rules.py. Run tests."
        if name == "run_tests":
            outcome = check(self.root, self.task)
            self.events.append("pass" if outcome == "PASS" else "fail")
            self.verified = outcome == "PASS"
            return outcome
        self.events.append("invalid")
        return "Invalid tool arguments or replacement is not unique. Re-read the file."

    def passed(self):
        return (
            self.verified
            and "edit" in self.events
            and "read" in self.events[: self.events.index("edit")]
            and check(self.root, self.task, final=True) == "PASS"
        )


class Local:
    def __init__(self, port):
        self.port = port
        path = session_path(port)
        if path.is_symlink() or path.stat().st_mode & 0o077 or path.stat().st_uid != os.getuid():
            raise ValueError("Unsafe session")
        state = json.loads(path.read_text())
        if state["url"] != f"http://127.0.0.1:{port}":
            raise ValueError("Invalid local endpoint")
        os.kill(state["pid"], 0)
        self.model = state["model"]
        self.token = state["token"]

    def call(self, route, body=None, scope="probe"):
        h = {
            "Authorization": "Bearer " + self.token,
            "X-Atelier-Session": scope,
            "Content-Type": "application/json",
            "X-Atelier": "board",
        }
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=300)
        try:
            conn.request(
                "POST" if body is not None else "GET",
                route,
                body=json.dumps(body) if body is not None else None,
                headers=h,
            )
            r = conn.getresponse()
            data = json.loads(r.read())
            if r.status != 200:
                raise RuntimeError(f"{route} failed with HTTP {r.status}")
            return data
        finally:
            conn.close()

    def status(self):
        return self.call("/api/status")


def solve(client, name, limit=8, *, scope=None, cap=None):
    task = TASKS[name]
    with tempfile.TemporaryDirectory() as d:
        job = Project(Path(d), task)
        history = [dict(role="user", content=task.request)]
        snapshot = client.status()
        last = snapshot["total"]
        if cap is None:
            cap = min(512, snapshot["info"]["policy"]["output"])
        rows = []
        now = time.monotonic()
        ended = False
        stop = "turn_limit"
        for _ in range(limit):
            body = dict(
                model=client.model,
                temperature=0,
                top_p=1,
                max_tokens=cap,
                system=INSTRUCTION,
                tools=TOOLS,
                messages=history,
            )
            result = client.call("/v1/messages", body, scope or name)
            status = client.status()
            if status["total"] != last + 1 or status["rows"][-1]["id"] != last + 1:
                raise RuntimeError("Use a dedicated idle benchmark server")
            row = status["rows"][-1]
            last += 1
            rows.append(row)
            parts = result["content"]
            history.append(dict(role="assistant", content=copy.deepcopy(parts)))
            calls = [p for p in parts if p["type"] == "tool_use"]
            if not calls:
                stop = result["stop_reason"]
                ended = result["stop_reason"] == "end_turn" and any(
                    p.get("text", "").strip() for p in parts
                )
                break
            if len(calls) > 5:
                stop = "call_limit"
                break
            answers = [
                dict(type="tool_result", tool_use_id=p["id"], content=job.perform(p["name"], p["input"]))
                for p in calls
            ]
            history.append(dict(role="user", content=answers))
        seconds = round(time.monotonic() - now, 4)
        return dict(
            task=name,
            model=client.model,
            cap=cap,
            stop=stop,
            passed=bool(ended and job.passed()),
            events=job.events,
            elapsed=seconds,
            rows=rows,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--case", choices=list(TASKS) + ["both"], default="both")
    p.add_argument(
        "--cap", type=int, help="per-turn output positions (default: min(512, service limit))"
    )
    args = p.parse_args()
    local = Local(args.port)
    passed = True
    for task in TASKS if args.case == "both" else [args.case]:
        report = solve(local, task, cap=args.cap)
        print(json.dumps(report), flush=True)
        passed &= report["passed"]
    sys.exit(0 if passed else 1)
