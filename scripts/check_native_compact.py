"""Verify Claude Code's compaction behavior against a deterministic gateway.

Use a real installed CLI, its own Read tool and the local Qwen tokenizer.
A fixture emits scripted Read calls and summaries to isolate the CLI policy.
By default the fixture measures would-be overflows. Pass --enforce to
actually reject those requests. No model generation in either mode.
Use scripts/check_clients.py --coding for real model edits.
"""

from __future__ import annotations

import argparse
import json
import re
import tempfile
import threading
from pathlib import Path

from atelier_mlx.cache import common
from atelier_mlx.cli import claude_limits
from atelier_mlx.config import Hardware, Model, Policy, resolve
from atelier_mlx.context import ToolWindows
from atelier_mlx.engine import Completion
from atelier_mlx.protocol import ContextFull, qwen_tokens
from atelier_mlx.server import Gateway, serve

if __package__:
    from .check_clients import Echo, claude_options, executable, invoke
else:
    from check_clients import Echo, claude_options, executable, invoke

# A known marker lets us test that the client forwarded a summary downstream.
MARK = "ALBATROSS_17"
DECISION = "AURELIA_903"
DETAIL = "replica_port = 47293"
CONTEXT = 32768
OUTPUT = 4096
ROW = re.compile(r"Batch (\d+) entry (\d{5}) ends in a stable record\.")


class Coverage:
    """Track only independent row IDs observed in admitted model inputs."""

    def __init__(self, files, length):
        self.seen = [set() for _ in range(files)]
        self.length = length

    def observe(self, rendered):
        for f, line in ROW.findall(rendered):
            i, j = int(f), int(line)
            if 0 <= i < len(self.seen) and 0 <= j < self.length:
                self.seen[i].add(j)
        # These two values replace ordinary rows in the first file.
        if DETAIL in rendered:
            self.seen[0].add(72)
        if "DECISION: active project = " + DECISION in rendered:
            self.seen[0].add(190)

    def totals(self):
        return dict(
            tails_received=sum(self.length - 1 in x for x in self.seen),
            full_files=sum(len(x) == self.length for x in self.seen),
            unique_rows=sum(len(x) for x in self.seen),
            required_rows=self.length * len(self.seen),
        )


def exercise(
    tok,
    *,
    early,
    excerpts=False,
    focus=False,
    evidence=False,
    parts_count=8,
    enforce=False,
    rows_per_file=380,
    trim=False,
):
    path = executable("claude")
    notes = []
    refusals = []
    observed = set()
    coverage = Coverage(parts_count, rows_per_file)
    previous = []
    plan = Policy(
        CONTEXT, OUTPUT, 512, 1, 1, compact_tools=excerpts, keep_symbols=focus, trim_excerpts=trim
    )
    windows = ToolWindows()
    with tempfile.TemporaryDirectory() as folder:
        top = Path(folder).resolve()
        for name in ("config", "work", "tmp"):
            (top / name).mkdir(mode=0o700)
        targets = [top / "work" / f"part-{i}.txt" for i in range(parts_count)]
        for i, p in enumerate(targets):
            rows = [f"Batch {i} entry {j:05d} ends in a stable record.\n" for j in range(rows_per_file)]
            if evidence and i == 0:
                rows[72] = DETAIL + "\n"
                rows[190] = "DECISION: active project = " + DECISION + "\n"
            p.write_text("".join(rows))

        class Probe(Echo):
            def render(self, turn):
                def encode(messages):
                    return qwen_tokens(tok, messages, turn.tools, turn.mode)

                if excerpts:
                    return windows.plan(turn, plan, encode)
                return encode(turn.messages), {}, None

            def prepare(self, turn, count=False):
                return len(self.render(turn)[0])

            def run(self, turn, update, emit):
                nonlocal previous
                if len(notes) + len(refusals) >= 3 * parts_count or turn.scope != "fixture":
                    raise RuntimeError("Unexpected CLI conversation or scope")
                summary = (
                    turn.messages[-1]["role"] == "user"
                    and "summar" in turn.messages[-1]["content"].lower()
                    and any(m["role"] == "tool" for m in turn.messages)
                )
                offset = sum(not r["compact"] for r in notes)
                ids, metrics, cut = self.render(turn)
                n = len(ids)
                if enforce and n + turn.cap > plan.context:
                    refusals.append(dict(tokens=n, output=turn.cap, compact=summary))
                    raise ContextFull()
                if cut is not None and n + turn.cap <= plan.context:
                    windows.commit(turn.scope, cut)
                rendered = tok.decode(ids) if evidence or enforce else ""
                if enforce:
                    coverage.observe(rendered)
                seen = any(MARK in m["content"] for m in turn.messages)
                for m in turn.messages:
                    if m["role"] == "tool":
                        observed.update(
                            i for i in range(parts_count) if f"Batch {i} entry " in m["content"]
                        )
                reads = sum(
                    m["role"] == "tool" and "stable record" in m["content"] for m in turn.messages
                )
                notes.append(
                    dict(
                        tokens=n,
                        compact=summary,
                        retained=seen,
                        reads=reads,
                        excerpts=metrics.get("excerpts", 0),
                        changed=n - common(previous, ids),
                        advance=metrics.get("compacted", 0),
                        trim_saved=metrics.get("trim_saved", 0),
                        trimmed=metrics.get("trimmed_excerpts", 0),
                        decision=DECISION in rendered,
                        detail=DETAIL in rendered,
                    )
                )
                previous = ids
                update(phase="prefill", input=n)
                if not summary and offset < len(targets) and turn.tools:
                    parts = [
                        dict(
                            type="tool_use",
                            id=f"call_{offset}",
                            name="Read",
                            input=dict(file_path=str(targets[offset])),
                        )
                    ]
                else:
                    # An optimistic summary can copy a fact only while it is
                    # still visible in the *effective* model input.
                    facts = "".join(" " + s for s in (DECISION, DETAIL) if s in rendered)
                    answer = (
                        f"<summary>Continue the file inspection. Preserve job {MARK}. No edits.{facts}</summary>"
                        if summary
                        else "complete"
                    )
                    parts = [dict(type="text", text=answer)]
                    emit(answer)
                return Completion(parts, dict(input=n, output=32, phase="done", seconds=0.01), "stop")

        spec = Model("qwen27", Path("."), None, "qwen3", 4, 1, 262144, 4096, "fixture")
        app = Gateway(spec, plan, Hardware("fixture", 1, True), record=False)
        ports = []
        listener = threading.Thread(target=serve, args=(app, 0, Probe, ports.append), daemon=True)
        listener.start()
        try:
            for _ in range(250):
                if ports and app.monitor.state == "ready":
                    break
                threading.Event().wait(0.02)
            if not ports or app.monitor.state != "ready":
                raise RuntimeError("Local fixture startup failed")
            port = ports[0]
            env, args = claude_options(
                path, top, f"http://127.0.0.1:{port}", spec.alias, app.token, OUTPUT
            )
            env.update(
                ANTHROPIC_CUSTOM_HEADERS="X-Atelier-Session: fixture",
                CLAUDE_CODE_ATTRIBUTION_HEADER="0",
            )
            if early:
                env.update(claude_limits(CONTEXT, OUTPUT))
            args += [
                "--tools",
                "Read",
                "--allowedTools",
                "Read",
                "-p",
                "Read the eight parts here and answer complete."
                if not evidence
                else f"Read the {parts_count} files one at a time. Remember the project and replica port. Answer complete.",
            ]
            code, out, _ = invoke(path, top, port, env, args, timeout=max(60, 3 * parts_count))
            finished = not code and out.strip().lower() == b"complete"
            if not finished and not (enforce and notes):
                raise RuntimeError(f"CLI exited {code} without completing scripted reads")
        finally:
            app.stopping.set()
            listener.join(6)
    normal = [r for r in notes if not r["compact"]]
    verified = len(normal) == parts_count + 1 and observed == set(range(parts_count))
    if not verified and not enforce:
        raise ValueError("Missing read results")
    result = dict(
        early=early,
        verified_reads=len(observed),
        counts=[r["tokens"] for r in notes],
        cuts=len(notes) - len(normal),
        resumes=sum(r["retained"] for r in normal),
        peak=max(r["tokens"] for r in notes),
        fits=all(r["tokens"] + OUTPUT <= CONTEXT for r in notes),
    )
    if evidence:
        if len(notes) < 2 or not all(notes[1][key] for key in ("decision", "detail")):
            raise RuntimeError("Missing facts in first read")
        result.update(
            excerpts=excerpts,
            focus=focus,
            advances=sum(r["advance"] for r in notes),
            peak_excerpts=max(r["excerpts"] for r in notes),
            suffix=sum(r["changed"] for r in notes),
            overflows=sum(r["tokens"] + OUTPUT > CONTEXT for r in notes),
            decision=normal[-1]["decision"],
            detail=normal[-1]["detail"],
        )
    if enforce:
        if sum(r.get("context_full", 0) for r in app.monitor.rows) != len(refusals):
            raise RuntimeError("Refusal count does not match gateway")
        if any(r["status"] != 200 and not r.get("context_full") for r in app.monitor.rows):
            raise RuntimeError("Unexpected gateway status")
        widths = [r["tokens"] for r in refusals]
        coverage_stats = coverage.totals()
        result.update(
            rows_per_file=rows_per_file,
            trim=trim,
            trims=sum(r["trim_saved"] > 0 for r in notes),
            trim_saved=sum(r["trim_saved"] for r in notes),
            trimmed=max(r["trimmed"] for r in notes),
            server_rejections=refusals,
            peak_attempt=max([result["peak"], *widths]),
            fits=not refusals,
            overflows=len(refusals),
            exit_code=code,
            finished=finished,
            complete=finished and verified and coverage_stats["full_files"] == parts_count,
            **coverage_stats,
        )
    return result


def main():
    from mlx_lm.utils import load_tokenizer

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", nargs="?", default="qwen27")
    p.add_argument("--compare-tools", action="store_true")
    p.add_argument("--enforce", action="store_true", help="send actual HTTP context errors")
    p.add_argument("--rows", type=int, choices=(380, 720), default=380)
    p.add_argument("--parts", type=int, choices=(8, 16, 24, 64), default=8)
    args = p.parse_args()
    if (args.rows != 380 or args.parts > 24) and not args.enforce:
        p.error("changing --rows or reading 64 files requires --enforce")
    if args.parts != 8 and not args.compare_tools and not args.enforce:
        p.error("--parts requires --compare-tools")
    model = resolve(args.model)
    tok = load_tokenizer(model.path)
    if args.enforce:
        if args.compare_tools:
            p.error("--enforce runs its own controls")
        for early, focus, trim in (
            (False, False, False),
            (True, False, False),
            (False, True, False),
            (True, True, False),
            (False, True, True),
        ):
            print(
                json.dumps(
                    exercise(
                        tok,
                        early=early,
                        excerpts=focus,
                        focus=focus,
                        evidence=True,
                        parts_count=args.parts,
                        enforce=True,
                        rows_per_file=args.rows,
                        trim=trim,
                    )
                ),
                flush=True,
            )
        return
    if args.compare_tools:
        for early, excerpts, focus in (
            (False, False, False),
            (True, False, False),
            (True, True, False),
            (False, True, False),
            (False, True, True),
            (True, True, True),
        ):
            data = exercise(
                tok, early=early, excerpts=excerpts, focus=focus, evidence=True, parts_count=args.parts
            )
            print(json.dumps(data), flush=True)
        return
    control = exercise(tok, early=False)
    print(json.dumps(control), flush=True)
    tuned = exercise(tok, early=True)
    print(json.dumps(tuned), flush=True)
    if not tuned["cuts"] or not tuned["resumes"] or not tuned["fits"]:
        raise RuntimeError("Check this Claude Code version's local compaction settings")


if __name__ == "__main__":
    main()
