"""Verify Claude Code's compaction behavior against a deterministic gateway.

Use a real installed CLI, its own Read tool and the local Qwen tokenizer.
A fixture emits scripted Read calls and summaries to isolate the CLI policy.
The fixture intentionally measures would-be overflows, without running a
model. Use scripts/check_clients.py --coding for real model edits.
"""

from __future__ import annotations

import argparse
import json
import tempfile
import threading
from pathlib import Path

from atelier_mlx.cache import common
from atelier_mlx.cli import claude_limits
from atelier_mlx.config import Hardware, Model, Policy, resolve
from atelier_mlx.context import ToolWindows
from atelier_mlx.engine import Completion
from atelier_mlx.protocol import qwen_tokens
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


def exercise(tok, *, early, excerpts=False, focus=False, evidence=False, parts_count=8):
    path = executable("claude")
    notes = []
    observed = set()
    previous = []
    plan = Policy(CONTEXT, OUTPUT, 512, 1, 1, compact_tools=excerpts, keep_symbols=focus)
    windows = ToolWindows()
    with tempfile.TemporaryDirectory() as folder:
        top = Path(folder).resolve()
        for name in ("config", "work", "tmp"):
            (top / name).mkdir(mode=0o700)
        targets = [top / "work" / f"part-{i}.txt" for i in range(parts_count)]
        for i, p in enumerate(targets):
            rows = [f"Batch {i} entry {j:05d} ends in a stable record.\n" for j in range(380)]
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
                if len(notes) >= 3 * parts_count or turn.scope != "fixture":
                    raise RuntimeError("Unexpected CLI conversation or scope")
                summary = (
                    turn.messages[-1]["role"] == "user"
                    and "summar" in turn.messages[-1]["content"].lower()
                    and any(m["role"] == "tool" for m in turn.messages)
                )
                offset = sum(not r["compact"] for r in notes)
                ids, metrics, cut = self.render(turn)
                n = len(ids)
                if cut is not None and n + turn.cap <= plan.context:
                    windows.commit(turn.scope, cut)
                rendered = tok.decode(ids) if evidence else ""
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
            code, out, err = invoke(path, top, port, env, args, timeout=60)
            if code or out.strip().lower() != b"complete":
                raise RuntimeError("CLI did not complete scripted reads")
        finally:
            app.stopping.set()
            listener.join(6)
    normal = [r for r in notes if not r["compact"]]
    if len(normal) != parts_count + 1 or observed != set(range(parts_count)):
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
        if not all(notes[1][key] for key in ("decision", "detail")):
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
    return result


def main():
    from mlx_lm.utils import load_tokenizer

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", nargs="?", default="qwen27")
    p.add_argument("--compare-tools", action="store_true")
    p.add_argument("--parts", type=int, choices=(8, 16, 24), default=8)
    args = p.parse_args()
    if args.parts != 8 and not args.compare_tools:
        p.error("--parts requires --compare-tools")
    model = resolve(args.model)
    tok = load_tokenizer(model.path)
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
