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

from atelier_mlx.cli import claude_limits
from atelier_mlx.config import Hardware, Model, Policy, resolve
from atelier_mlx.engine import Completion
from atelier_mlx.protocol import qwen_tokens
from atelier_mlx.server import Gateway, serve

if __package__:
    from .check_clients import Echo, claude_options, executable, invoke
else:
    from check_clients import Echo, claude_options, executable, invoke

# A known marker lets us test that the client forwarded a summary downstream.
MARK = "ALBATROSS_17"
CONTEXT = 32768
OUTPUT = 4096


def exercise(tok, *, early):
    path = executable("claude")
    notes = []
    observed = set()
    with tempfile.TemporaryDirectory() as folder:
        top = Path(folder).resolve()
        for name in ("config", "work", "tmp"):
            (top / name).mkdir(mode=0o700)
        targets = [top / "work" / f"part-{i}.txt" for i in range(8)]
        for i, p in enumerate(targets):
            p.write_text(
                "".join(f"Batch {i} entry {j:05d} ends in a stable record.\n" for j in range(380))
            )

        class Probe(Echo):
            def prepare(self, turn, count=False):
                return len(qwen_tokens(tok, turn.messages, turn.tools, turn.mode))

            def run(self, turn, update, emit):
                if len(notes) >= 24 or turn.scope != "fixture":
                    raise RuntimeError("Unexpected CLI conversation or scope")
                summary = (
                    turn.messages[-1]["role"] == "user"
                    and "summar" in turn.messages[-1]["content"].lower()
                    and any(m["role"] == "tool" for m in turn.messages)
                )
                offset = sum(not r["compact"] for r in notes)
                n = self.prepare(turn)
                seen = any(MARK in m["content"] for m in turn.messages)
                for m in turn.messages:
                    if m["role"] == "tool":
                        observed.update(i for i in range(8) if f"Batch {i} entry " in m["content"])
                reads = sum(
                    m["role"] == "tool" and "stable record" in m["content"] for m in turn.messages
                )
                notes.append(dict(tokens=n, compact=summary, retained=seen, reads=reads))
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
                    answer = (
                        f"<summary>Continue the file inspection. Preserve job {MARK}. No edits.</summary>"
                        if summary
                        else "complete"
                    )
                    parts = [dict(type="text", text=answer)]
                    emit(answer)
                return Completion(parts, dict(input=n, output=32, phase="done", seconds=0.01), "stop")

        spec = Model("qwen27", Path("."), None, "qwen3", 4, 1, 262144, 4096, "fixture")
        app = Gateway(
            spec, Policy(CONTEXT, OUTPUT, 512, 1, 1), Hardware("fixture", 1, True), record=False
        )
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
                "Read the eight parts here and answer complete.",
            ]
            code, out, err = invoke(path, top, port, env, args, timeout=60)
            if code or out.strip().lower() != b"complete":
                raise RuntimeError("CLI did not complete scripted reads")
        finally:
            app.stopping.set()
            listener.join(6)
    normal = [r for r in notes if not r["compact"]]
    if len(normal) != 9 or observed != set(range(8)):
        raise ValueError("Missing read results")
    return dict(
        early=early,
        verified_reads=len(observed),
        counts=[r["tokens"] for r in notes],
        cuts=len(notes) - len(normal),
        resumes=sum(r["retained"] for r in normal),
        peak=max(r["tokens"] for r in notes),
        fits=all(r["tokens"] + OUTPUT <= CONTEXT for r in notes),
    )


def main():
    from mlx_lm.utils import load_tokenizer

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", nargs="?", default="qwen27")
    model = resolve(p.parse_args().model)
    tok = load_tokenizer(model.path)
    control = exercise(tok, early=False)
    print(json.dumps(control), flush=True)
    tuned = exercise(tok, early=True)
    print(json.dumps(tuned), flush=True)
    if not tuned["cuts"] or not tuned["resumes"] or not tuned["fits"]:
        raise RuntimeError("Check this Claude Code version's local compaction settings")


if __name__ == "__main__":
    main()
