"""Exercise the installed Codex CLI's native tool history and compaction.

Use real view_image calls to ten local UI-sized fixtures, the local Qwen
tokenizer and the processor's image expansion. The gateway intentionally
allows oversized inputs to expose overflows without evaluating model weights.
Tool requests, the handoff and the final answer are scripted. The test cannot
measure summary quality or model vision ability.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import tempfile
import threading
from pathlib import Path
from types import SimpleNamespace

from atelier_mlx.backends.pixels import Pixels
from atelier_mlx.config import Hardware, Model, Policy, load_json, resolve
from atelier_mlx.engine import Completion
from atelier_mlx.protocol import qwen_tokens
from atelier_mlx.server import Gateway, serve

if __package__:
    from .check_clients import Echo, codex_options, executable, invoke
else:
    from check_clients import Echo, codex_options, executable, invoke

CONTEXT, OUTPUT = 16384, 2048
COUNT = 10


def exercise(tok, pixels, *, early):
    from PIL import Image

    path = executable("codex")
    notes = []
    seen = set()
    resumes = 0
    last_mark = ""
    with tempfile.TemporaryDirectory() as folder:
        top = Path(folder).resolve()
        for name in ("config", "work", "tmp"):
            (top / name).mkdir(mode=0o700)
        targets = [top / "work" / f"image-{i}.png" for i in range(COUNT)]
        for i, target in enumerate(targets):
            Image.new("RGB", (1408, 896), (20 * i, 180, 74)).save(target)

        class Probe(Echo):
            def run(self, turn, update=lambda **kwargs: None, emit=lambda _: None):
                nonlocal last_mark, resumes
                if turn.scope == "startup":
                    return super().run(turn, update, emit)
                if len(notes) >= 24 or turn.scope != "fixture":
                    raise RuntimeError("Unexpected CLI conversation or cache scope")
                ids = qwen_tokens(tok, turn.messages, turn.tools, turn.mode)
                n = pixels.estimate(ids, turn.images)
                last = turn.messages[-1]
                summary = (
                    not turn.tools
                    and last["role"] == "user"
                    and any(word in last["content"].lower() for word in ("summar", "handoff"))
                )
                index = sum(not r["compact"] for r in notes)
                for image in turn.images:
                    with Image.open(io.BytesIO(base64.b64decode(image["data"], validate=True))) as im:
                        red, green, blue = im.convert("RGB").getpixel((1, 1))
                        if abs(green - 180) < 4 and abs(blue - 74) < 4:
                            seen.add(round(red / 20))
                if seen != set(range(index)):
                    raise RuntimeError("Missing or incorrect tool output")
                if not summary and last_mark:
                    if not any(last_mark in m["content"] for m in turn.messages):
                        raise RuntimeError("Codex did not forward the latest checkpoint")
                    resumes += 1
                    last_mark = ""
                notes.append(dict(compact=summary, tokens=n))
                update(phase="prefill", input=n)
                if summary:
                    last_mark = f"ALBATROSS_{index:03d}"
                    answer = "Resume the file inspection at checkpoint " + last_mark + "."
                elif index == COUNT:
                    answer = "complete"
                else:
                    if not any(t["function"]["name"] == "view_image" for t in turn.tools):
                        raise RuntimeError("This Codex version did not expose view_image")
                    answer = ""
                if answer:
                    emit(answer)
                    parts = [dict(type="text", text=answer)]
                else:
                    parts = [
                        dict(
                            type="tool_use",
                            id=f"read_{index}",
                            name="view_image",
                            input=dict(path=str(targets[index])),
                        )
                    ]
                return Completion(parts, dict(input=n, output=32, phase="done", seconds=0.01), "stop")

        spec = Model("qwen27", Path("."), None, "qwen3_5", 4, 1, 262144, 4096, "fixture")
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
            env, args = codex_options(
                path, top, port, spec.alias, app.token, "fixture", CONTEXT if early else 0, OUTPUT
            )
            args.append("Inspect image-0.png to image-9.png here with view_image and answer complete.")
            code, out, _ = invoke(path, top, port, env, args, timeout=60)
            if code or out.strip().lower() != b"complete" or len(seen) != COUNT:
                raise RuntimeError("Codex did not complete the scripted image reads")
        finally:
            app.stopping.set()
            listener.join(6)

    counts = [row["tokens"] for row in notes]
    return dict(
        early=early,
        verified_reads=len(seen),
        counts=counts,
        cuts=sum(r["compact"] for r in notes),
        resumes=resumes,
        peak=max(counts),
        fits=max(counts) + OUTPUT <= CONTEXT,
    )


def main():
    from mlx_lm.utils import load_tokenizer

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", nargs="?", default="qwen27")
    model = resolve(p.parse_args().model)
    if not model.vision:
        p.error("A registered local vision checkpoint is required")
    config = load_json(model.path / "config.json")
    tok = load_tokenizer(model.path)
    pixels = Pixels(
        SimpleNamespace(config=SimpleNamespace(image_token_id=config["image_token_id"])), model.path
    )
    print(json.dumps(exercise(tok, pixels, early=False)), flush=True)
    tuned = exercise(tok, pixels, early=True)
    print(json.dumps(tuned), flush=True)
    if tuned["cuts"] < 2 or tuned["resumes"] != tuned["cuts"] or not tuned["fits"]:
        raise RuntimeError("Check this Codex version's context and auto-compaction settings")


if __name__ == "__main__":
    main()
