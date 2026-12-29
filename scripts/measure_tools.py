"""Compare MTP, DFlash 2 and single-step decoding on the same local target.

Two drafter aliases must refer to one *identical path*. No downloads, no
model replies on disk. Warm runs rewind to the same prompt minus one token.
A desired action is a diagnostic, not an assertion the model did the task.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace

from atelier_mlx.config import Hardware, policy, require_runtime, resolve
from atelier_mlx.engine import Engine
from atelier_mlx.protocol import MESSAGE, parse
from atelier_mlx.startup import loaded_engine
from atelier_mlx.telemetry import device_lock, sample, sanitize, timing_window

if __package__:
    from .check_coding import INSTRUCTION, TASKS, TOOLS
else:
    from check_coding import INSTRUCTION, TASKS, TOOLS


def prompts():
    def example(key):
        task = TASKS[key]
        read = dict(type="tool_use", id="a", name="read_file", input=dict(path="rules.py"))
        result = dict(type="tool_result", tool_use_id="a", content=task.source)
        return dict(
            system=INSTRUCTION,
            tools=TOOLS,
            messages=[
                dict(role="user", content=task.request),
                dict(role="assistant", content=[read]),
                dict(role="user", content=[result]),
            ],
        )

    shipping = example("shipping")
    first = dict(shipping, messages=shipping["messages"][:1])
    return {"read": first, "ship": shipping, "book": example("booking")}


def verify_pair(ref, other):
    if (
        not ref.draft
        or not other.draft
        or ref.draft_kind != "mtp"
        or other.draft_kind != "dflash"
        or ref.path.resolve() != other.path.resolve()
    ):
        raise ValueError("Expected MTP then DFlash 2 aliases of the same target directory")


def compare(engine, ref, laps):
    import mlx.core as mx
    from mlx_vlm.speculative.drafters import load_drafter, validate_drafter_compatibility

    inputs, refs = prompts(), {}
    modes = ["base1", "mtp2", "mtp3", "df5", "df8"]
    original, plan = engine.backend.draft, engine.policy
    start = sample()
    if start["pressure"] != 1 or "swap_mib" not in start:
        raise RuntimeError("Cannot establish a stable baseline")
    mtp, kind = load_drafter(str(ref.draft))
    if kind != "mtp":
        raise ValueError("Expected Qwen MTP head")
    mtp.eval()
    validate_drafter_compatibility(engine.backend.model, mtp, kind)
    mx.eval(mtp.parameters())
    results = []

    def run(name, mode, lap):
        use_df = mode.startswith("df")
        engine.backend.draft_kind = "dflash" if use_df else "mtp"
        engine.backend.draft = original if use_df else mtp
        engine.policy = replace(plan, block=int(mode[-1]))
        cap = 10 if lap < 0 else 192
        if lap <= 0:
            engine.reset()
        payload = dict(**inputs[name], temperature=0, top_p=1, seed=8482, max_tokens=cap)
        turn = parse(MESSAGE, payload, engine.spec, engine.policy)
        answer = engine.run(turn, keep_tokens=True)
        reference = refs.setdefault((name, cap), answer.token_ids)
        counts = sanitize(answer.stats)
        calls = [part for part in answer.parts if part["type"] == "tool_use"]
        wanted = "read_file" if name == "read" else "edit_file"
        good = len(calls) == 1 and calls[0]["name"] == wanted
        item = dict(
            task=name, which=mode, lap=lap, same=answer.token_ids == reference, good=good, **counts
        )
        print(json.dumps(item), flush=True)
        if lap > 0:
            results.append(item)
        now = sample()
        if now["pressure"] != 1 or "swap_mib" not in now or now["swap_mib"] - start["swap_mib"] > 256:
            raise RuntimeError("Stopped to protect other local workloads")

    try:
        for mode in modes:
            run("read", mode, -1)
        for i, name in enumerate(inputs):
            run(name, "base1", 0)
            order = modes[i:] + modes[:i]
            for lap in range(1, laps + 1):
                for mode in order if lap % 2 else reversed(order):
                    run(name, mode, lap)
    finally:
        engine.backend.draft, engine.backend.draft_kind = original, "dflash"
        engine.policy = plan
        engine.reset()
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mtp", nargs="?", default="qwen27")
    p.add_argument("df", nargs="?", default="qwen27-dflash2")
    p.add_argument("--laps", type=int, choices=(2, 4, 6), default=2)
    args = p.parse_args()
    hw = Hardware.detect()
    ref, other = resolve(args.mtp), resolve(args.df)
    verify_pair(ref, other)
    require_runtime(other, hw)
    plan = policy(other, hw, 4096, 384)
    with device_lock(), loaded_engine(other, plan, Engine) as engine, timing_window() as status:
        rows = compare(engine, ref, args.laps)
    parity = all(r["same"] and r["reused"] == r["input"] - 1 for r in rows)
    print(json.dumps(dict(matched=parity, count=len(rows), **status)))
    if not parity or status["timing_unstable"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
