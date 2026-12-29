"""CPU-only replay of a long client session using the installed model's real tokenizer.

No model or tool generation. Parallel responses, contract retention and validation
invalidation are checked on every phase. This measures context fit, not task quality.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from dataclasses import replace
from pathlib import Path

from atelier_mlx.cache import common
from atelier_mlx.config import Policy, resolve
from atelier_mlx.context import ToolWindows, preview_budget
from atelier_mlx.encoding import TextSpans, supports
from atelier_mlx.handoff import Handoff, WindowBudget
from atelier_mlx.protocol import COUNT, parse, qwen_tokens

if __package__:
    from .check_context import INSPECT
else:
    from check_context import INSPECT

CONTRACT = (
    "Keep the API compatible. Avoid publishing anything. Use the local fixtures. "
    "Recheck validation reports after a file changes. Do not run any previous command twice."
)
MODES = ("full", "excerpts", "handoff", "combined")
SHAPES = ("normal", "burst", "slim", "mixed")


def tools(step, shape="normal"):
    calls, results = [], []
    for j in range(2):
        tag = f"build_{step}_{j}"
        calls.append(dict(type="tool_use", name="inspect_step", id=tag, input={"step": tag}))
        records = [
            f"step {step} lane {j} file activity_{k:03d}.py line {k + 1} checked against fixture {k % 5}"
            for k in range(12 + (step * 11 + j * 7) % 27)
        ]
        records.insert(len(records) // 2, f"Check {tag} passed. No changes required.")
        text = "\n".join(records)
        if shape == "burst" and step % 11 == 0:
            text *= 3
        elif shape != "normal":
            width = {
                "slim": 518 + (step * 13) % 420,
                "burst": 510 + j * 105,
                "mixed": 310 + ((step * 31 + j * 13) ** 2 % 1723),
            }[shape]
            # Keep the known marker even in a deliberately short tool result.
            pos = max(text.index("Check build_") - width // 2, 0)
            text = text[pos : pos + width]
        results.append(dict(type="tool_result", tool_use_id=tag, content=text))
    return [dict(role="assistant", content=calls), dict(role="user", content=list(reversed(results)))]


def restart(folder, memory, files, drift):
    memory.write(folder)
    work = Handoff.restore(folder, "build", CONTRACT)
    if work.verified("fixture"):
        raise ValueError("Unreconciled test state")
    if drift:
        files["config.py"] += b"# updated by another process\n"
    for path, data in files.items():
        work.observe(path, data)
    if work.verified("fixture") == drift:
        raise ValueError("Stale or lost checks after restoration")
    return work


def replay(spec, tok, plan, mode, phases, restart_every=16, *, shape="normal", eager=False):
    if mode not in MODES or shape not in SHAPES or phases < 1 or restart_every < 0:
        raise ValueError("Invalid replay configuration")
    excerpts = mode in {"excerpts", "combined"}
    rotate = mode in {"handoff", "combined"}
    plan = replace(plan, compact_tools=excerpts)
    memory = Handoff("build", CONTRACT)
    files = {"config.py": b"LIMIT = 9\n"}
    memory.observe("config.py", files["config.py"])
    window = WindowBudget(plan.context, plan.output)
    windows = ToolWindows(eager=eager)
    bank = TextSpans(tok, plan.context) if supports(tok) else None
    counts = dict(phases=0, peak=0, rounds=0, excerpts=0, restarts=0, invalidated=0, rescues=0)
    history = [dict(role="user", content=CONTRACT)]
    previous = []
    counts.update(input_positions=0, changed_suffix=0, deferred=0, saved=0, rewritten=0)

    def measure(messages):
        if messages[0] != {"role": "user", "content": CONTRACT}:
            raise RuntimeError("Contract was not retained verbatim")
        body = dict(
            messages=messages,
            tools=[INSPECT],
            max_tokens=plan.output,
            atelier_preflight=True,
            atelier_next_tokens=window.reserve,
        )
        turn = parse(COUNT, body, spec, plan)
        enc = bank.prepare("local") if bank else None

        def encode(sequence):
            if sequence[0]["content"] != CONTRACT:
                raise RuntimeError("The rendered draft lost the contract")
            if turn.messages[-1]["role"] == "tool" and sequence[-2:] != turn.messages[-2:]:
                raise RuntimeError("The newest results were shortened")
            return qwen_tokens(tok, sequence, turn.tools, turn.mode, encoding=enc)

        if excerpts:
            ids, stats, cut = windows.plan(turn, plan, encode)
        else:
            ids, stats, cut = encode(turn.messages), {}, None
        n = len(ids)
        budget = preview_budget(turn, n, plan, spec, stats=stats)
        if excerpts:
            edit = budget["tool_window"]
            assert n == edit["unchanged_prefix"] + edit["changed_suffix"]
            assert edit["advances"] == bool(edit["saved_tokens"])
        if (budget["action"] != "continue") != window.rotate(n):
            raise RuntimeError("Growth forecast mismatch")
        return n, budget, enc, ids, stats, cut, turn

    def admit(probe):
        nonlocal previous
        n, budget, enc, ids, stats, cut, _ = probe
        if not budget["fits"]:
            return False
        if enc:
            enc.commit(ids, {})
        windows.commit("local", cut)
        counts["peak"] = max(counts["peak"], n)
        counts["excerpts"] += stats.get("compacted", 0)
        counts["saved"] += stats.get("saved_tokens", 0)
        counts["deferred"] += stats.get("cut_deferred", 0)
        counts["rewritten"] += stats.get("cut_suffix", 0)
        counts["rounds"] += 1
        # This is an input-only edit distance. It ignores decoded tokens,
        # GDN checkpoint spacing, alternate branches and physical reuse.
        counts["input_positions"] += n
        counts["changed_suffix"] += n - min(n - 1, common(previous, ids))
        previous = ids
        return True

    with tempfile.TemporaryDirectory() as temp:
        for i in range(phases):
            resume = rotate and i and restart_every and i % restart_every == 0
            if resume:
                drift = i % (restart_every * 2) == 0
                memory = restart(Path(temp), memory, files, drift)
                counts["restarts"] += 1
                counts["invalidated"] += int(drift)
                if bank:
                    bank.clear()
                windows.clear()
                previous = []
            task = f"Check both reports from build {i} and note whether the fixture passed."
            if resume:
                history = memory.begin(task)
                first = measure(history)
            else:
                history.append(dict(role="user", content=task))
                first = measure(history)
                if rotate and i and window.rotate(first[0]):
                    history = memory.begin(task)
                    first = measure(history)
            if not admit(first):
                break
            recent = tools(i, shape)
            history.extend(recent)
            last = measure(history)
            if not last[1]["fits"] and rotate:
                # The bucket forecast may be too small. Never execute again.
                history = memory.begin(task, last_exchange=recent)
                last = measure(history)
                counts["rescues"] += 1
            if not admit(last):
                break
            for index, msg in enumerate(last[-1].messages[-2:]):
                if msg["role"] != "tool" or f"build_{i}_{index} passed." not in msg["content"]:
                    raise RuntimeError("Incorrect pairing of the latest parallel tool results")
            path = f"src/activity_{i % 16}.py"
            files[path] = f"STEP = {i}\n".encode()
            memory.observe(path, files[path], edited=True)
            if memory.verified("fixture"):
                raise RuntimeError("Prior check used for edited code")
            memory.tested("fixture", True)
            history.append(dict(role="assistant", content="Checks passed."))
            window.observe(first[0], max(first[0], last[0]))
            counts["phases"] += 1
        return dict(
            mode=mode,
            shape=shape,
            eager=eager,
            requested=phases,
            restart_every=restart_every if rotate else 0,
            **counts,
            cuts=memory.cuts,
            max_input=window.input_limit,
            overflow=counts["phases"] != phases,
        )


def main():
    from mlx_lm.utils import load_tokenizer

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", nargs="+")
    p.add_argument("--phases", type=int, default=128)
    p.add_argument("--context", type=int, default=8192)
    p.add_argument("--output", type=int, default=1024)
    p.add_argument("--restart-every", type=int, default=16, help="0 disables restart probes")
    p.add_argument("--shape", choices=SHAPES, default="normal")
    p.add_argument(
        "--compare-cuts",
        action="store_true",
        help="pair eager vs rewrite-aware excerpts with handoff alone",
    )
    a = p.parse_args()
    if not (1 <= a.phases <= 2048 and 0 < a.output < a.context <= 131072 and a.restart_every >= 0):
        p.error("Invalid trial size")
    plan = Policy(a.context, a.output, 512, 1, 1)
    for alias in a.models:
        spec = resolve(alias)
        tok = load_tokenizer(spec.path)
        runs = (
            (("handoff", False), ("combined", True), ("combined", False))
            if a.compare_cuts
            else tuple((mode, False) for mode in MODES)
        )
        for mode, eager in runs:
            result = replay(spec, tok, plan, mode, a.phases, a.restart_every, shape=a.shape, eager=eager)
            print(json.dumps(dict(model=alias, **result)), flush=True)
            if mode in ("handoff", "combined") and result["overflow"]:
                raise SystemExit("Protected content did not fit the requested context")


if __name__ == "__main__":
    main()
