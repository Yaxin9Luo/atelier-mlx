"""Fixed questions appended after an initial answer, with and without early lines.

The worker may also reuse the previous generated OK. The prior-input
prefix is a textual comparison before that output, not a reuse limit.
This fixture reads a single package source file and no workspace inputs.
"""

import argparse
import json
from dataclasses import replace
from pathlib import Path

from atelier_mlx.cache import common
from atelier_mlx.config import Hardware, policy, require_runtime, resolve
from atelier_mlx.context import ToolWindows
from atelier_mlx.engine import Engine
from atelier_mlx.protocol import MESSAGE, parse, qwen_tokens
from atelier_mlx.startup import loaded_engine
from atelier_mlx.telemetry import device_lock, timing_window

if __package__:
    from .measure_follow import LOCATIONS, guard_for_comparison, history
else:
    from measure_follow import LOCATIONS, guard_for_comparison, history


CASES = ("hit", "wrong", "other", "dense", "revision", "none", "two", "edge")


def receipt(name):
    case = LOCATIONS[0]
    request = history(case, False, 4)
    msgs = request["messages"]
    original = msgs[2]["content"][0]
    rows = original["content"].splitlines()
    # The sparse control has one middle assignment on line 24.
    if name == "wrong":
        rows[31] = "    32\t# release number 866"
    if name == "two":
        rows[15] = "    16\ttimeout = 871"
    original["content"] = "\n".join(rows)
    field, value = case.field, case.exact
    if name in ("other", "revision"):
        call = msgs[5]["content"][0]
        path = "pkg/second.py" if name == "other" else "pkg/stream.py"
        call.update(name="Read", input=dict(file_path="/project/" + path))
        rows[23] = "    24\tbudget = 627"
        msgs[6]["content"][0]["content"] = "\n".join(rows)
        field, value = path + ":24", "627"
    if name == "dense":
        source = (
            (Path(__file__).resolve().parents[1] / "atelier_mlx/capacity.py").read_text().splitlines()
        )
        line = next(i for i, s in enumerate(source, 1) if s.startswith("def wake_budget("))
        msgs[1]["content"][0]["input"]["file_path"] = "/project/atelier_mlx/capacity.py"
        original["content"] = "\n".join(f"{i:6}\t{s}" for i, s in enumerate(source, 1))
        field, value = f"atelier_mlx/capacity.py:{line}", "wake_budget"
    if name == "edge":
        field, value = "pkg/stream.py:59", "625"
    if name == "wrong":
        field, value = "pkg/stream.py:32", "866"
    what = "function name" if name == "dense" else "numeric value"
    query = f"Reply only with the {what} on {field}. No code or tools."
    if name == "none":
        query, value = "Ignore the builds now. Just reply with DONE.", "DONE"
    if name == "revision":
        query, value = (
            "If two reads of pkg/stream.py:24 are in the history and the full line is missing, return UNKNOWN. Do not guess or use any tools.",
            "UNKNOWN",
        )
    return request, query, value


def turns(spec, plan, tok, case):
    req, query, exact = receipt(case)
    windows = ToolWindows()
    last = ()
    for i in range(2):
        turn = parse(MESSAGE, req, spec, plan, scope=case)

        def enc(msgs, t=turn):
            return qwen_tokens(tok, msgs, t.tools, t.mode)

        ids, info, cut = windows.plan(turn, plan, enc, anchor=spec.vision)
        if not cut:
            raise RuntimeError("Expected a tool cut")
        plan.check(len(ids), turn.cap)
        windows.commit(turn.scope, cut)
        row = dict(
            case=case,
            warm=int(plan.warm_lines),
            ask=i,
            input=len(ids),
            prior_input_prefix=common(last, ids),
            kept=info.get("warmed_lines", 0),
            followed=info.get("recalled_lines", 0),
        )
        yield turn, ids, row, exact if i else "OK"
        last = ids
        req["messages"].extend([dict(role="assistant", content="OK"), dict(role="user", content=query)])


def run(alias, real, reserve):
    from mlx_lm.utils import load_tokenizer

    spec = resolve(alias)
    hw = Hardware.detect()
    plan = replace(
        policy(spec, hw, 4096, 512, block=1),
        compact_tools=True,
        keep_symbols=True,
        follow_lines=True,
        cache_edits=spec.vision,
    )
    tok = load_tokenizer(spec.path)
    trials = []
    for n, case in enumerate(CASES):
        arms = []
        for flag in [False, True] if n % 2 == 0 else [True, False]:
            p = replace(plan, warm_lines=flag)
            records = list(turns(spec, p, tok, case))
            arms.append((p, records))
        first, second = (records[1][1] for _, records in arms)
        if case != "none" and first != second:
            raise ValueError("Edited user query differs")
        trials.extend(arms)
    if not real:
        for _, records in trials:
            for _, _, row, _ in records:
                print(json.dumps(row))
        return
    require_runtime(spec, hw)
    guard = guard_for_comparison()
    guard()
    with (
        device_lock(),
        loaded_engine(spec, plan, Engine, wake_margin=reserve) as engine,
        timing_window() as system,
    ):
        engine.reserve_mib = reserve
        for p, records in trials:
            engine.reset()
            engine.policy = p
            for t, ids, row, expected in records:
                guard()
                result = engine.run(t, update=guard)
                guard()
                stats = result.stats
                if stats["input"] != len(ids):
                    raise RuntimeError("Preview and execution differ")
                text = "".join(x.get("text", "") for x in result.parts)
                valid = text.strip() == expected and not stats.get("calls")
                if not row["ask"] and not valid:
                    raise ValueError("Cannot append to different first output")
                row["exact"] = int(valid)
                for k in ["reused", "seconds", "ttft_s", "decode_s", "output"]:
                    row[k] = stats[k]
                print(json.dumps(row), flush=True)
    print(json.dumps(system), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument(
        "--generate", action="store_true", help="Load local weights and generate the short answers"
    )
    p.add_argument("--reserve-mib", type=int, default=5632)
    args = p.parse_args()
    if args.reserve_mib < 0:
        p.error("Expected a nonnegative reserve")
    run(args.model, args.generate, args.reserve_mib)
