"""Compare a late, literal file citation with the same pinned tool window.

The read and subsequent logs are fixed fixtures. The first request warms
the historical prefix; the follow-up edits only the final user question.
The retry is byte-identical. Never read files from a project or run tools.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace

from atelier_mlx.cache import common
from atelier_mlx.config import Hardware, policy, require_runtime, resolve
from atelier_mlx.context import ToolWindows
from atelier_mlx.engine import Engine
from atelier_mlx.protocol import MESSAGE, parse, qwen_tokens
from atelier_mlx.startup import loaded_engine
from atelier_mlx.telemetry import device_lock, timing_window

if __package__:
    from .measure_receipts import body, guard_for_comparison
    from .symbol_cases import LOCATIONS
else:
    from measure_receipts import body, guard_for_comparison
    from symbol_cases import LOCATIONS


def history(case, ask, logs):
    request = body(case, logs)
    msgs = request["messages"]
    msgs[0]["content"] = (
        "查看源文件并检查构建输出。" if case.chinese else "Inspect the source and build logs."
    )
    if not ask:
        msgs[-1]["content"] = "只回复 OK。" if case.chinese else "Reply with OK only."
    return request


def render(case, spec, plan, tok, logs):
    window = ToolWindows()
    old = ()
    for ask in (False, True):
        t = parse(MESSAGE, history(case, ask, logs), spec, plan, scope=case.name)
        rendered = []

        def encode(msgs, turn=t, attempts=rendered):
            ids = qwen_tokens(tok, msgs, turn.tools, turn.mode)
            attempts.append((list(msgs), ids))
            return ids

        ids, info, cut = window.plan(t, plan, encode)
        plan.check(len(ids), t.cap)
        if not cut:
            raise RuntimeError("The test requires a prior cut")
        window.commit(t.scope, cut)
        selected = next(m for m, current in rendered if current is ids)
        first = next(m["content"] for m in selected if m["role"] == "tool")
        visible = case.binding in first
        if visible != (plan.follow_lines and ask) or info.get("recalled_lines", 0) != int(visible):
            raise AssertionError("Unexpected coverage of the later citation")
        yield (
            t,
            dict(
                case=case.name,
                follow=int(plan.follow_lines),
                phase="ask" if ask else "warm",
                logs=logs,
                input=len(ids),
                common=common(old, ids),
                visible=int(visible),
                excerpts=info["excerpts"],
                recalled_lines=info.get("recalled_lines", 0),
                recall_tokens=info.get("recall_tokens", 0),
                recall_suffix=info.get("recall_suffix", 0),
            ),
        )
        old = ids


def run(alias, cases, logs, render_only):
    hw, spec = Hardware.detect(), resolve(alias)
    base = replace(
        policy(spec, hw, 4096, 512, block=1),
        compact_tools=True,
        keep_symbols=True,
        cache_edits=spec.vision,
    )
    plans = [base, replace(base, follow_lines=True)]
    if render_only:
        from mlx_lm.utils import load_tokenizer

        tok = load_tokenizer(spec.path)
        for case in cases:
            for plan in plans:
                for _, row in render(case, spec, plan, tok, logs):
                    print(json.dumps(row), flush=True)
        return
    require_runtime(spec, hw)
    guard = guard_for_comparison()
    guard()
    with device_lock(), loaded_engine(spec, base, Engine) as engine, timing_window() as system:
        for case in cases:
            order = plans if LOCATIONS.index(case) % 2 == 0 else plans[::-1]
            for plan in order:
                engine.reset()
                engine.policy = plan
                before = None
                for turn, row in render(case, spec, plan, engine.backend.tok, logs):
                    for attempt in range(2 if row["phase"] == "ask" else 1):
                        guard()
                        answer = engine.run(turn, update=guard, keep_tokens=True)
                        guard()
                        info = answer.stats
                        for k in (
                            "input",
                            "excerpts",
                            "recalled_lines",
                            "recall_tokens",
                            "recall_suffix",
                        ):
                            if info.get(k, 0) != row[k]:
                                raise AssertionError(f"Runtime and preview disagree on {k}")
                        if attempt and info["reused"] != row["input"] - 1:
                            raise AssertionError("A retry should only re-evaluate the final position")
                        if not attempt and info["reused"] > row["common"]:
                            raise AssertionError("Reused past the matching prefix")
                        expected = "OK" if row["phase"] == "warm" else case.exact
                        text = "".join(p.get("text", "") for p in answer.parts).strip()
                        item = dict(
                            row,
                            phase="retry" if attempt else row["phase"],
                            common=row["input"] if attempt else row["common"],
                            exact=int(text == expected and not info.get("calls")),
                            same=int(before == answer.token_ids) if attempt else None,
                            **{
                                k: info[k] for k in ("reused", "output", "ttft_s", "decode_s", "seconds")
                            },
                        )
                        print(json.dumps(item), flush=True)
                        before = answer.token_ids
    print(json.dumps(dict(system=system)), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("--render-only", action="store_true")
    p.add_argument("--logs", type=int, choices=(4, 6, 8), default=8)
    labels = [c.name for c in LOCATIONS]
    p.add_argument("--cases", choices=labels, default=labels, nargs="+")
    a = p.parse_args()
    if len(set(a.cases)) != len(a.cases):
        p.error("Each case can only appear once")
    run(a.model, [LOCATIONS[labels.index(name)] for name in a.cases], a.logs, a.render_only)
