"""Compare verified prompt copying with normal decoding on fixed local inputs.

Use an otherwise idle Mac. A request always starts from the same prompt,
with a fixed seed. Only counters and pass flags leave the process.
No generated code is executed.
"""

from __future__ import annotations

import argparse
import ast
import json
from dataclasses import replace

from atelier_mlx.config import Hardware, policy, require_runtime, resolve
from atelier_mlx.engine import Engine
from atelier_mlx.protocol import MESSAGE, parse
from atelier_mlx.startup import loaded_engine
from atelier_mlx.telemetry import device_lock, sample, sanitize, timing_window

if __package__:
    from .check_coding import INSTRUCTION, TASKS, TOOLS, tool
else:
    from check_coding import INSTRUCTION, TASKS, TOOLS, tool

SNIPPET = """from dataclasses import dataclass


@dataclass(frozen=True)
class Cycle:
    order_count: int
    delay: int
    adjustment: int


def assess(cycle: Cycle) -> str:
    if cycle.delay < 0 or cycle.order_count < 0:
        raise ValueError("negative value")
    if cycle.order_count == 0:
        return "not started"
    if cycle.adjustment >= 12:
        return "review needed"
    if cycle.delay > 3:
        return "late"
    return "on track"
"""


def tasks():
    full = tool(
        "write_file",
        "Replace the entire content of one existing repository file.",
        path="Relative path",
        content="Complete UTF-8 file with code",
    )

    def fixture(source, query, sysmsg, tools):
        return dict(
            system=sysmsg,
            tools=tools,
            messages=[
                dict(role="user", content=query),
                dict(
                    role="assistant",
                    content=[
                        dict(type="tool_use", id="a", name="read_file", input=dict(path="rules.py"))
                    ],
                ),
                dict(role="user", content=[dict(type="tool_result", tool_use_id="a", content=source)]),
            ],
        )

    change = "A delay of three or more days is late. Change only the comparison. Preserve everything else in rules.py."
    raw = fixture(
        SNIPPET, change, "Use the available file tools. Update rules.py now.", [TOOLS[0], full]
    )
    rewrite = dict(
        messages=[
            dict(
                role="user",
                content=change
                + "\nReply only with the full new Python file, without markdown.\n\n"
                + SNIPPET,
            )
        ]
    )
    t = TASKS["shipping"]
    small = fixture(t.source, t.request, INSTRUCTION, TOOLS)
    code = dict(
        messages=[
            dict(
                role="user",
                content="Write a Python function stable_toposort(graph) returning nodes in dependency order. Include cycle detection. Output code only.",
            )
        ]
    )
    return dict(rewrite=rewrite, full=raw, small=small, code=code)


def observe(key, answer):
    calls = [part for part in answer.parts if part["type"] == "tool_use"]
    if key == "code":
        # A fixed-length throughput control. No correctness claim.
        return {}
    if key == "small":
        took_edit = len(calls) == 1 and calls[0]["name"] == "edit_file"
        if not took_edit:
            return dict(attempted=False, strict=False)
        args = calls[0]["input"]
        old, new = args.get("old", ""), args.get("new")
        source = TASKS["shipping"].source
        correct = bool(
            old
            and isinstance(old, str)
            and isinstance(new, str)
            and source.count(old) == 1
            and source.replace(old, new) == source.replace("> 5000", ">= 5000")
        )
        return dict(attempted=True, strict=correct)
    if key == "full":
        if (
            len(calls) != 1
            or calls[0]["name"] != "write_file"
            or calls[0]["input"].get("path") != "rules.py"
        ):
            return dict(attempted=False, strict=False, syntax=False)
        body = calls[0]["input"].get("content", "")
    else:
        body = "".join(p.get("text", "") for p in answer.parts)
    expected = SNIPPET.replace("delay > 3", "delay >= 3")
    if not isinstance(body, str):
        return dict(attempted=True, strict=False, syntax=False)
    try:
        syntax = ast.dump(ast.parse(body)) == ast.dump(ast.parse(expected))
    except (SyntaxError, ValueError, RecursionError):
        syntax = False
    return dict(attempted=True, strict=body.strip() == expected.strip(), syntax=syntax)


def payload(answer):
    # Each request gets fresh opaque call IDs. Compare all visible text,
    # tool names, inputs, ordering and the finish reason.
    return answer.finish, [
        {k: v for k, v in part.items() if k != "id" or part.get("type") != "tool_use"}
        for part in answer.parts
    ]


def benchmark(
    alias,
    cases,
    widths,
    laps,
    temperature=0,
    top_p=1,
    *,
    paired_tiles=False,
    tiled_copies=False,
    context=4096,
    reserve=0,
):
    spec = resolve(alias)
    hw = Hardware.detect()
    require_runtime(spec, hw)
    if spec.bits != 4 or (spec.vision and (not spec.draft or spec.draft_kind != "mtp")):
        raise ValueError("Use a 4-bit text Qwen3 or a hybrid MTP target")
    if (paired_tiles or tiled_copies) and not spec.vision:
        raise ValueError("Paired verification requires a hybrid MTP target")
    arms = (False, True) if paired_tiles else (False,)
    order = [(width, tiled) for width in (0, *widths) for tiled in arms]
    if tiled_copies:
        # Avoid a large eager speculative timeline on memory-limited Macs.
        order = [(0, False), *((w, True) for w in widths)]
    plan = policy(spec, hw, context, min(context // 2, 512))
    records = []
    prepared = tasks()
    baseline = sample()
    if baseline["pressure"] != 1 or "swap_mib" not in baseline:
        raise RuntimeError("Cannot establish normal memory conditions")
    with (
        device_lock(),
        loaded_engine(spec, plan, Engine, wake_margin=reserve) as engine,
        timing_window() as system,
    ):
        engine.reserve_mib = reserve
        for key in cases:
            cap = 96 if key == "code" else 256
            turn = parse(
                MESSAGE,
                dict(**prepared[key], temperature=temperature, top_p=top_p, seed=8482, max_tokens=cap),
                spec,
                plan,
            )
            engine.policy = plan
            engine.reset()
            ref = engine.run(turn, keep_tokens=True)
            for i in range(laps):
                for width, tiled in order if not i % 2 else reversed(order):
                    engine.policy = replace(plan, lookup=width, tiled_verify=tiled)
                    answer = engine.run(turn, keep_tokens=True)
                    info = sanitize(answer.stats)
                    row = dict(
                        case=key,
                        context=context,
                        width=width,
                        tiled=tiled,
                        lap=i + 1,
                        same=answer.token_ids == ref.token_ids,
                        payload_same=payload(answer) == payload(ref),
                        temperature=temperature,
                        top_p=top_p,
                        **observe(key, answer),
                        **info,
                    )
                    print(json.dumps(row), flush=True)
                    records.append(row)
                    current = sample()
                    if current["pressure"] != 1 or current.get("swap_mib") != baseline["swap_mib"]:
                        raise RuntimeError("Unstable memory during the comparison")
    passed = all(r["same"] and r["payload_same"] and r["reused"] == r["input"] - 1 for r in records)
    if paired_tiles or tiled_copies:
        for key in ("tiled_calls", "gdn_blocks"):
            passed &= any(r.get(key) for r in records if r["tiled"])
            passed &= not any(r.get(key) for r in records if not r["tiled"])
    print(json.dumps(dict(matched=passed, rows=len(records), **system)))
    return passed and not system["timing_unstable"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", nargs="?", default="qwen27")
    p.add_argument("--context", type=int, default=4096)
    p.add_argument("--reserve-mib", type=int, default=0)
    p.add_argument(
        "--width",
        type=int,
        choices=(5, 8, 16),
        nargs="*",
        default=[8, 16],
        help="Omit values after --width for the MTP-only pair",
    )
    group = p.add_mutually_exclusive_group()
    group.add_argument(
        "--tiled-copies",
        action="store_true",
        help="Pair normal MTP with each tiled copy width, omitting eager wide verification",
    )
    group.add_argument(
        "--paired-tiles",
        action="store_true",
        help="Pair each width including MTP alone with the tiled verifier",
    )
    p.add_argument("--case", choices=tuple(tasks()), nargs="+", default=list(tasks()))
    p.add_argument("--laps", type=int, choices=(1, 2, 4), default=2)
    p.add_argument("--temperature", type=float, default=0)
    p.add_argument("--top-p", type=float, default=1)
    a = p.parse_args()
    if a.reserve_mib < 0:
        p.error("Expected a nonnegative reserve")
    if not 0 <= a.temperature <= 2 or not 0 < a.top_p <= 1:
        p.error("Invalid temperature or top-p range")
    if len(set(a.width)) != len(a.width) or len(set(a.case)) != len(a.case):
        p.error("Use distinct widths and cases")
    if not a.width and not a.paired_tiles:
        p.error("An empty width list requires --paired-tiles")
    if not benchmark(
        a.model,
        a.case,
        a.width,
        a.laps,
        a.temperature,
        a.top_p,
        paired_tiles=a.paired_tiles,
        tiled_copies=a.tiled_copies,
        context=a.context,
        reserve=a.reserve_mib,
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
