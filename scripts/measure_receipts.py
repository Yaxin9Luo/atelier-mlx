"""Compare evidence selection on a fixed history with obsolete log entries.

Render eight successive requests using the serving window. Decode only the
last one, with no KV reuse, to isolate the text that survived the cuts. A
separate large-window arm uses the complete log. No project data is read.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import time
from dataclasses import dataclass, replace

from atelier_mlx.config import Hardware, policy, require_runtime, resolve
from atelier_mlx.context import ToolWindows, observations
from atelier_mlx.engine import Engine
from atelier_mlx.memory import read_vm
from atelier_mlx.protocol import MESSAGE, parse, qwen_tokens
from atelier_mlx.startup import loaded_engine
from atelier_mlx.telemetry import device_lock, timing_window

if __package__:
    from .check_context import INSPECT, tool, trace
    from .symbol_cases import LOCATIONS, SETTINGS, Setting, SourceLine
else:
    from check_context import INSPECT, tool, trace
    from symbol_cases import LOCATIONS, SETTINGS, Setting, SourceLine


OLD = re.compile(
    r"(?im)^[^\n]{0,96}?\b(?:failure|failed|error|assertionerror|traceback|passed|exit code|"
    r"warning|exception|decision|requirement)\b[^\n]{0,96}"
)


def original(text, start, end):
    match = OLD.search(text, start, end)
    if match:
        yield match.start(), min(match.end(), match.start() + 160)


@dataclass(frozen=True)
class History:
    name: str
    stale: str
    decision: str
    result: str
    exact: str

    def messages(self, turn):
        messages = trace(turn)
        messages[0]["content"] = (
            "Inspect build history. Use only the final decision and last suite status from the first log."
        )
        lines = messages[2]["content"][0]["content"].splitlines()
        lines[32] = self.decision
        lines[13] = self.stale
        lines[49] = self.result
        messages[2]["content"][0]["content"] = "\n".join(lines)
        messages[-1]["content"] = (
            "Return exactly TARGET/STATUS for the first build log, using its final approved target "
            "and latest suite status. Use the literal uppercase target and PASS or FAIL. "
            "No explanation or tool calls."
        )
        return messages


CASES = (
    History(
        "warning",
        "WARNING: workspace reopened.",
        "DECISION: target = JADE.",
        "suite passed (PASS).",
        "JADE/PASS",
    ),
    History(
        "revision",
        "DECISION: target = GOLD.",
        "DECISION: target = MINT.",
        "suite failed (FAIL).",
        "MINT/FAIL",
    ),
    History(
        "retest",
        "suite failed (FAIL).",
        "REQUIREMENT: target = SLATE.",
        "suite passed (PASS).",
        "SLATE/PASS",
    ),
    History(
        "reversal",
        "suite passed (PASS).",
        "CONSTRAINT: target = COPPER.",
        "suite failed (FAIL).",
        "COPPER/FAIL",
    ),
    History(
        "bilingual",
        "WARNING: earlier result ignored.",
        "决策：目标为 LEMON。",
        "测试通过 (PASS)。",
        "LEMON/PASS",
    ),
    History(
        "revised-zh", "决定：目标为 PINE。", "确认采用 VIOLET。", "测试失败 (FAIL)。", "VIOLET/FAIL"
    ),
    History(
        "trace",
        "Traceback: old test runner stopped.",
        "[release] APPROVED target = CEDAR.",
        "suite passed (PASS).",
        "CEDAR/PASS",
    ),
    History(
        "labeled",
        "artifact from temporary build.",
        "[team] Decision: target = LILAC.",
        "suite failed (FAIL).",
        "LILAC/FAIL",
    ),
)


def body(case, turn):
    return dict(
        system="Report the final project state supported by the build logs.",
        tools=[INSPECT, tool("Read", "Read a file.", file_path="Path")]
        if isinstance(case, SourceLine)
        else [INSPECT],
        messages=case.messages(turn),
        max_tokens=32,
        temperature=0,
        top_p=1,
    )


def render(case, spec, small, full, tok, arm, *, logs=8):
    windows = ToolWindows(select=original if arm == "first" else observations)
    raw = arm == "full"
    plan = full if raw else small
    if arm in ("symbols", "trim"):
        plan = replace(plan, keep_symbols=True, trim_excerpts=arm == "trim")
    cuts = extra = 0
    for i in [logs] if raw else range(1, logs + 1):
        t = parse(MESSAGE, body(case, i), spec, plan, scope=case.name)
        viewed = []

        def encode(msgs, turn=t, attempts=viewed):
            encoded = qwen_tokens(tok, msgs, turn.tools, turn.mode)
            attempts.append((list(msgs), encoded))
            return encoded

        if raw:
            ids, stats = encode(t.messages), {}
        else:
            ids, stats, cut = windows.plan(t, plan, encode)
            if cut:
                windows.commit(t.scope, cut)
            cuts += stats["compacted"]
            extra += stats.get("trim_saved", 0)
        plan.check(len(ids), t.cap)
    # A deferred edit may have been tokenized, then rejected. Select the
    # actual transmitted rendering rather than the last attempted one.
    final = next(m for m, encoded in viewed if encoded is ids)
    tool = next(m["content"] for m in final if m["role"] == "tool")
    row = dict(
        case=case.name,
        arm=arm,
        input=len(ids),
        cuts=cuts,
        excerpts=stats.get("excerpts", 0),
    )
    if logs != 8:
        row.update(logs=logs, trimmed=stats.get("trimmed_excerpts", 0), extra_saved=extra)
    if isinstance(case, Setting):
        row.update(
            value_visible=case.binding in tool,
            stale_visible=case.stale in tool,
            symbol_lines=stats.get("symbol_lines", 0),
        )
        if isinstance(case, SourceLine):
            row.update(source_lines=stats.get("source_lines", 0))
    else:
        row.update(decision=case.decision in tool, result=case.result in tool)
    return replace(t, messages=final), row


def measure_indexes(spec, plan):
    """Time only the cursor check and excerpt rebuild, excluding tokenization."""
    for lines in (25, 250, 1000):
        turn = parse(
            MESSAGE,
            dict(messages=trace(19, lines), max_tokens=64),
            spec,
            plan,
            scope="review",
        )

        def shape(messages):
            # Stand-in for a renderer to keep actual model costs out of this
            # CPU microbenchmark. Compare full message contents separately.
            return bytes(sum(len(m["content"]) for m in messages) // 4)

        current = ToolWindows()
        _, info, cut = current.plan(turn, plan, shape)
        if not cut or info["excerpts"] != 18:
            raise ValueError("Expected a cut of all eighteen old tool results")
        old = ToolWindows()
        old.commit(turn.scope, replace(cut, ranges=()))
        current.commit(turn.scope, cut)
        inputs = [w.plan(turn, plan, lambda m: [a["content"] for a in m])[0] for w in (old, current)]
        if inputs[0] != inputs[1]:
            raise ValueError("Indexes changed the output of the renderer")
        times = [[], []]
        for lap in range(13):
            for j in (1, 0) if lap % 2 else (0, 1):
                start = time.perf_counter()
                (old, current)[j].plan(turn, plan, shape)
                dt = time.perf_counter() - start
                if lap >= 2:
                    times[j].append(1000 * dt)
        print(
            json.dumps(
                dict(
                    lines=lines,
                    chars=sum(len(m["content"]) for m in turn.messages),
                    excerpts=info["excerpts"],
                    identical=True,
                    laps=len(times[0]),
                    scan_ms=round(statistics.median(times[0]), 4),
                    index_ms=round(statistics.median(times[1]), 4),
                )
            ),
            flush=True,
        )


class SingleCursor(ToolWindows):
    """Control: the next committed request replaces the previous cut."""

    def commit(self, scope, cut):
        for key in list(self.cuts):
            if key[0] == scope:
                del self.cuts[key]
        super().commit(scope, cut)


def guard_for_comparison():
    first = read_vm()

    def guard(**_):
        now = read_vm()
        if (
            not now
            or not first
            or now.pressure != 1
            or now.reclaimable < 2048
            or now.swapped - first.swapped >= 128
        ):
            raise RuntimeError("Insufficient memory for a stable comparison")

    return guard


def measure_branch(spec, hw, small):
    """Same session, different branches. Alternate controls and real cache hits."""
    require_runtime(spec, hw)
    plan = replace(
        policy(spec, hw, 4096, 512, block=1, hot_mib=512),
        compact_tools=small.compact_tools,
        cache_edits=spec.vision,
    )
    goal = CASES[0]
    first, main = (body(goal, n) for n in (3, 4))
    side = dict(main, messages=[dict(role="user", content="Reply with READY only. No tools.")])
    guard = guard_for_comparison()
    guard()
    with device_lock(), loaded_engine(spec, plan, Engine) as engine, timing_window() as system:
        for lap in (0, 1):
            for keep in (True, False) if lap else (False, True):
                engine.reset()
                engine.windows = ToolWindows() if keep else SingleCursor()
                initial = None
                for phase, request in (
                    ("cut", first),
                    ("open", main),
                    ("side", side),
                    ("return", main),
                    ("retry", main),
                ):
                    turn = parse(MESSAGE, request, spec, plan, scope="project")
                    output = engine.run(turn, update=guard, keep_tokens=True)
                    guard()
                    stats = output.stats
                    if phase == "open":
                        initial = output.token_ids
                    answer = "".join(p.get("text", "") for p in output.parts).strip()
                    row = dict(
                        lap=lap,
                        keep=keep,
                        phase=phase,
                        exact=answer == ("READY" if phase == "side" else goal.exact)
                        and not stats.get("calls"),
                        same=output.token_ids == initial if phase in ("return", "retry") else None,
                        **{
                            k: stats.get(k, 0)
                            for k in (
                                "input",
                                "excerpts",
                                "reused",
                                "hot_hit",
                                "idle_mib",
                                "ttft_s",
                                "output",
                                "seconds",
                            )
                        },
                    )
                    print(json.dumps(row), flush=True)
                    if (
                        keep
                        and phase == "return"
                        and (not row["same"] or row["reused"] != row["input"] - 1 or not row["hot_hit"])
                    ):
                        raise RuntimeError(
                            "The original retry boundary did not survive the side request"
                        )
    print(json.dumps(dict(system=system)))


def run(alias, render_only, indexes=False, branch=False, symbols=False, trim=False, locations=False):
    h, spec = Hardware.detect(), resolve(alias)
    small = replace(policy(spec, h, 4096, 512, block=1), compact_tools=True)
    if indexes:
        return measure_indexes(spec, small)
    if branch:
        return measure_branch(spec, h, small)
    full = policy(spec, h, 16384, 512, block=1)
    cases = SETTINGS if symbols else CASES
    arms = ("full", "base", "symbols") if symbols else ("full", "first", "selected")
    logs = 8
    if locations:
        cases, arms = LOCATIONS, ("full", "base", "symbols")
    if trim:
        # Both arms can still decode the actual 32-token answer. Only the
        # trim arm can reclaim the larger configured output reserve.
        logs, cases, arms = 14, SETTINGS, ("symbols", "trim")
    if render_only:
        from mlx_lm.utils import load_tokenizer

        tok = load_tokenizer(spec.path)
        for case in cases:
            for arm in arms:
                _, row = render(case, spec, small, full, tok, arm, logs=logs)
                print(json.dumps(row), flush=True)
        return
    require_runtime(spec, h)
    guard = guard_for_comparison()
    guard()
    with device_lock(), loaded_engine(spec, full, Engine) as engine, timing_window() as system:
        for i, case in enumerate(cases):
            for arm in arms if i % 2 == 0 else reversed(arms):
                guard()
                engine.reset()
                turn, row = render(case, spec, small, full, engine.backend.tok, arm, logs=logs)
                result = engine.run(turn, update=guard)
                if result.stats["input"] != row["input"] or result.stats["reused"]:
                    raise RuntimeError("Unexpected serving inputs or reuse")
                text = "".join(p.get("text", "") for p in result.parts).strip()
                row.update(
                    exact=text == case.exact and not result.stats.get("calls"),
                    output=result.stats["output"],
                    seconds=result.stats["seconds"],
                )
                print(json.dumps(row), flush=True)
                guard()
    print(json.dumps(dict(system=system)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--render-only", action="store_true")
    modes.add_argument("--indexes", action="store_true", help="CPU microbenchmark, no model loads")
    modes.add_argument("--branch", action="store_true", help="Control for same-session task switching")
    p.add_argument("--symbols", action="store_true", help="Probe requested fields in source excerpts")
    p.add_argument(
        "--locations",
        action="store_true",
        help="Read a named source location with a conflicting nearby number",
    )
    p.add_argument("--trim-excerpts", action="store_true", help="Compare two depths over 14 logs")
    args = p.parse_args()
    if args.symbols and (args.branch or args.indexes):
        p.error("--symbols supports --render-only or a model run")
    if args.trim_excerpts and (args.symbols or args.branch or args.indexes):
        p.error("--trim-excerpts supports --render-only or a model run")
    if args.locations and (args.trim_excerpts or args.symbols or args.branch or args.indexes):
        p.error("--locations supports --render-only or a model run")
    run(
        args.model,
        args.render_only,
        args.indexes,
        args.branch,
        args.symbols,
        args.trim_excerpts,
        args.locations,
    )
