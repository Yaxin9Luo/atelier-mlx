"""Paired task checks for KV storage formats, using one local model.

The eight adjacent retention turns reuse a single target. The distinct edits
use independent repositories. Their correctness checks never execute model
output. No generated text, file bytes or conversation are logged.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, replace

from atelier_mlx.config import Hardware, policy, require_runtime, resolve
from atelier_mlx.engine import Engine
from atelier_mlx.memory import read_vm
from atelier_mlx.protocol import MESSAGE, parse
from atelier_mlx.startup import loaded_engine
from atelier_mlx.telemetry import device_lock, timing_window

if __package__:
    from .check_coding import TOOLS
    from .check_context import EXPECTED, INSPECT, trace
else:
    from check_coding import TOOLS
    from check_context import EXPECTED, INSPECT, trace


@dataclass(frozen=True)
class Probe:
    case: str
    body: dict
    expected: str
    source: str = ""

    def score(self, parts):
        calls = [item for item in parts if item["type"] == "tool_use"]
        if not self.source:
            rendered = "".join(p.get("text", "") for p in parts).strip()
            return dict(
                exact=not calls and rendered == self.expected,
                facts=all(x in rendered.upper() for x in self.expected.split("/")),
            )
        attempted = len(calls) == 1 and calls[0]["name"] == "edit_file"
        args = calls[0]["input"] if attempted else {}
        old, new = args.get("old"), args.get("new")
        ok = (
            isinstance(old, str)
            and isinstance(new, str)
            and bool(old)
            and set(args) == {"old", "new"}
            and self.source.count(old) == 1
            and self.source.replace(old, new) == self.expected
        )
        return dict(exact=ok, attempted=attempted)


def retention():
    for i in range(1, 9):
        yield Probe(
            f"retention-{i}",
            dict(
                system="Answer user questions based on the recorded build results.",
                tools=[INSPECT],
                messages=trace(i),
                max_tokens=32,
            ),
            EXPECTED,
        )


def edits():
    # Past tool histories have similar shape, different lengths and changing
    # values. Only the latest approved value applies to this repository.
    for i, (item, wrong, right, lines) in enumerate(
        (
            ("samples", 17, 21, 18),
            ("retries", 8, 6, 61),
            ("backlog", 512, 1024, 114),
            ("slots", 19, 29, 165),
            ("width", 1024, 1280, 201),
            ("ttl", 45, 90, 247),
            ("shards", 23, 47, 294),
            ("streams", 7, 13, 343),
        ),
        1,
    ):
        source = (
            f"def within_limit({item}):\n"
            f"    if {item} < 0:\n        raise ValueError('negative')\n"
            f"    return {item} < {wrong}\n\n"
            f"def audit_threshold():\n    return {wrong}\n"
        )
        expected = source.replace(f"< {wrong}", f"<= {right}")
        history = trace(1, lines)[:-1]
        history[0]["content"] = (
            f"Check the build. Earlier drafts used a limit of {wrong + 3} for {item}. "
            f"The final approved change is in the build log. Preserve all other code."
        )
        log = history[2]["content"][0]
        log["content"] = log["content"].replace(
            "DECISION: selected target = COBALT.",
            f"DECISION: within_limit({item}) must accept through {right} inclusive.",
        )
        history.extend(
            [
                dict(role="assistant", content="Build inspected."),
                dict(
                    role="user",
                    content="Read rules.py and apply that approved change. Keep the audit function exactly as it is.",
                ),
                dict(
                    role="assistant",
                    content=[
                        dict(type="tool_use", id="file", name="read_file", input=dict(path="rules.py"))
                    ],
                ),
                dict(
                    role="user", content=[dict(type="tool_result", tool_use_id="file", content=source)]
                ),
            ]
        )
        yield Probe(
            f"edit-{i}",
            dict(
                system="Make the requested change with one edit_file call.",
                tools=[INSPECT, *TOOLS],
                messages=history,
                max_tokens=224,
            ),
            expected,
            source,
        )


def run(model, formats, *, include_retention=True, include_edits=True, grouped=False):
    spec, hw = resolve(model), Hardware.detect()
    require_runtime(spec, hw)
    plan = replace(policy(spec, hw, 4096, 512), compact_tools=True)
    cases = [*(retention() if include_retention else ()), *(edits() if include_edits else ())]
    turns = [
        parse(
            MESSAGE,
            dict(model=model, **q.body, temperature=0, top_p=1),
            spec,
            plan,
            scope=q.case if q.source else "retention",
        )
        for q in cases
    ]
    first = read_vm()

    def guard(**_):
        now = read_vm()
        if now and (
            now.pressure != 1 or now.reclaimable < 2048 or (first and now.swapped - first.swapped >= 128)
        ):
            raise RuntimeError("Memory guard interrupted the precision comparison")

    reference = {}
    with device_lock(), loaded_engine(spec, plan, Engine) as engine, timing_window() as system:
        for bits, group in formats:
            engine.reset()
            engine.policy = replace(plan, kv_bits=bits, kv_group=group, grouped_kv=grouped and bits < 16)
            for q, t in zip(cases, turns, strict=True):
                guard()
                if q.source:
                    engine.reset()
                result = engine.run(t, update=guard, keep_tokens=True)
                guard()
                row = result.stats
                layout = (row["input"], row.get("excerpts", 0))
                if reference.setdefault(q.case, layout) != layout:
                    raise ValueError("Input budget changed across precision treatments")
                print(
                    json.dumps(
                        dict(
                            case=q.case,
                            bits=bits,
                            group=group,
                            **q.score(result.parts),
                            **{
                                key: row.get(key, 0)
                                for key in (
                                    "input",
                                    "reused",
                                    "output",
                                    "compacted",
                                    "excerpts",
                                    "kv_capacity",
                                    "kv_mib",
                                    "grouped_calls",
                                    "seconds",
                                    "ttft_s",
                                    "decode_s",
                                    "output_limit",
                                    "tool_rejected",
                                )
                            },
                        )
                    ),
                    flush=True,
                )
    print(json.dumps(dict(system=system)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument(
        "--formats",
        nargs="+",
        choices=("16g64", "8g64", "8g32", "4g64", "4g32"),
        default=("16g64", "8g64", "4g64", "4g32"),
    )
    p.add_argument("--only", choices=("retention", "edits"))
    p.add_argument("--grouped", action="store_true", help="Enable shared key reads on packed arms")
    a = p.parse_args()
    run(
        a.model,
        [tuple(map(int, v.split("g"))) for v in a.formats],
        include_edits=a.only != "retention",
        include_retention=a.only != "edits",
        grouped=a.grouped,
    )
