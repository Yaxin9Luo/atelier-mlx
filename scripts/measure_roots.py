"""Separate stable tool definitions from volatile log excerpts after a handoff.

Uses synthetic public build logs and exact token checks. Three replacement
transcripts share one template and one authorization scope. The same template
in a different scope and a changed system message are cold controls.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace

from atelier_mlx.config import Hardware, Policy, policy, require_runtime, resolve
from atelier_mlx.engine import Engine
from atelier_mlx.protocol import MESSAGE, parse
from atelier_mlx.startup import loaded_engine
from atelier_mlx.telemetry import device_lock, sample, timing_window

if __package__:
    from .check_coding import TOOLS, tool
    from .check_context import EXPECTED, INSPECT, trace
else:
    from check_coding import TOOLS, tool
    from check_context import EXPECTED, INSPECT, trace


def cases(spec, plan):
    tools = [
        INSPECT,
        *TOOLS,
        tool("list_files", "List the source tree.", directory="Relative directory"),
        tool("find_text", "Find an exact match.", text="Search string", path="File name"),
        tool("test_file", "Run one regression check.", test="Public check name"),
        tool("list_checks", "List the available checks."),
    ]

    def make(epoch, n, scope="build", project="Local"):
        messages = trace(n, lines=64)
        messages[0]["content"] = epoch + " handoff. " + messages[0]["content"]
        return parse(
            MESSAGE,
            dict(
                model=spec.alias,
                system=f"{project} build assistant. Answer using the recorded build results.",
                tools=tools,
                messages=messages,
                max_tokens=24,
                temperature=0,
                top_p=1,
            ),
            spec,
            plan,
            scope=scope,
        )

    for epoch in ("First", "Second", "Third"):
        for n in range(1, 4):
            yield epoch.lower(), n, make(epoch, n)
    yield "retry", 3, make("Third", 3)
    yield "new-scope", 1, make("Third", 1, "isolated")
    yield "new-policy", 1, make("Third", 1, "isolated", "Private")


class Paired(Engine):
    pin = True

    def prepare(self, turn, count=False, *, stats=None, accepted=None):
        answer = super().prepare(turn, count, stats=stats, accepted=accepted)
        if stats and not self.pin and stats.get("tool_anchor"):
            stats.pop("root_anchor", None)
        return answer


def settings(plan):
    return replace(plan, cache_edits=True, compact_tools=True, hot_mib=0)


def layout(spec):
    from types import SimpleNamespace

    from mlx_lm.utils import load_tokenizer

    from atelier_mlx.context import ToolWindows

    engine = Paired.__new__(Paired)
    engine.spec = spec
    engine.policy = settings(Policy(4096, 512, 768, 3, 3))
    engine.scope = None
    engine.windows = ToolWindows()
    engine.backend = SimpleNamespace(
        tok=load_tokenizer(spec.path),
        reset=lambda: None,
        expand=lambda ids, images: (ids, []),
        estimate=lambda ids, images: len(ids),
    )
    for epoch, n, turn in cases(spec, engine.policy):
        row = {}
        ids, _ = engine.prepare(turn, stats=row)
        yield (
            ids,
            dict(
                epoch=epoch,
                step=n,
                input=len(ids),
                root=row.get("root_anchor", 0),
                tool=row.get("tool_anchor", 0),
                cut=row.get("compacted", 0),
            ),
        )


def measure(spec, laps):
    h = Hardware.detect()
    require_runtime(spec, h)
    plan = settings(policy(spec, h, 4096, 512))
    tasks = list(cases(spec, plan))
    ref = {}
    with device_lock(), loaded_engine(spec, plan, Paired) as engine, timing_window() as system:
        before = sample()
        for lap in range(laps):
            for pin in (True, False) if lap % 2 else (False, True):
                engine.reset()
                engine.pin = pin
                for epoch, n, turn in tasks:
                    now = sample()
                    if now["pressure"] != 1 or now["swap_mib"] - before["swap_mib"] > 256:
                        raise RuntimeError("Resource guard interrupted measurement")
                    answer = engine.run(turn, keep_tokens=True)
                    row = answer.stats
                    same = ref.setdefault((epoch, n), answer.token_ids) == answer.token_ids
                    exact = "".join(p.get("text", "") for p in answer.parts).strip() == EXPECTED
                    keep = (
                        "input reused output root_anchor pinned_root tool_anchor compacted "
                        "seconds ttft_s checkpoints recurrent_mib peak_mib"
                    ).split()
                    print(
                        json.dumps(
                            dict(
                                epoch=epoch,
                                step=n,
                                lap=lap + 1,
                                pin=pin,
                                same=same,
                                exact=exact,
                                **{k: row.get(k, 0) for k in keep},
                            )
                        ),
                        flush=True,
                    )
                    if not same or not exact or not row.get("tool_anchor"):
                        raise RuntimeError("Unmatched output or missing tool boundary")
                    if pin and epoch in ("second", "third") and n == 1:
                        if not 512 <= row.get("pinned_root", 0) <= row["reused"]:
                            raise RuntimeError("Lost system/tool root across handoff")
                    if epoch == "retry" and row["reused"] != row["input"] - 1:
                        raise RuntimeError("Lost exact retry")
                    if epoch in ("new-scope", "new-policy") and row["reused"]:
                        raise RuntimeError("Leaked across scope or system change")
    print(json.dumps(dict(system=system)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("--tokenize-only", action="store_true")
    p.add_argument("--laps", type=int, choices=(1, 2), default=1)
    a = p.parse_args()
    target = resolve(a.model)
    if not target.vision:
        p.error("This comparison needs the hybrid backend")
    if a.tokenize_only:
        for _, row in layout(target):
            print(json.dumps(row))
    else:
        measure(target, a.laps)
