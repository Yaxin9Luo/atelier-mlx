"""Open a self-contained replay of five measured 27B agent runs. No model or server."""

from __future__ import annotations

import argparse
from pathlib import Path

from atelier_mlx.capacity import layouts_for
from atelier_mlx.protocol import MESSAGE
from atelier_mlx.report import export
from atelier_mlx.telemetry import sanitize

from .agent_replay import EVIDENCE, require, table

MODEL = dict(
    alias="Qwen3.8-27B",
    family="qwen3_5",
    bits=4,
    weights_gib=15.17,
    context=262144,
    kv_bytes=65536,
    snapshot_bytes=153944064,
    vision=True,
    draft=True,
)
ACTIONS = ("open", "isolated", "return", "side", "resume", "retry", "shrink")
TRACES = {
    "adaptive": "按需交接",
    "fixed": "每阶段交接",
    "none": "保留全历史",
    "hot": "保留分支 · 320 MiB",
    "off": "不保留分支",
}


def snapshot(root=EVIDENCE):
    """Cross-check sanitized per-request telemetry against the independent task logs."""
    handoff = table("handoff", "variant stage", root)
    switch = table("switch", "variant action", root)
    requests = table("requests27", "variant id", root)
    require(len(requests) == 60, "Expected 60 measured requests")
    runs = []
    for name, label in TRACES.items():
        continuity = name in ("hot", "off")
        hot = 320 if name == "hot" else 0
        window = 4096 if continuity else 2304
        edits = name in ("fixed", "adaptive")
        plan = dict(
            context=window,
            output=512,
            prefill=768,
            block=3,
            long_block=2,
            threshold=65536,
            cache_edits=edits,
            compact_tools=edits,
            hot_mib=hot,
        )
        rows = []
        tasks = []
        for stage in range(1, 8 if continuity else 5):
            if continuity:
                task = switch[hot or "off", ACTIONS[stage - 1]]
                require(task["valid"] == 1, "Incomplete continuity check")
                n = 1
            else:
                task = handoff[name, stage]
                n = task["requests"]
            batch = []
            for i in range(n):
                row = requests[name, len(rows) + 1]
                require(row["stage"] == stage, "Incorrect phase")
                clean = {k: v for k, v in row.items() if k not in ("variant", "stage") and v is not None}
                require(sanitize(clean) == clean and "at" not in clean, "Unexpected telemetry")
                require(
                    clean["requested_output"] + clean["input"] + clean["headroom"] == window,
                    "Window mismatch",
                )
                require(clean["block"] == 3 and clean["step"] == 768, "Unexpected decode policy")
                require(
                    0 < clean["output"] <= clean["requested_output"] <= plan["output"], "Invalid output"
                )
                clean.update(phase="done", mode="off", status=200, route=MESSAGE)
                clean["scenario"] = ACTIONS[stage - 1] if continuity else f"stage{stage}"
                if not continuity and not i and stage > 1:
                    clean["handoff"] = task["cuts"] - handoff[name, stage - 1]["cuts"]
                    require(clean["handoff"] in (0, 1), "Bad handoff boundary")
                rows.append(clean)
                batch.append(clean)
            for key in ("input", "reused", "output"):
                require(sum(r[key] for r in batch) == task[key], "Request totals disagree")
            if continuity:
                require(
                    all(batch[0][k] == task[k] for k in ("seconds", "cache_mib", "ttft_s")),
                    "Different switch run",
                )
            else:
                require(max(r["cache_mib"] for r in batch) == task["cache_mib"], "Unexpected peak")
            tasks.append(task)
        require(len(rows) == sum(k == name for k, _ in requests), "Unverified requests")
        saved = sum(r["reused"] for r in rows)
        work = sum(r["input"] for r in rows) - saved
        if continuity:
            focus = rows[2]["id"]
            note = (
                f"切换任务 · 7/7 项通过。#002 换项目，复用 {rows[1]['reused']}。"
                f"#003 回到原任务，复用 {rows[2]['reused']:,} / {rows[2]['input']:,}，"
                f"引擎首 token {rows[2]['ttft_s']:.3f} 秒。"
            )
        else:
            require(all(t["passed"] for t in tasks[:3]), "Unexpected earlier failure")
            focus = rows[-1]["id"] if name == "none" else next(r["id"] for r in rows if r.get("handoff"))
            passed = sum(t["passed"] for t in tasks)
            require(passed == (3 if name == "none" else 4), "Unexpected completion")
            note = (
                f"四文件任务 · 验证通过 {passed}/4 阶段，客户端交接 {tasks[-1]['cuts']} 次，"
                f"新计算 {work:,} 个输入位置，用时 {sum(t['seconds'] for t in tasks):.2f} 秒。"
            )
            if name == "none":
                note += "下一轮超窗，未完成最终检查。"
        info = dict(
            id="agent27-" + name,
            schema=1,
            capacity=3,
            mode="off",
            tuned=False,
            hardware=dict(chip="Apple M4 Max", memory_gib=36, supported=True),
            model=MODEL.copy(),
            policy=plan,
            budget=layouts_for(65536, 153944064, window, 512, hot),
            study=dict(
                label=label, note=note, focus=focus, metric="ttft_s" if continuity else "new_input"
            ),
        )
        runs.append(
            dict(
                info=info,
                rows=rows,
                total=len(rows),
                state="replay",
                waiting=0,
                current=None,
                record=False,
                write_error=False,
                system={},
            )
        )
    return dict(**runs[0], alternatives=runs[1:])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--open", action="store_true", help="Open the local HTML file")
    p.add_argument("--out", type=Path, help="Export to a new .html file")
    args = p.parse_args()
    result = snapshot()
    for run in (result, *result["alternatives"]):
        print(run["info"]["id"], run["info"]["study"]["note"])
    if args.out or args.open:
        path = export(result, args.out)
        print(path)
        if args.open:
            import webbrowser

            webbrowser.open(path.as_uri())


if __name__ == "__main__":
    main()
