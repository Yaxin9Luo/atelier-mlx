"""Offline inspection of native Claude Code sessions. Only curated counters are exported."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from atelier_mlx.capacity import layouts_for
from atelier_mlx.protocol import MESSAGE
from atelier_mlx.report import export

from .agent_replay import EVIDENCE, analyze, groups, require, table
from .replay27 import MODEL
from .serving_replay import native_projects

TITLES = {
    "normal": "27B 常规",
    "stress": "27B 提前摘要",
    "wide": "4B 常规",
    "hint3": "4B 小窗口 3%",
    "hint4": "4B 小窗口 4%",
    "hint5": "4B 小窗口 5%",
    "hint5ex": "4B 允许摘录",
    "retry": "4B 原题重试",
    "handoff": "4B 失败项交接",
    "examples": "4B 附公开断言",
    "brief": "4B 交接说明",
    "minimal": "4B 限制改动",
}


def turn(row, big, restart, limit):
    index = row["turn" if big else "request"]
    read, edit = (row[k] for k in (("read", "edit") if big else ("reads", "edits")))
    summary = row["action"] == "summary" if big else bool(row["summary_request"])
    capped = row["finish"] == "length" if big else bool(row["truncated"])
    require(0 < row["input"] <= limit - 1536 and 0 < row["output"] <= 1536, "Invalid window")
    require(0 <= read <= 32 and 0 <= edit <= 32, "Invalid call counts")
    require(row["has_ticket"] in (0, 1) and row["output_ticket"] in (0, 1), "Invalid ticket flags")
    # The smaller client log kept total engine time and time to first token only.
    duration = row["decode_s"] if big else round(row["seconds"] - row["ttft_s"], 5)
    require(duration > 0, "No decoded interval")
    result = {k: row[k] for k in ("input", "reused", "output", "seconds", "ttft_s", "peak_mib")}
    result.update(
        id=index,
        phase="done",
        status=200,
        route=MESSAGE,
        mode="off",
        calls=read + edit,
        read_calls=read,
        edit_calls=edit,
        has_ticket=bool(row["has_ticket"]),
        output_ticket=bool(row["output_ticket"]),
        output_limit=capped,
        requested_output=1536,
        headroom=limit - 1536 - row["input"],
        decode_s=duration,
        decode_tps=row["decode_tps"] if big else round((row["output"] - 1) / duration, 2),
        scenario="summary" if summary else "edit" if edit else "read" if read else "reply",
        restart=index == restart,
        block=3 if big else 1,
        step=768 if big else 512,
    )
    if big:
        result["cache_mib"] = row["cache_mib"]
    return result


def snapshot(root=EVIDENCE):
    large = analyze(root)["client"]
    small = native_projects(root)
    results = table("native4", "arm", root)
    batches = groups(table("client", "variant turn", root))
    batches.update(groups(table("native4_turns", "arm request", root)))
    require(set(batches) == set(TITLES), "Unexpected native sessions")
    small_model = json.loads(Path(__file__).with_name("config.json").read_text())["model"]
    runs = []
    for key, label in TITLES.items():
        big = key in large
        if big:
            record = large[key]
            model = MODEL.copy()
            context, percent, restart, excerpts = 12288, (3 if key == "stress" else 8), 0, False
            passed, exact, wall = record["passed"], record["exact"], record["wall_s"]
            result = f"{passed}/4 文件通过"
            require(passed == 4, "Update native task details")
        else:
            model = small_model.copy()
            config = results[key,]
            record = small[key]
            context, percent = config["context"], config["percent"]
            restart = config["first_requests"] + 1 if record["extra"] else 0
            excerpts = bool(config["compact_tools"])
            passed, exact, wall = record["after"], record["ticket"], record["seconds"]
            result = f"{passed}/4 文件通过"
            if restart:
                result = f"续做前 {record['before']}/4 → {result}"
            names = ("运费", "预订", "额度", "续约")
            failed = [name for i, name in enumerate(names) if not config["after"] & (1 << i)]
            if failed:
                result += "，" + "、".join(failed) + "未通过"
        rows = [turn(row, big, restart, context) for row in batches[key]]
        require([r["id"] for r in rows] == list(range(1, len(rows) + 1)), "Invalid turn order")
        summaries = [r for r in rows if r["scenario"] == "summary"]
        spent = sum(r["seconds"] for r in summaries)
        focus = max(summaries, key=lambda r: r["seconds"])["id"] if summaries else restart or len(rows)
        ticket = (
            "按格式返回工单号"
            if exact
            else "含工单号，格式未通过"
            if rows[-1]["output_ticket"]
            else "未返回工单号"
        )
        note = f"{result}。{ticket}。总用时 {wall:.2f} 秒，客户端摘要 {len(summaries)} 次"
        if summaries:
            note += f"共 {spent:.2f} 秒"
        note += f"。窗口 {context:,}，客户端阈值 {percent}%（基于 100,000）。"
        if excerpts:
            note += "本次未触发服务端摘录。"
        if percent == 5:
            note += "阈值超过可用输入，仅供实验。"
        plan = dict(
            context=context,
            output=1536,
            prefill=768 if big else 512,
            block=3 if big else 1,
            long_block=2 if big else 1,
            threshold=65536,
            hot_mib=0,
            compact_tools=excerpts,
            cache_edits=big,
        )
        info = dict(
            schema=1,
            id="native-" + key,
            hardware=dict(chip="Apple M4 Max", memory_gib=36, supported=True),
            capacity=3,
            model=model,
            mode="off",
            policy=plan,
            tuned=False,
            budget=layouts_for(model["kv_bytes"], model.get("snapshot_bytes", 0), context, 1536, 0),
            study=dict(native=True, label=label, note=note, metric="seconds", focus=focus),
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
    p.add_argument("--out", type=Path)
    p.add_argument("--open", action="store_true")
    args = p.parse_args()
    data = snapshot()
    for run in (data, *data["alternatives"]):
        print(run["info"]["study"]["label"], run["info"]["study"]["note"])
    if args.out or args.open:
        path = export(data, args.out)
        print(path)
        if args.open:
            import webbrowser

            webbrowser.open(path.as_uri())


if __name__ == "__main__":
    main()
