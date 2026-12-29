"""Recompute the small M4 Max agent experiments without loading a model.

The tables contain counts, flags and timings. Token equality was evaluated
in memory at collection time. It cannot be re-established from counters.
"""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

EVIDENCE = Path(__file__).with_name("agent")


def require(ok, why):
    if not ok:
        raise ValueError(why)


def decode(x):
    if not x:
        return None
    try:
        return int(x)
    except ValueError:
        try:
            return float(x)
        except ValueError:
            return x


def table(name, key, root=EVIDENCE):
    with (root / (name + ".csv")).open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    out = {}
    for raw in rows:
        item = {k: decode(v) for k, v in raw.items()}
        require(all(not isinstance(v, float) or math.isfinite(v) for v in item.values()), name)
        if "reused" in item:
            require(0 <= item["reused"] < item["input"], name + " invalid reuse")
        if "decode_s" in item:
            require(
                math.isclose(item["seconds"], item["ttft_s"] + item["decode_s"], abs_tol=2e-5),
                name + " invalid durations",
            )
        idx = tuple(item[k] for k in key.split())
        require(idx not in out, name + " duplicate row")
        out[idx] = item
    return out


def groups(data):
    by = defaultdict(list)
    for k, r in data.items():
        by[k[0]].append(r)
    return by


def sum_field(rows, k):
    return sum(r[k] for r in rows)


def work(rows):
    return sum(r["input"] - r["reused"] for r in rows)


def window_replay(root):
    entries = table("windows", "model max_input mode", root)
    windows = {}
    scenarios = (("qwen4", 7168), ("qwen27", 3584), ("qwen27", 7168), ("qwen27", 28672))
    modes = ("full", "excerpts", "handoff", "combined")
    require(len(entries) == len(scenarios) * len(modes), "Missing replay arms")
    for model, limit in scenarios:
        rows = [entries[model, limit, mode] for mode in modes]
        require(len({r["requested"] for r in rows}) == 1, "Different replay horizon")
        for r in rows:
            require(0 < r["peak"] <= limit, "Window overflow admitted")
            require(0 < r["changed_suffix"] <= r["input_positions"], "Invalid suffix")
            require(r["phases"] <= r["requested"], "Invalid client phase count")
            require(r["overflow"] == (r["phases"] != r["requested"]), "Inconsistent outcome")
            every = r["restart_every"]
            if r["mode"] in {"handoff", "combined"}:
                require(r["rounds"] == 2 * r["requested"], "Incomplete handoff")
                require(r["restarts"] == ((r["phases"] - 1) // every if every else 0), "Restarts")
                require(r["invalidated"] == r["restarts"] // 2, "Lost stale evidence check")
        windows[f"{model}/{limit}"] = {
            "fitted_phases": [r["phases"] for r in rows],
            "handoff_cuts": [r["cuts"] for r in rows[-2:]],
            "input_suffixes": [r["changed_suffix"] for r in rows[-2:]],
        }
    return windows


def analyze(root=EVIDENCE):
    heads = table("tool-decode", "which task lap", root)
    modes = ("base1", "mtp2", "mtp3", "df5", "df8")
    require(len(heads) == 30, "Missing tool comparison")
    for k, r in heads.items():
        ref = heads[("base1", *k[1:])]
        require(r["same"] and r["input"] == r["reused"] + 1, "Unpaired decode")
        require(all(r[f] == ref[f] for f in ("input", "output", "good")), "Different tasks")
    tools = {}
    for mode in modes:
        rs = [heads[mode, t, i] for t in ("read", "ship", "book") for i in (1, 2)]
        tools[mode] = {
            "aggregate_tps": round(sum(r["output"] - 1 for r in rs) / sum_field(rs, "decode_s"), 2),
            "desired_action": sum_field(rs, "good"),
        }

    cuts = table("boundaries", "anchor lap step", root)
    require(len(cuts) == 32, "Missing compaction pair")
    for (_, lap, index), r in cuts.items():
        require(r["exact"] and r["same"], "Output disagreement")
        require(r["input"] == cuts[0, lap, index]["input"], "Changed input count")
    boundaries = {}
    for flag in (0, 1):
        pairs = [[cuts[flag, lap, i] for i in range(1, 9)] for lap in (1, 2)]
        boundaries[flag] = {
            "new_per_lap": [work(rs) for rs in pairs],
            "elapsed_per_lap": [round(sum_field(rs, "seconds"), 3) for rs in pairs],
            "seconds": round(sum(sum_field(rs, "seconds") for rs in pairs), 3),
            "correct": sum(sum_field(rs, "exact") for rs in pairs),
        }

    growth = table("kv", "bits phase_index retry", root)
    require(len(growth) == 18, "Missing KV example")
    for (_bits, phase, retry), r in growth.items():
        require(r["correct"] and r["matched"] and r["agrees_with_dense"], "KV probe failed")
        require(r["input"] == growth[16, phase, retry]["input"], "Unmatched history")
        # The original 4-bit run at phase 3 held an extra live state
        # beyond EOS. Preserve that cost in the archived measurements.
        require(
            math.isclose(r["cache_mib"], r["kv_mib"] + r["recurrent_mib"], abs_tol=0.02), "Cache total"
        )
    kv = {b: [growth[b, j, 0]["kv_mib"] for j in (1, 2, 3)] for b in (16, 8, 4)}

    runs = table("handoff", "variant stage", root)
    handoff = {}
    for method, rows in groups(runs).items():
        require([r["stage"] for r in rows] == list(range(1, 1 + len(rows))), "Stages not sequential")
        require(len(rows) == (2 if str(method).startswith("4b") else 4), "Incomplete run")
        handoff[method] = dict(
            completed=sum_field(rows, "passed"),
            requests=sum_field(rows, "requests"),
            cuts=rows[-1]["cuts"],
            new=work(rows),
            output=sum_field(rows, "output"),
            seconds=round(sum_field(rows, "seconds"), 3),
            peak_cache_mib=max(r["cache_mib"] for r in rows),
        )

    switch = table("switch", "variant action", root)
    require(all(r["valid"] for r in switch.values()), "Failed continuity check")
    resumes = {}
    for name in ("off", 320, 896, "4b-off", "4b-on"):
        require(switch[name, "isolated"]["reused"] == 0, "Project isolation")
        require(len(groups(switch)[name]) == 7, "Incomplete switch suite")
        rs = [switch[name, tag] for tag in ("return", "resume")]
        if name in ("off", "4b-off"):
            # A same-project detour still has a short shared opening on
            # full-attention models, even with the idle pool disabled.
            require(
                rs[0]["reused"] == 0 and rs[1]["reused"] <= switch[name, "side"]["input"], "Cold return"
            )
        else:
            require(all(r["reused"] == r["input"] - 1 for r in rs), "Wrong branch")
        resumes[name] = [r["ttft_s"] for r in rs]

    forks = table("fork", "allow_inspect same cancel", root)
    require(len(forks) == 4 and all(row["intact"] for row in forks.values()), "Interrupted state")
    for r in forks.values():
        if not r["same"]:
            require(r["side_reused"] == 0 and not r["shared_fork"], "Cross-project reuse")

    ssd = table("restart", "model case", root)
    disk = {}
    for size in ("4b", "27b"):
        append, restore, cold = (ssd[size, k] for k in ("rewind", "restore", "cold"))
        require(not cold["restored"] and restore["parts"] == 2, "Invalid chain scope")
        require(all(r["exact"] and not r["errors"] for r in (append, restore, cold)), "SSD output")
        disk[size] = dict(
            rows=append["rows"],
            restored=restore["restored"],
            input=restore["input"],
            written_mib=append["saved_mib"],
            full_mib=cold["saved_mib"],
            stable=bool(append["stable"]),
        )

    result = table("client-result", "variant", root)
    cli = {}
    for method, rows in groups(table("client", "variant turn", root)).items():
        total = result[method,]
        summaries = [r for r in rows if r["action"] == "summary"]
        require(sum_field(rows, "read") == 5 and sum_field(rows, "edit") == 4, "Different task")
        require(len(summaries) == total["cuts"], "Missing summary turn")
        cli[method] = dict(
            passed=total["passed"],
            exact=bool(total["exact"]),
            ticket=bool(total["contains_ticket"]),
            summary_s=round(sum_field(summaries, "seconds"), 3),
            summary_tokens=sum_field(summaries, "output"),
            cap_hits=sum(r["finish"] == "length" for r in summaries),
            wall_s=total["wall_s"],
        )
    return dict(
        tools=tools,
        boundaries=boundaries,
        kv_mib=kv,
        handoff=handoff,
        resume_ttft_s=resumes,
        forks_passed=sum_field(forks.values(), "valid"),
        disk=disk,
        client=cli,
        tokenizer_windows=window_replay(root),
    )


if __name__ == "__main__":
    print(json.dumps(analyze(), indent=2))
