"""Recompute memory and correctness comparisons from aggregate counters.

All token and tensor equality flags were captured during inference. No
weights, model outputs or handoff contents are required for this replay.
"""

from __future__ import annotations

import json
from statistics import median

from .agent_replay import EVIDENCE, require, table


def branches(root):
    data = table("branches4", "hot_mib policy action", root)
    require(len(data) == 28, "Missing branch checks")
    result = {}
    for budget, treatments in ((180, ("original", "partial")), (190, ("partial", "balance"))):
        actions = (
            "open",
            "side",
            "resume",
            "side2",
            "resume2",
            "retry",
            "isolated" if budget == 180 else "third",
        )
        for key in treatments:
            for action in actions:
                row = data[budget, key, action]
                old = data[budget, treatments[0], action]
                require(
                    row["correct"] and row["same"] and row["input"] == old["input"],
                    "Invalid side branch",
                )
                require(
                    0 <= row["idle_mib"] <= budget and row["reused"] <= row["common"],
                    "Invalid branch size",
                )
                if action in ("third", "isolated", "open"):
                    require(row["reused"] == 0, "Unrelated branch reused")
                if action == "retry":
                    require(row["reused"] == row["input"] - 1, "Retry miss")
            pair = [data[budget, key, a] for a in ("resume", "resume2")]
            result[f"{budget}-{key}"] = dict(
                reused=[r["reused"] for r in pair], new=sum(r["input"] - r["reused"] for r in pair)
            )
    return result


def kernels(root):
    reads = table("keyreads", "group heads bits dtype positions", root)
    layers = table("layers", "group sharedkeys bits", root)
    edits = table("attention4", "path case round retry opt", root)
    require(len(reads) == 232 and len(layers) == 7 and len(edits) == 16, "Incomplete kernel experiment")
    for r in reads.values():
        require(r["scores_equal"] and r["attention_equal"], "QK or AV mismatch")
        require((r["heads"], r["dim"]) in ((24, 256), (32, 128)), "Unknown geometry")
    for r in layers.values():
        require(r["exact"] and r["layers"] == 4, "Invalid partial hybrid check")
        require(r["schema"] < r["log_edit"] < r["restored"], "Unordered hybrid checkpoint")
    for (path, _case, _lap, retry, opt), r in edits.items():
        require(r["cache_ok"] and r["kernel_ok"] and r["stable"], "Kernel not tested")
        require(r["reused"] == (r["input"] - 1 if retry else 0), "Unpaired retry")
        if path == "keys" or not opt:
            require(r["same"] and r["strict"] and r["payload_same"], "Changed real tool action")
    return dict(
        comparisons=len(reads),
        shared_layer_checks=sum(r["comparisons"] for r in layers.values() if r["sharedkeys"]),
        wrong_online_edits=sum(1 - edits["online", "small", 1, i, 1]["strict"] for i in (0, 1)),
        retained_edits=sum(r["strict"] for r in edits.values() if r["path"] == "keys"),
    )


def values(root):
    grid = table("valuereads", "rows group heads bits dtype positions", root)
    edits = table("valueedit4", "case round retry grouped", root)
    require(len(grid) == 560 and len(edits) == 12, "Incomplete AV checks")
    ratios = {}
    for (length, group, h, bits, dt, n), r in grid.items():
        require((h, r["dim"]) in ((24, 256), (32, 128)), "Unsupported AV geometry")
        require(r["scores_equal"] and r["attention_equal"] and r["values_equal"], "AV mismatch")
        require(n <= 131072 and dt in ("float16", "bfloat16") and bits in (4, 8), "Unknown inputs")
        if r["laps"]:
            require(dt == "bfloat16" and r["laps"] == 9 and group in (32, 64), "Invalid timing")
            ratios.setdefault(f"{h}/{length}", []).append(r["mlx_ms"] / r["grouped_ms"])
    require(len(ratios) == 4 and all(len(r) == 12 for r in ratios.values()), "Missing time pairs")
    tps = []
    for opt in (0, 1):
        tokens = seconds = 0
        for lap in (1, 2):
            for retry in range(3):
                row = edits["small", lap, retry, opt]
                require(row["strict"] and row["same"] and row["payload_same"], "Changed tool call")
                require(row["stable"] and row["cache_ok"] and row["kernel_ok"], "AV path missed")
                require(row["reused"] == (row["input"] - 1 if retry else 0), "Unexpected cache hit")
                tokens += row["output"] - 1
                seconds += row["decode_s"]
        tps.append(round(tokens / seconds, 2))
    return dict(checks=len(grid), median={k: round(median(v), 2) for k, v in ratios.items()}, decode=tps)


def terminal(root):
    data = table("terminal", "bits temperature slot enabled", root)
    require(len(data) == 36, "Missing terminal controls")
    restored = 0
    for (bits, temp, slot, active), r in data.items():
        require(r["same"] and r["next_same"], "Changed emitted tokens")
        if active:
            old = data[bits, temp, slot, 0]
            require(old["answer"] == r["answer"] and old["prompt"] == r["prompt"], "Unpaired EOS")
            change = r["resumed"] - old["resumed"]
            require(change >= 0 and bool(change) == bool(r["discarded"]), "EOS payoff mismatch")
            restored += int(change > 0)
    return dict(runs=len(data), positive_pairs=restored)


def precision(root):
    data = table("precision4", "bits group sharedkeys case", root)
    require(len(data) == 160, "Missing format arms")
    result = {}
    for bits, group in ((16, 64), (8, 64), (8, 32), (4, 64), (4, 32)):
        samples = []
        for i in range(1, 9):
            for name in ("retention", "edit"):
                case = f"{name}-{i}"
                a, b = [data[bits, group, on, case] for on in (0, 1)]
                full = data[16, 64, 0, case]
                for k in ("input", "reused", "compacted", "excerpts"):
                    require(a[k] == b[k] == full[k], "Different model inputs")
                for k in ("exact", "output", "tool_rejected", "output_limit", "kv_capacity", "kv_mib"):
                    require(a[k] == b[k], "Inconsistent observed outcome across dispatch paths")
                require(
                    a["grouped_calls"] == 0 and bool(b["grouped_calls"]) == (bits < 16),
                    "Wrong QK dispatch",
                )
                stride = 144 if bits == 16 else 144 * (bits + 32 / group) / 16
                require(abs(a["kv_mib"] - stride * a["kv_capacity"] / 1024) < 0.006, "KV slope mismatch")
                samples.append(a)
        result[f"{bits}g{group}"] = dict(
            retention=sum(r["exact"] for r in samples[::2]),
            edits=sum(r["exact"] for r in samples[1::2]),
            rejected_edits=sum(r["tool_rejected"] for r in samples[1::2]),
            max_kv_mib=max(r["kv_mib"] for r in samples),
        )
    return result


def streamed(root):
    data = table("streamed27", "arm case bits group", root)
    require(len(data) == 20, "Incomplete streamed checks")
    result = {}
    for arm, cases in ((0, ("retention-1", "edit-1")), (1, ("retention-8", "edit-1", "edit-8"))):
        for case in cases:
            base = data[arm, case, 16, 64]
            prefixes = []
            for bits, group in ((16, 64), (8, 64), (4, 64), (4, 32)):
                r = data[arm, case, bits, group]
                require(r["depth"] == 64 and r["prefix_control"] == 8, "Missing layer checks")
                require(r["indent"] == arm and not r["swap_mib"], "Bad streamed arm")
                for k in ("candidate", "input", "excerpts", "batch_s", "peak_mib"):
                    require(r[k] == base[k], "Unpaired streamed paths")
                n = r["greedy_prefix"]
                require(0 <= n <= r["candidate"] and r["nll"] >= 0, "Invalid path")
                require(r["verified"] == (n == r["candidate"]), "Missing EOS agreement")
                prefixes.append(n)
            result[f"{arm}/{case}"] = prefixes
    return result


def analyze(root=EVIDENCE):
    return dict(
        branches=branches(root),
        kernels=kernels(root),
        values=values(root),
        terminal=terminal(root),
        precision=precision(root),
        streamed=streamed(root),
    )


if __name__ == "__main__":
    print(json.dumps(analyze(), indent=2))
