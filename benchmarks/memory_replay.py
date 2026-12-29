"""Recompute memory and correctness comparisons from aggregate counters.

All token and tensor equality flags were captured during inference. No
weights, model outputs or handoff contents are required for this replay.
"""

from __future__ import annotations

import json
from statistics import mean, median

from .agent_replay import EVIDENCE, require, sum_field, table, work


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


def shapes(root):
    rows = table("shapes27", "indent case partition", root)
    require(len(rows) == 36, "Missing fresh-partition controls")
    hidden_changes = verified = positions = changes = 0
    for indent, count in ((0, 4), (1, 8)):
        for i in range(1, count + 1):
            key = f"edit-{i}"
            base = rows[indent, key, "tail"]
            for partition in ("tail", "fork", "small"):
                r = rows[indent, key, partition]
                require(
                    r["depth"] == 64 and r["prefix_control"] == 8 and r["swap_mib"] == 0,
                    "Invalid layer walk",
                )
                require(r["bits"] == 16 and r["group"] == 64, "Changed precision")
                for field in ("input", "candidate", "excerpts", "peak_mib"):
                    require(base[field] == r[field], "Unmatched controls")
                step = 256 if partition == "small" else 512
                expected = (r["input"] - 128 + step - 1) // step + 1 + (partition == "fork")
                require(r["prefill_chunks"] == expected, "Wrong final chunk")
                require(
                    0 <= r["greedy_prefix"] <= r["candidate"]
                    and r["verified"] == (r["greedy_prefix"] == r["candidate"]),
                    "Invalid greedy prefix",
                )
                require(
                    0 <= r["pick_diffs"] <= r["candidate"] and r["max_hidden_delta"] >= 0,
                    "Unexpected numerical comparison",
                )
                if partition == "tail":
                    require(
                        r["same_hidden"] and not r["pick_diffs"] and not r["max_hidden_delta"],
                        "Inconsistent reference",
                    )
                    if indent:
                        positions += r["candidate"]
                else:
                    hidden_changes += int(not r["same_hidden"])
                    changes += r["pick_diffs"]
                if indent:
                    verified += r["verified"]
                else:
                    require(r["greedy_prefix"] == 15, "Lost the alternate syntax control")
    return dict(
        verified=verified, positions=positions, changed_hidden=hidden_changes, changed_picks=changes
    )


def checked_path(path, peer, positions, excerpts):
    require(path["input"] == positions and path["excerpts"] == excerpts, "Wrong probe input")
    require(all(path[k] == peer[k] for k in ("batch", "candidate")), "Unpaired probe")
    require(path["depth"] == 64 and path["prefix_control"] == 8, "Missing hybrid controls")
    require(path["bits"] == 16 and not path["swap_mib"], "Invalid native probe")
    require(0 <= path["greedy_prefix"] <= path["candidate"] and path["nll"] >= 0, "Invalid path")
    require(path["verified"] == (path["greedy_prefix"] == path["candidate"]), "Wrong match")
    return path["verified"]


def receipts(root):
    runs = table("receipts4", "case arm", root)
    layout = table("loglayout27", "case arm", root)
    paths = table("logpaths27", "case arm", root)
    generated = table("bilingual27", "case arm", root)
    require(len(generated) == 2, "Missing free generation")
    require(len(paths) == 16, "Missing hybrid paths")
    indexes = table("rangeindex", "lines", root)
    cases = {name for name, _ in runs}
    require(len(cases) == 8 and len(runs) == 24 and runs.keys() == layout.keys(), "Missing log arms")
    for r in indexes.values():
        require(r["identical"] and r["excerpts"] == 18 and r["laps"] == 11, "Cursor mismatch")
    require(set(indexes) == {(25,), (250,), (1000,)}, "Missing cursor test")
    result = {}
    for arm in ("full", "first", "selected"):
        a = [runs[k, arm] for k in cases]
        b = [layout[k, arm] for k in cases]
        for x, y in zip(a, b, strict=True):
            for field in ("decision", "result", "cuts", "excerpts"):
                require(x[field] == y[field], "Different log layout")
            require(x["cuts"] == (0 if arm == "full" else 3), "Unexpected cut")
            require(x["excerpts"] == 2 * x["cuts"], "Unexpected excerpt count")
            require(x["output"] > 0 and x["exact"] in (0, 1), "Missing output")
        result[arm] = dict(
            both=sum(x["decision"] and x["result"] for x in a),
            answers4=sum(x["exact"] for x in a),
            tokens4=sum(x["input"] for x in a),
            tokens27=sum(x["input"] for x in b),
        )
        if arm == "full":
            continue
        n = 0
        for row in b:
            path = paths[row["case"], arm]
            peer = paths[row["case"], "first"]
            n += checked_path(path, peer, row["input"], row["excerpts"])
        result[arm]["paths27"] = n
        free = generated["bilingual", arm]
        fixed = paths["bilingual", arm]
        require(free["eos"] and 0 < free["output"] <= 10 and free["paths"] == 2, "Missing EOS")
        require(all(free[k] == fixed[k] for k in ("input", "depth", "prefix_control")), "Wrong model")
        require(free["token_match"] == fixed["verified"] and not free["swap_mib"], "Decode mismatch")
        result[arm]["bilingual"] = [free[k] for k in ("contains_target", "contains_status", "exact")]
    return result


def turnback(root):
    data = table("turnback4", "lap keep phase", root)
    require(len(data) == 20, "Missing turnback comparison")
    result = {}
    for keep in (0, 1):
        new, first = [], []
        for lap in (0, 1):
            for phase in ("cut", "open", "side", "return", "retry"):
                r = data[lap, keep, phase]
                require(r["exact"] and 0 <= r["idle_mib"] <= 512, "Invalid answer or idle allocation")
                require(0 < r["ttft_s"] <= r["seconds"], "Inconsistent decode")
                if phase in ("return", "retry"):
                    require(r["same"], "Return answer changed")
                else:
                    ref = data[lap, 0, phase]
                    require(all(r[k] == ref[k] for k in ("input", "excerpts")), "Unpaired history")
            back = data[lap, keep, "return"]
            require(back["hot_hit"] and data[lap, keep, "retry"]["reused"] == back["input"] - 1, "Miss")
            if keep:
                require(back["input"] == data[lap, keep, "open"]["input"], "Changed rendering")
            new.append(back["input"] - back["reused"])
            first.append(back["ttft_s"])
        result["saved" if keep else "single"] = dict(new=new, first=first)
    return result


def bridges(root):
    rows = table("bridges4", "bits lap live", root)
    require(len(rows) == 12, "Missing paired SSD reads")
    result = {}
    for bits in (16, 8, 4):
        for lap in (0, 1):
            base, live = (rows[bits, lap, on] for on in (0, 1))
            for on, r in enumerate((base, live)):
                require(r["same_ids"] and r["peak_pressure"] == 1 and not r["swap_mib"], "Unstable load")
                require(r["disk_parts"] == 2 and r["disk_skipped_parts"] == on, "Bad ancestry")
                require(0 < r["disk_s"] < r["ttft_s"], "Invalid snapshot timing")
                require(0 <= r["disk_live"] <= r["reused"] - r["disk_delta"], "Oversized prefix")
                require(r["disk_live"] == 767 * on, "Wrong source boundary")
                require(
                    all(r[k] == base[k] for k in ("input", "reused", "disk_delta")), "Changed source"
                )
                require(
                    abs(r["disk_mib"] + r["disk_avoided_mib"] - base["disk_mib"]) < 0.016, "Bad size"
                )
        result[bits] = {
            k: [round(mean(rows[bits, lap, on][k] for lap in (0, 1)), 5) for on in (0, 1)]
            for k in ("disk_mib", "disk_s", "ttft_s")
        }
    return result


def mixed(root):
    rows = table("mixed512", "model mode eager", root)
    require(len(rows) == 6, "Incomplete 512-phase replay")
    result = {}
    for model in ("qwen4", "qwen27"):
        suffixes, cuts = [], []
        for mode, eager in (("handoff", 0), ("combined", 1), ("combined", 0)):
            r = rows[model, mode, eager]
            require(r["phases"] == r["requested"] == 512 and r["rounds"] == 1024, "Lost a phase")
            require(r["restarts"] == 31 and r["invalidated"] == 15 and r["restart_every"] == 16, "Drift")
            require(0 < r["peak"] <= r["max_input"] == 7168 and not r["overflow"], "Oversized input")
            require(0 < r["changed_suffix"] <= r["input_positions"], "Invalid suffix")
            cuts.append(r["cuts"])
            suffixes.append(r["changed_suffix"])
        result[model] = dict(suffixes=suffixes, cuts=cuts)
    return result


def cold_cuts(root):
    rows = table("coldcuts4", "bits group aligned step mode", root)
    configs = ((16, 64, 0), (8, 64, 0), (4, 64, 0), (4, 64, 1), (4, 32, 0))
    result = {}
    require(len(rows) == 8 * len(configs), "Wrong number of SSD excerpt trials")
    for bits, group, aligned in configs:
        outputs, exact, restored, pairs = [], [], [], []
        for step in (4, 6):
            a, cold, b, other = [
                rows[bits, group, aligned, step, mode]
                for mode in ("uninterrupted", "control", "restored", "other")
            ]
            require(
                all(x["ttft_s"] >= x["disk_s"] >= 0 and x["output"] > 0 for x in (a, cold, b, other)),
                "Invalid cold restore measurements",
            )
            require(a["same_input"] == a["same_output"] == 1, "Missing reference")
            require(
                b["same_input"] == b["restored"] == 1
                and b["input"] == a["input"]
                and b["excerpts"] == a["excerpts"],
                "Lost excerpt positions",
            )
            require(b["disk"] == b["reused"] > 0 and not a["disk"], "Not a disk restore")
            require(not aligned or b["reused"] % 512 == 0, "Wrong page boundary")
            for x in (cold, other):
                require(
                    not any(x[k] for k in ("same_input", "restored", "disk", "reused")),
                    "Unexpected cross-session hit",
                )
            if b["same_output"]:
                require((b["exact"], b["output"]) == (a["exact"], a["output"]), "Output mismatch")
            outputs.append(b["same_output"])
            exact.append(b["exact"])
            restored.append(b["reused"])
            pairs.append([round(x["ttft_s"], 3) for x in (cold, b)])
        result[f"{bits}/{group}/{aligned}"] = dict(
            equal=sum(outputs), correct=sum(exact), disk=restored, worker_s=pairs
        )
    return result


def yield_idle(root):
    data = table("yield_idle", "model", root)
    require(set(data) == {("qwen4",), ("qwen27",)}, "Missing idle release")
    result = {}
    for (name,), r in data.items():
        require(r["reloads"] == r["cold_rejections"] == r["hot_hits"] == 2, "Unexpected loads")
        require(r["resident_rejections"] == 3 and r["correct"] == 7, "Missing return")
        require(r["reserve_mib"] == r["hot_mib"] == 1024, "Wrong memory limit")
        require(
            r["input"] - 1 == r["reused"] == r["return1"] == r["active"] == r["return2"],
            "Unloaded too soon",
        )
        require(r["after_wake_reused"] == 0 and r["live_mib"] < 64, "State survived release")
        require(r["idle_release_s"] < 20 and r["freed_mib"] > 1024, "Idle release failed")
        require(r["timing_unstable"] or (not r["swap_mib"] and r["peak_pressure"] == 1), "Pressure")
        require(r["timing_unstable"] == (name == "qwen27") and r["swap_mib"] == 0, "Missing warning")
        result[name] = {k: r[k] for k in ("idle_release_s", "freed_mib", "live_mib", "correct")}
    return result


def wake_warning(root):
    row = table("wake_warning", "model", root)["qwen27",]
    require(0 < row["evaluated"] < row["layers"] == 64, "Load did not stop early")
    require(row["status"] == 429 and row["counts"] == 2 and not row["jobs"], "Lost CPU endpoint")
    require(row["input"] > 0 and row["added_mib"] > 1024 and row["remaining_mib"] < 64, "Live model")
    require(row["peak_pressure"] == 1 and row["swap_mib"] == 0 and not row["timing_unstable"], "VM")
    return {k: row[k] for k in ("evaluated", "status", "added_mib", "remaining_mib")}


def admission(root, *, parked=False):
    rows = table("parked_admission" if parked else "admission", "model", root)
    require(set(rows) == {("qwen4",), ("qwen27",)}, "Missing admission control")
    report = {}
    for (name,), r in rows.items():
        require(r["reloads"] == r["cold_rejections"] == 1, "Unexpected load")
        require(r["resident_rejections"] == (3 if parked else 1), "Wrong resident guard")
        require(
            r["reserve_mib"] == 1024 and r["correct"] == (6 if parked else 2), "Missing retry or margin"
        )
        if parked:
            require(r["hot_hits"] == 2 and r["hot_mib"] == 1024, "Another branch was activated")
            require(r["reused"] == r["return1"] == r["active"] == r["return2"], "Parked state lost")
        require(r["reused"] == r["input"] - 1 and not r["swap_mib"], "Damaged state")
        require(r["wake_mib"] > r["fresh_mib"] > r["applied_mib"] > r["reserve_mib"], "Invalid floor")
        require(r["fresh_mib"] - r["applied_mib"] == r["credited_mib"], "Incorrect page credit")
        require(r["timing_unstable"] or r["peak_pressure"] == 1, "Unmarked memory pressure")
        report[name] = dict(preserved=r["reused"], credit_mib=r["credited_mib"])
    return report


def standby(root):
    rows = table("standby4", "order index", root)
    require(len(rows) == 18, "Missing standby requests")
    arrivals = {s: [[], []] for s in (0, 1)}
    freed, remaining, counts = [], [], 0
    for order, disk in enumerate((1, 0, 0, 1, 1, 0), 1):
        for index in range(3):
            r = rows[order, index]
            wakes = index + int(order > 4)
            require(r["ssd"] == disk and r["start_cold"] == (order > 4), "Changed arm")
            require(r["exact"] and r["bits"] == 16 and r["reloads"] == wakes, "Failed to wake")
            require(r["preflights"] == 3 * int(wakes > 0), "Unexpected CPU probes")
            require(r["queue_s"] >= 0 and 0 < r["ttft_s"] <= r["wall_s"], "Bad service timer")
            require(not r["preflights"] or r["count_s"] > 0, "Missing CPU probe timing")
            counts += r["preflights"]
            if not index:
                require(not r["reused"] and r["freed_mib"] is None, "Unexpected first load hit")
                continue
            require(r["reused"] == (1434, 2401)[index - 1] * disk, "Invalid disk position")
            require(r["freed_mib"] > 0 and 0 <= r["idle_mib"] < 64, "Live buffers after close")
            freed.append(r["freed_mib"])
            remaining.append(r["idle_mib"])
            delay = r["queue_s"] + r["ttft_s"]
            require(delay <= r["wall_s"] + 0.001, "First token later than client completion")
            if order <= 4:
                arrivals[disk][index - 1].append(round(delay, 3))
    return dict(
        completed=len(rows),
        unloads=len(freed),
        probes=counts,
        freed_mib=[min(freed), max(freed)],
        idle_mib=max(remaining),
        generation_s=arrivals,
    )


def wake(root):
    rows = table("wake4", "order index", root)
    require(len(rows) == 24, "Missing cold-wake trials")
    summary = {}
    for mode, orders in (("fresh", (3, 4, 5, 6)), ("reuse", (1, 2, 7, 8))):
        waits, starts, retry = [], [], []
        for order in orders:
            disk = order in (2, 3, 6, 7)
            for i, n in enumerate((1562, 2529, 2529)):
                row = rows[order, i]
                require(row["bits"] == 16 and row["ssd"] == disk, "Wrong arm")
                require(row["start_cold"] and row["reloads"] == i + 1, "Wrong wakes")
                require(row["host_reuses"] == (i + 1) * (mode == "reuse"), "Tokenization policy")
                require(row["input"] == n and row["preflights"] == 3, "Wrong probes")
                require(row["count_s"] > 0 and row["excerpts"] == 2, "Missing CPU counts")
                require(row["exact"] and row["output"] == 8, "Unexpected answer")
                require(row["reused"] == (0, 1434, 2401)[i] * disk, "Unexpected disk restore")
                if i:
                    require(row["freed_mib"] > 0 and row["idle_mib"] == 0, "Failed unload")
                wait, startup = row["queue_s"], row["startup_s"]
                first = wait + row["ttft_s"]
                require(0 < startup <= wait < first <= row["wall_s"] + 0.001, "Invalid clocks")
                waits.append(wait)
                starts.append(startup)
                if disk and i == 2:
                    retry.append(round(first, 3))
        summary[mode] = dict(
            completed=len(waits),
            wait_ms=round(1000 * median(waits), 1),
            load_ms=round(1000 * median(starts), 1),
            retry_s=retry,
        )
    return summary


def trim_wakes(root):
    rows = table("trim_wakes4", "order index", root)
    require(len(rows) == 12, "Missing trim trials")
    result = {}
    for mode, orders in (("fresh", (2, 3)), ("ssd", (1, 4))):
        disk = mode == "ssd"
        first = [[], [], []]
        for order in orders:
            for i, n in enumerate((2903, 3091, 3091)):
                row = rows[order, i]
                require(row["bits"] == 16 and row["ssd"] == disk and row["start_cold"], "Wrong mode")
                require(row["host_reuses"] == row["reloads"] == i + 1, "Missing cold start")
                require(row["input"] == n and row["preflights"] == 3, "Counter mismatch")
                require(row["excerpts"] == (13 if not i else 14), "Missing excerpt")
                require(row["symbol_lines"] == 1 and row["trimmed_excerpts"] == 11, "Retention")
                require(row["trim_saved"] == 693 * (not i), "Double-counted savings")
                require(row["exact"] and row["output"] == 4, "Unexpected answer")
                require(row["disk_parts"] == i * disk, "Missing segment")
                require(row["reused"] == (0, 1951, 2963)[i] * disk, "Wrong restore")
                require(row["disk_root_saved"] == 1951 * disk * (not i), "Missed tool fork")
                if i:
                    require(row["freed_mib"] > 0 and row["idle_mib"] == 0, "Failed unload")
                t = row["queue_s"] + row["ttft_s"]
                require(0 < row["startup_s"] <= row["queue_s"] < t <= row["wall_s"] + 0.001, "Clock")
                first[i].append(round(t, 4))
        result[mode] = dict(cold_s=first[0], append_s=first[1], retry_s=first[2])
    return result


def branch_encoding(root):
    rows = table("branch_encoding", "model rows case", root)
    require(len(rows) == 16, "Missing tokenizer detour measurements")
    summary = {}
    for model in ("qwen4", "qwen27"):
        for size in (144, 620):
            for case in ("retry", "prepend", "replace", "move"):
                r = rows[model, size, case]
                require(r["exact"] and r["repeats"] == 12, "Check full token identity")
                require(0 < r["skipped"] <= r["input"] and 0 < r["charged"] < 2**20, "Bad index")
                if case == "retry":
                    require(r["skipped"] == r["input"], "Missed a retry")
                require(min(r["original_ms"], r["parked_ms"]) > 0, "Missing CPU timing")
                summary[f"{model}/{size}/{case}"] = [r["original_ms"], r["parked_ms"]]
    return summary


def client_windows(root):
    """Check every request, including the turns which generate a summary."""
    rows = table("client_windows", "client early", root)
    require(len(rows) == 4, "Missing client controls")
    report = {}
    for client, reads in (("claude", 8), ("codex", 10)):
        peaks = []
        misses = []
        control = rows[client, 0]
        for early in (0, 1):
            row = rows[client, early]
            require(row["verified_reads"] == reads, "Different work across client runs")
            require(
                row["context"] == control["context"] > row["reserve"]
                and row["reserve"] == control["reserve"] > 0,
                "Unequal window budgets",
            )
            n = [int(t) for t in row["positions"].split()]
            require(len(n) == reads + row["cuts"] + 1 and min(n) > 0, "Missing request")
            require(
                0 < row["cuts"] <= row["resumes"] <= reads
                if early
                else row["cuts"] == row["resumes"] == 0,
                "Incomplete handoff check",
            )
            peaks.append(max(n))
            misses.append(sum(v + row["reserve"] > row["context"] for v in n))
        require(misses[0] and not misses[1], "Unexpected client fit")
        report[client] = dict(peaks=peaks, oversized=misses, cuts=rows[client, 1]["cuts"])
    return report


def location_answers(root):
    rows = table("locations", "case arm", root)
    paths = table("locations_paths27", "case arm", root)
    free = table("locations_free27", "case arm", root)
    cases = {"python-line", "js-line", "env-line", "yaml-line"}
    require(len(rows) == 3 * len(cases) and len(paths) == 2 * len(cases), "Missing location arms")
    require(free.keys() == paths.keys(), "Incomplete free pairs")
    for key, r in free.items():
        pair = free[r["case"], "base"]
        require(r["input"] == paths[key]["input"] and r["paths"] == 2, "Location inputs changed")
        require(r["depth"] == 64 and r["prefix_control"] == 8, "Missing free layer checks")
        require(0 < r["peak_mib"] <= 4096 and not r["swap_mib"], "Unstable free pair")
        require(0 < r["elapsed"] == pair["elapsed"], "Pair was run separately")
        require(r["eos"] and 0 < r["output"] <= 10, "Truncated free answer")
        require(r["token_match"] == paths[key]["verified"], "Path disagrees with free decode")
        require(r["exact"] in (0, 1) and r["exact"] >= r["token_match"], "Invalid exact answer")
    report = {}
    for arm in ("full", "base", "symbols"):
        group = [rows[n, arm] for n in sorted(cases)]
        for r in group:
            require(r["cuts"] == (0 if arm == "full" else 3), "Missing compaction")
            require(r["excerpts"] == 2 * r["cuts"], "Wrong excerpt count")
            require(r["value_visible"] == (arm != "base") and r["stale_visible"], "Invalid decoy")
            require(not r["symbol_lines"] and r["source_lines"] == (arm == "symbols"), "Wrong match")
            require(r["exact4"] in (0, 1) and 0 < r["output4"] <= 32 and r["seconds4"] > 0, "Bad reply")
            for k in ("input4", "input27"):
                require(0 < r[k] <= (16384 if arm == "full" else 4096) - 512, "Input exceeds budget")
        report[arm] = {k: sum(r[k] for r in group) for k in ("input4", "input27", "exact4")}
        if arm != "full":
            report[arm]["exact27"] = sum(free[n, arm]["exact"] for n in cases)
            report[arm]["paths27"] = sum(
                checked_path(
                    paths[r["case"], arm], paths[r["case"], "base"], r["input27"], r["excerpts"]
                )
                for r in group
            )
    return report


def native_locations(root):
    rows = table("locations_native", "model verified_reads", root)
    require(len(rows) == 4, "Expected short and long native transcripts for both tokenizers")
    report = {}
    for (model, count), row in rows.items():
        require(model in ("qwen4", "qwen27") and count in (8, 64), "Unknown Read control")
        require(
            row["unique_rows"] == row["required_rows"] == count * row["rows_per_file"], "Missing input"
        )
        require(row["peak"] <= 32768 - 4096 and not row["overflows"], "Invalid prompt budget")
        require(row["complete"] and not row["cuts"], "Client did not retain the test fixture")
        require(row["peak_excerpts"] == row["cited"] == (6 if count == 8 else 63), "Missing location")
        require(row["retained"] == row["cited"] and not row["previous"], "Unpaired Read control")
        require(row["advances"] == (3 if count == 8 else 63), "Cut schedule")
        require(bool(row["trimmed"]) == bool(row["trim_saved"]) == (count == 64), "Unexpected trim")
        require(row["added"] == row["final_delta"] * row["cited"], "Unexpected position total")
        report[f"{model}/{count}"] = [row["previous"], row["retained"], row["final_delta"]]
    return report


def symbol_answers(root):
    rows = table("symbol_answers", "case arm", root)
    paths = table("symbol_paths27", "case arm", root)
    names = {"python", "json", "yaml", "cn", "cli", "call", "prose", "marked"}
    require(len(rows) == 3 * len(names), "Incomplete field probes")
    require(len(paths) == 2 * len(names), "Incomplete 27B field paths")
    for batch in (0, 1):
        cohort = [r for r in paths.values() if r["batch"] == batch]
        require(len(cohort) == 8, "Missing paired cohort")
        require(
            all(0 < r["peak_mib"] <= 4096 and r["candidate"] == 4 for r in cohort), "Invalid field probe"
        )
    report = {}
    for arm in ("full", "base", "symbols"):
        group = [rows[n, arm] for n in sorted(names)]
        for row in group:
            whole = arm == "full"
            require(row["cuts"] == (0 if whole else 3), "Wrong number of cuts")
            require(row["excerpts"] == 2 * row["cuts"], "Wrong number of tool results")
            require(row["stale_visible"] == int(whole), "Unexpected old value")
            require(row["value_visible"] in (0, 1) and 0 <= row["symbol_lines"] <= 1, "Invalid match")
            require(row["exact4"] in (0, 1) and 0 < row["output4"] <= 32, "Missing answer")
            for model in ("input4", "input27"):
                require(0 < row[model] <= (16384 if whole else 4096) - 512, "Field input exceeds budget")
                if arm == "symbols":
                    require(row[model] >= rows[row["case"], "base"][model], "Unexpected input reduction")
        report[arm] = {
            k: sum(x[k] for x in group)
            for k in ("input4", "input27", "value_visible", "symbol_lines", "exact4")
        }
        if arm != "full":
            report[arm]["paths27"] = sum(
                checked_path(
                    paths[x["case"], arm], paths[x["case"], "base"], x["input27"], x["excerpts"]
                )
                for x in group
            )
    return report


def symbol_cli(root):
    """Compare literal retention, not generated answers or accelerator work."""
    rows = table("symbol_cli", "verified_reads early excerpts focus", root)
    require(len(rows) == 12, "Missing tool-reading control")
    report = {}
    for count in (8, 24):
        group = {}
        for key, (early, excerpts, focus) in {
            "uncut": (0, 0, 0),
            "client": (1, 0, 0),
            "tools": (0, 1, 0),
            "both": (1, 1, 0),
            "symbols": (0, 1, 1),
            "all": (1, 1, 1),
        }.items():
            row = rows[count, early, excerpts, focus]
            ns = [int(t) for t in row["positions"].split()]
            require(len(ns) == count + 1 + row["cuts"] and min(ns) > 0, "Incomplete CLI sequence")
            require(
                0 < row["cuts"] <= row["resumes"] <= count
                if early
                else row["cuts"] == row["resumes"] == 0,
                "Inconsistent summary count",
            )
            require(
                0 < row["advances"] <= count and 0 < row["peak_excerpts"] < count
                if excerpts
                else row["advances"] == row["peak_excerpts"] == 0,
                "Unexpected excerpt count",
            )
            require(max(ns) <= row["suffix"] <= sum(ns), "Impossible changed prefix accounting")
            missed = sum(n + 4096 > 32768 for n in ns)
            require(bool(missed) == (key == "uncut"), "Check input budget")
            require(row["decision"] == 1 and row["detail"] in (0, 1), "Missing retained evidence")
            group[key] = dict(
                peak=max(ns),
                oversized=missed,
                client=row["cuts"],
                server=row["advances"],
                suffix=row["suffix"],
                port=row["detail"],
            )
        report[count] = group
    return report


def window_requests(r):
    ok = [int(n) for n in str(r["admitted"]).split()]
    refused = [int(n) for n in str(r["refused"] or "").split()]
    require(min(ok) > 0 and max(ok) <= 32768 - 4096, "Bad accepted request")
    require(all(n + 4096 > 32768 for n in refused), "Bad rejection")
    require(0 <= r.get("summary_errors", 0) <= r["rejections"] == len(refused), "Missing context error")
    require(max(ok) <= r["suffix"] <= sum(ok), "Impossible suffix total")
    require(0 <= r["cuts"] < len(ok), "Invalid client summaries")
    return ok, refused


def client_timing(root):
    rows = table("client_timing", "layout pct", root)
    require(len(rows) == 14, "Missing client controls")
    result = {}
    for name, files, lines in (("large", 64, 46080), ("mixed", 96, 35568), ("burst", 80, 31184)):
        group = {}
        for pct in (0, 22, 32, 36, 40, 44) if name == "large" else (0, 22, 36, 40):
            r = rows[name, pct]
            ok, refused = window_requests(r)
            require(r["files"] == files and r["required_rows"] == lines, "Wrong fixture")
            require(len(ok) == r["verified_reads"] + 1 + r["cuts"], "Missing read request")
            require(0 <= r["full_files"] <= r["verified_reads"] <= files, "Invalid source coverage")
            require(0 <= r["unique_rows"] <= lines, "Invalid row count")
            require(r["peak_attempt"] == max(ok + refused), "Invalid peak")
            done = r["exit_code"] == 0 and r["full_files"] == files and r["unique_rows"] == lines
            require(bool(r["complete"]) == done, "Invalid completion")
            group[pct] = dict(
                passed=bool(done and r["decision"] and r["detail"]),
                files=r["full_files"],
                summaries=r["cuts"],
                overflows=len(refused),
                headroom=32768 - 4096 - r["peak_attempt"],
                changed=r["suffix"],
            )
        result[name] = group
    return result


def enforced_windows(root):
    """Requests the real Read client saw rejected, including summary calls."""
    rows = table("enforced_windows", "files rows_per_file early excerpts trim", root)
    require(len(rows) == 20, "Missing enforced client controls")
    report = {}
    for count in (24, 64):
        for lines in (380, 720):
            group = {}
            for arm, flags in {
                "default": (0, 0, 0),
                "early": (1, 0, 0),
                "symbols": (0, 1, 0),
                "both": (1, 1, 0),
                "trim": (0, 1, 1),
            }.items():
                r = rows[count, lines, *flags]
                ok, refused = window_requests(r)
                require(0 <= r["full_files"] <= r["tails_received"] <= count, "Bad read coverage")
                require(
                    r["full_files"] * lines <= r["unique_rows"] <= r["required_rows"] == count * lines,
                    "Impossible source row count",
                )
                require(not r["finished"] or r["exit_code"] == 0, "Unsuccessful exit")
                complete = (
                    r["finished"]
                    and r["verified_reads"] == count == r["full_files"]
                    and len(ok) == count + 1 + r["cuts"]
                )
                require(bool(r["complete"]) == bool(complete), "Incorrect completion flag")
                require(0 <= r["advances"] <= len(ok) * flags[1], "Unrequested excerpt")
                require(0 <= r["trimmed"] <= (count - 3) * flags[2], "Unrequested trim")
                require(
                    bool(r["trims"]) == bool(r["trimmed"]) == bool(r["trim_saved"]),
                    "Missing second-stage accounting",
                )
                group[arm] = dict(
                    files=r["full_files"],
                    rows=r["unique_rows"],
                    passed=bool(complete and r["decision"] and r["detail"]),
                    errors=len(refused),
                    summaries=r["cuts"],
                    summary_errors=r["summary_errors"],
                    peak=max(ok + refused),
                    trim_saved=r["trim_saved"],
                )
            report[f"{count}x{lines}"] = group
    return report


def trim_answers(root):
    rows = table("trim_answers", "case arm", root)
    paths = table("trim_paths27", "case arm", root)
    require(len(paths) == len(rows) == 16 and rows.keys() == paths.keys(), "Incomplete long controls")
    report = {}
    for arm in ("symbols", "trim"):
        trimmed = arm == "trim"
        series = [r for r in rows.values() if r["arm"] == arm]
        require(len(series) == 8, "Wrong control size")
        matches = 0
        for x in series:
            case = x["case"]
            ref = rows[case, "symbols"]
            path = paths[case, arm]
            require(0 < path["peak_mib"] <= 4096 and path["candidate"] == 4, "Unexpected probe")
            require(x["logs"] == 14 and x["excerpts"] == 13, "Unexpected trace")
            require(x["cuts4"] == x["cuts27"] == 9, "Unexpected cuts")
            require(
                not x["stale_visible"] and x["value_visible"] == ref["value_visible"], "Evidence drift"
            )
            require(0 < x["output4"] <= 32 and x["seconds4"] > 0 and x["exact4"] in (0, 1), "Bad decode")
            for name in ("4", "27"):
                n = x["input" + name]
                require(0 < n <= 4096 - 32 and (n <= 4096 - 512) == trimmed, "Wrong reserve")
                saved = x["extra_saved" + name]
                require(
                    0 <= x["trimmed" + name] <= 11 and bool(x["trimmed" + name]) == trimmed, "Bad cut"
                )
                require(saved == ref["input" + name] - n and bool(saved) == trimmed, "Wrong savings")
            matches += checked_path(path, paths[case, "symbols"], x["input27"], x["excerpts"])
        report[arm] = dict(
            positions4=sum_field(series, "input4"),
            positions27=sum_field(series, "input27"),
            seconds4=round(sum_field(series, "seconds4"), 3),
            exact4=sum_field(series, "exact4"),
            paths27=matches,
        )
    return report


def growth_wakes(root):
    rows = table("growth_wakes4", "order index", root)
    require(len(rows) == 42, "Missing repeated-wake trials")
    report = {}
    for mode, orders in (("single", (1, 4, 5)), ("two", (2, 3, 6))):
        paired = mode == "two"
        series = []
        for order in orders:
            group = [rows[order, i] for i in range(7)]
            for i, r in enumerate(group):
                require(r["policy"] == mode and r["start_cold"] and r["ssd"], "Invalid growth arm")
                require(r["bits"] == 16 and r["exact"] and r["output"] == 4, "Wrong field")
                require(r["input"] == rows[1, i]["input"] and r["preflights"] == 3, "Counter change")
                require(r["reloads"] == r["host_reuses"] == i + 1, "Worker carried across turns")
                require(r["excerpts"] == min(i + 13, 18) and r["symbol_lines"] == 1, "Excerpt count")
                require(
                    r["trimmed_excerpts"] == (11, 11, 11, 11, 15, 16, 16)[i], "Unexpected second cut"
                )
                require(r["trim_saved"] == (693, 0, 0, 0, 252, 63, 0)[i], "Wrong second-stage savings")
                require(
                    r["reused"] == (0, 1951, 1951, 1951, 1628 * paired, 1628 * paired, 3397)[i],
                    "Wrong growth reuse",
                )
                if i:
                    require(r["idle_mib"] == 0 and r["freed_mib"] > 0, "Failed growth unload")
                require(
                    bool(r["disk_parts"]) == bool(r["reused"]) == bool(r["disk_mib"]), "Invalid SSD hit"
                )
                require(
                    0 < r["startup_s"] <= r["queue_s"] and 0 < r["ttft_s"] <= r["wall_s"], "Invalid wake"
                )
            series.append(
                dict(
                    new=work(group),
                    read_mib=round(sum_field(group, "disk_mib"), 2),
                    write_mib=round(sum_field(group, "disk_saved"), 2),
                    wall_s=round(sum_field(group, "wall_s"), 3),
                )
            )
        report[mode] = series
    return report


def paired_forks(root):
    rows = table("paired_forks4", "lap policy index", root)
    require(len(rows) == 28, "Missing alternating fork tests")
    report = {"single": [], "two": []}
    for lap in (0, 1):
        for mode, series in report.items():
            two = mode == "two"
            group = [rows[lap, mode, i] for i in range(7)]
            for i, r in enumerate(group):
                require(r["order"] == (i + lap + two) % 2, "Pair order did not reverse")
                require(r["step"] == min(i + 14, 19), "Wrong replay step")
                require(r["exact"] == r["same_input"] == r["same_output"] == 1, "Pair drift")
                for key in ("input", "output", "trimmed_excerpts", "trim_saved", "trim_anchor"):
                    require(r[key] == rows[0, "single", i][key], "Growth control mismatch")
                require(r["disk_cut_restored"] == int(i > 0), "Wrong cut after reopen")
                require(
                    r["reused"] == (0, 1951, 1951, 1951, 1628 * two, 1628 * two, 3397)[i],
                    "Wrong disk fork",
                )
                require(bool(r["reused"]) == bool(r["disk_parts"]) == bool(r["disk_mib"]), "False hit")
                require(
                    r["disk_trim_saved"] == (r["trim_anchor"] if two and i in (0, 5) else 0),
                    "Wrong second fork saved",
                )
                require(
                    0 < r["disk_s"] <= r["seconds"] and 0 < r["ttft_s"] <= r["seconds"], "Bad duration"
                )
            series.append(
                dict(
                    new=work(group),
                    read_mib=round(sum_field(group, "disk_mib"), 2),
                    write_mib=round(sum_field(group, "disk_saved"), 2),
                    first_s=round(sum_field(group, "ttft_s"), 5),
                    seconds=round(sum_field(group, "seconds"), 5),
                )
            )
    return report


def fork_layers(root):
    rows = table("fork_layers27", "bits", root)
    require(set(rows) == {(16,), (8,), (4,)}, "Missing fork format")
    checks = {}
    for (bits,), r in rows.items():
        require(r["depth"] == 4 * r["groups"] == 64, "Incomplete layer walk")
        require(
            [r[k] for k in ("leaf_input", "append_input", "trim_input")] == [3260, 3465, 3542],
            "Changed fork inputs",
        )
        require([r[k] for k in ("leaf", "append", "trim")] == [3132, 2303, 1947], "Unexpected prefix")
        require(
            r["positions"] == sum(r[k] for k in ("leaf_input", "append_input", "trim_input")),
            "Missing input",
        )
        tensors = r["groups"] * (8 if bits == 16 else 12)
        require(r["tensors"] == 3 * tensors and r["rollback"] == 2 * tensors, "Incomplete tensor checks")
        require(r["answers"] == 3 and not r["swap_mib"], "Target mismatch or swap")
        checks[bits] = r["tensors"] + r["rollback"]
    return checks


def field_wakes(root):
    rows = table("field_wakes27", "index", root)
    require(len(rows) == 3, "Incomplete 27B unload cycle")
    for i in range(3):
        r = rows[i,]
        require(r["bits"] == 16 and r["start_cold"] == r["ssd"] == 1, "Wrong wake conditions")
        require(r["exact"] == r["symbol_lines"] == 1 and r["excerpts"] == 2, "Recovered answer mismatch")
        require(
            r["host_reuses"] == r["reloads"] == i + 1 and r["preflights"] == 3, "Wake or count missing"
        )
        require(
            r["reused"] == (0, 1582, 2565)[i] and r["disk_parts"] == (0, 2, 3)[i],
            "Unexpected disk chain",
        )
        require(0 < r["startup_s"] <= r["queue_s"] < r["wall_s"], "Startup is part of queue")
        if i:
            require(r["idle_mib"] == 0 and r["freed_mib"] > 14000, "Model still held between jobs")
        require(
            r["timing_unstable"] and r["peak_pressure"] == 2 and r["swap_mib"] == 3,
            "Missing system note",
        )
    require(rows[1,]["input"] == rows[2,]["input"] == 2693, "Retry changed")
    return dict(
        correct=sum_field(rows.values(), "exact"),
        counts=sum_field(rows.values(), "preflights"),
        recovered=[rows[i,]["reused"] for i in range(3)],
        stable=False,
    )


def follow(root):
    data = table("follow", "model logs follow case phase", root)
    cases = ("python-line", "js-line", "env-line", "yaml-line")
    studies = (("qwen4", 4, cases), ("qwen4", 8, cases), ("qwen27", 4, cases[:1]))
    require(len(data) == 6 * sum(len(s[2]) for s in studies), "Missing follow-up pairs")
    scores = {}
    for model, logs, labels in studies:
        for enabled in (0, 1):
            asks = []
            for case in labels:
                warm, ask, retry = (
                    data[model, logs, enabled, case, p] for p in ("warm", "ask", "retry")
                )
                base = data[model, logs, 0, case, "ask"]
                require(
                    warm["input"] == data[model, logs, 0, case, "warm"]["input"] and not warm["reused"],
                    "Different start",
                )
                require(not warm["visible"] and not warm["recalled_lines"], "Visible before citation")
                require(
                    ask["input"] == base["input"] + ask["recall_tokens"], "Unaccounted citation cost"
                )
                require(retry["input"] == ask["input"] == retry["reused"] + 1, "Unexpected retry")
                require(retry["same"] == 1 and retry["exact"] == ask["exact"], "Retry answer drift")
                for r in (warm, ask, retry):
                    require(
                        r["excerpts"] == logs - 1 and r["reused"] <= r["common"] <= r["input"],
                        "Invalid window",
                    )
                    require(r["exact"] in (0, 1) and r["output"] > 0, "Missing answer")
                for r in (ask, retry):
                    require(r["visible"] == r["recalled_lines"] == enabled, "Changed evidence")
                    require(
                        0 <= r["recall_tokens"] <= r["recall_suffix"] <= r["input"], "Unbounded recall"
                    )
                    require(bool(r["recall_tokens"]) == bool(enabled), "Unexpected added positions")
                asks.append(ask)
            scores[f"{model}/{logs}/{enabled}"] = dict(
                exact=sum_field(asks, "exact"),
                new=work(asks),
                extra=sum_field(asks, "recall_tokens"),
                ttft=round(mean(r["ttft_s"] for r in asks), 3),
            )
    return scores


def mixed_lines(root, name="line_mix"):
    data = table(name, "case warm ask", root)
    edges = name == "line_edges"
    cases = (
        tuple(f"{lang}-{side}" for lang in ("python", "js", "env", "yaml") for side in ("tail", "head"))
        if edges
        else ("hit", "wrong", "other", "dense", "revision", "none", "two", "edge")
    )
    require(len(data) == len(cases) * 4, "Unpaired mixed citations")
    variants = []
    for flag in (0, 1):
        totals = []
        by_case = {}
        for case in cases:
            initial, question = (data[case, flag, ask] for ask in (0, 1))
            require(
                initial["exact"]
                and not initial["reused"]
                and not initial["prior_input_prefix"]
                and 0 < question["prior_input_prefix"] <= initial["input"]
                and question["reused"] <= question["prior_input_prefix"] + initial["output"]
                and not initial["followed"],
                "Incorrect append boundary",
            )
            for row in (initial, question):
                require(
                    row["input"] <= 3584
                    and row["output"] > 0
                    and row["exact"] in (0, 1)
                    and 0 <= row["kept"] <= 2 * flag
                    and 0 <= row["followed"] <= 1
                    and row["ttft_s"] > 0,
                    "Invalid citation result",
                )
            if edges or case == "edge" and name == "line_final":
                require(
                    question["prior_input_prefix"] == initial["input"]
                    and question["kept"] == initial["kept"] == flag
                    and not question["followed"],
                    "Rewrote a visible edge",
                )
            elif flag and case not in ("none", "edge"):
                require(question["input"] == data[case, 0, 1]["input"], "Explicit query changed")
            if case in ("revision", "dense"):
                require(not initial["kept"] and not question["kept"], "Invalid guess")
            by_case[case] = work([initial, question])
            totals.extend([initial, question])
        variants.append(
            dict(
                exact=sum_field(totals[1::2], "exact"),
                fresh=work(totals),
                seconds=round(sum_field(totals, "seconds"), 3),
                by_case=by_case,
            )
        )
    return variants


def line_forks(root):
    data = table("linefork27", "case logs", root)
    require(set(data) == {("python-line", 4), ("js-line", 8)}, "Unexpected hybrid cases")
    answers = 0
    for row in data.values():
        require(
            row["depth"] == 64
            and row["step"] == 768
            and row["tensors"] == 144
            and 0 < row["tool"] < row["leaf"] == row["warm"] - 128
            and row["leaf"] < row["common"] < row["warm"] < row["ask"]
            and row["warm_target"] == 2
            and row["target"] == 4
            and 0 <= row["warm_greedy"] <= row["warm_target"]
            and 0 <= row["cold_greedy"] <= row["target"]
            and 0 <= row["resume_greedy"] <= row["target"]
            and 0 < row["peak_mib"] <= 4608
            and not row["swap_mib"],
            "Incomplete line fork",
        )
        answers += int(
            row["warm_greedy"] == row["warm_target"]
            and row["cold_greedy"] == row["resume_greedy"] == row["target"]
        )
    rows = list(data.values())
    return dict(
        checks=sum_field(rows, "tensors"),
        verified=answers,
        cold=sum_field(rows, "ask"),
        suffix=sum_field(rows, "ask") - sum_field(rows, "leaf"),
    )


def anticipated_lines(root):
    scores = {}
    for name, flag in (("pin", "pin"), ("warm", "warm_lines")):
        data = table(name, f"model logs {flag} case phase", root)
        require(len(data) == 48, "Incomplete read controls")
        for logs in (4, 8):
            for enabled in (0, 1):
                full = int(name == "pin" and enabled)
                starts, asks = [], []
                for label in ("python-line", "js-line", "env-line", "yaml-line"):
                    warm, ask, retry = (
                        data["qwen4", logs, enabled, label, phase] for phase in ("warm", "ask", "retry")
                    )
                    control = data["qwen4", logs, 0, label, "ask"]
                    raw = data["qwen4", logs, 0, label, "warm"]
                    require(
                        warm["visible"] == enabled
                        and not warm["reused"]
                        and warm["exact"] == 1
                        and not warm["recalled_lines"],
                        "Different initial turn",
                    )
                    for r in (warm, ask, retry):
                        require(
                            r["follow"] == 1
                            and r["excerpts"] == logs - 1 - full
                            and r["exact"] in (0, 1)
                            and r["reused"] <= r["common"] <= r["input"] <= 3584
                            and r["output"] > 0
                            and r["ttft_s"] > 0,
                            "Read conditions changed",
                        )
                        if name == "pin":
                            require(r["pinned_read"] == full, "Full-file control")
                        else:
                            early = int(r is warm and enabled)
                            require(
                                r["warmed_lines"] == early and r["warm_tokens"] == 13 * early,
                                "Incorrect upfront cost",
                            )
                    for r in (ask, retry):
                        require(
                            r["visible"]
                            and r["recalled_lines"] == 1 - full
                            and r["recall_tokens"] == 13 * (1 - full),
                            "Lost late evidence",
                        )
                    require(
                        ask["input"] - control["input"] == warm["input"] - raw["input"] - 13 * enabled
                        and (full or ask["input"] == control["input"]),
                        "Double counted source line",
                    )
                    require(
                        retry["same"]
                        and retry["reused"] + 1 == retry["input"] == ask["input"]
                        and retry["exact"] == ask["exact"],
                        "Inconsistent retry",
                    )
                    starts.append(warm)
                    asks.append(ask)
                scores[f"{name}/{logs}/{enabled}"] = dict(
                    exact=sum_field(asks, "exact"),
                    fresh=work(asks),
                    combined=work(starts + asks),
                    ttft=round(mean(r["ttft_s"] for r in asks), 3),
                    seconds=round(sum_field(starts + asks, "seconds") / len(asks), 3),
                )
    return scores


def analyze(root=EVIDENCE):
    return dict(
        anticipated_lines=anticipated_lines(root),
        mixed_lines=mixed_lines(root),
        stable_lines=mixed_lines(root, "line_final"),
        visible_edges=mixed_lines(root, "line_edges"),
        line_forks=line_forks(root),
        follow=follow(root),
        location_answers=location_answers(root),
        native_locations=native_locations(root),
        branches=branches(root),
        kernels=kernels(root),
        values=values(root),
        terminal=terminal(root),
        precision=precision(root),
        streamed=streamed(root),
        shapes=shapes(root),
        receipts=receipts(root),
        turnback=turnback(root),
        mixed=mixed(root),
        bridges=bridges(root),
        cold_cuts=cold_cuts(root),
        standby=standby(root),
        admission=admission(root),
        parked_admission=admission(root, parked=True),
        yield_idle=yield_idle(root),
        wake_warning=wake_warning(root),
        wake=wake(root),
        trim_wakes=trim_wakes(root),
        branch_encoding=branch_encoding(root),
        client_windows=client_windows(root),
        symbol_cli=symbol_cli(root),
        enforced_windows=enforced_windows(root),
        client_timing=client_timing(root),
        symbol_answers=symbol_answers(root),
        growth_wakes=growth_wakes(root),
        paired_forks=paired_forks(root),
        fork_layers=fork_layers(root),
        field_wakes=field_wakes(root),
        trim_answers=trim_answers(root),
    )


if __name__ == "__main__":
    print(json.dumps(analyze(), indent=2))
