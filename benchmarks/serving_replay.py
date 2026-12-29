"""Recalculate serving experiments from public counters. No weights or MLX needed."""

from __future__ import annotations

import json
from collections import defaultdict
from statistics import median

from .agent_replay import EVIDENCE, groups, require, sum_field, table, work


def cost_windows(root):
    data = table("rewrite", "model max_input shape mode eager", root)
    scenarios = {
        (model, limit, shape)
        for model, limits in (("qwen4", [7168]), ("qwen27", [3584, 7168, 28672]))
        for limit in limits
        for shape in ("normal", "burst", "slim", "mixed")
        if limit != 3584 or shape != "burst"
    }
    require(len(data) == len(scenarios) * 3, "Missing paired window trials")
    sessions = defaultdict(list)
    improved = 0
    for key in sorted(scenarios):
        for variant, mode, eager in (
            ("handoff", "handoff", 0),
            ("eager", "combined", 1),
            ("guarded", "combined", 0),
        ):
            row = data[(*key, mode, eager)]
            n = row["phases"]
            expected, interval = {3584: (96, 0), 7168: (128, 16), 28672: (192, 64)}[row["max_input"]]
            require(n == expected == row["requested"] and not row["overflow"], "Short trial")
            require(row["rounds"] == n * 2 and row["peak"] <= key[1], "Invalid window")
            require(0 < row["changed_suffix"] <= row["input_positions"], "Invalid suffix")
            require(row["restart_every"] == interval, "Wrong client restart schedule")
            require(row["restarts"] == ((n - 1) // interval if interval else 0), "Missing restart")
            require(row["invalidated"] == row["restarts"] // 2, "Lost file drift checks")
            require(0 <= row["cuts"] <= n + row["rescues"], "Invalid handoff count")
            if variant != "guarded":
                require(not row["deferred"], "Unexpected soft-limit choice")
            if variant == "handoff":
                require(not row["excerpts"] and not row["saved"], "Handoff altered tool inputs")
            sessions[variant].append(row)
        improved += sessions["guarded"][-1]["changed_suffix"] < sessions["eager"][-1]["changed_suffix"]
    result = {
        key: {
            k: sum_field(rows, k)
            for k in ("phases", "cuts", "excerpts", "changed_suffix", "input_positions")
        }
        for key, rows in sessions.items()
    }
    return dict(scenarios=len(scenarios), fewer_suffixes=improved, **result)


def physical(model, root):
    data = table("physical" + model, "eager lap step", root)
    pairs = len(data) // 16
    require(pairs and len(data) == 16 * pairs, "Unpaired cut measurements")
    result = {}
    for flag, label in enumerate(("guarded", "eager")):
        rows = []
        for lap in range(1, pairs + 1):
            for step in range(1, 9):
                row = data[flag, lap, step]
                require(row["anchor"] == (model == "27"), "Confounded GDN controls")
                require(row["same"] and row["exact"], "Token equality or task check failed")
                require(row["output"] == data[0, lap, step]["output"], "Unpaired decode")
                require(0 <= row["ttft_s"] <= row["seconds"], "Inconsistent latency")
                require(not row["deferred"] or not (row["compacted"] or flag), "Bad deferral")
                require(bool(row["compacted"]) == (row["saved"] > 0), "Invalid excerpt")
                rows.append(row)
        result[label] = dict(
            new=work(rows),
            cuts=sum_field(rows, "compacted"),
            deferred=sum_field(rows, "deferred"),
            seconds=round(sum_field(rows, "seconds"), 3),
            peak_mib=max(r["peak_mib"] for r in rows),
        )
    return result


def standby_counts(root):
    rows = table("standby_count", "series model mode", root)
    require(len(rows) == 8, "Incomplete standby counts")
    result = {}
    for model in ("qwen4", "qwen27"):
        ref = rows["A", model, "full"]
        for series in ("A", "B"):
            group = [rows[series, model, mode] for mode in ("full", "split")]
            for row in group:
                require(row["before"] == ref["before"] > 32768, "Invalid cold history")
                require(row["input"] == ref["input"] <= 28672, "Changed input")
                require(row["excerpts"] == 47 and row["tokens_equal"], "Count window mismatch")
                require(row["peak_mib"] >= row["initial_mib"] > 0, "Invalid process high water")
                require(row["laps"] == 5 and row["median_ms"] > 0, "Invalid count timing")
            result[model + "/" + series] = dict(
                input=ref["input"],
                peak=[r["peak_mib"] for r in group],
                median_ms=[r["median_ms"] for r in group],
            )
    return result


def lookup(model, root):
    data = table("lookup" + model, "temperature case lap width", root)
    result = {}
    for key, r in data.items():
        ref = data[(*key[:-1], 0)]
        require(
            r["same"] and r["payload_same"] and r["input"] == r["reused"] + 1,
            "Different model outputs or a cold decode",
        )
        require(
            all(r[k] == ref[k] for k in ("top_p", "input", "output", "strict", "syntax", "calls")),
            "Bad pair",
        )
        require(0 <= r["lookup_accepted"] <= r["lookup_proposed"], "Bad proposal count")
        require(r["width"] or not r["lookup_proposed"], "Control proposed tokens")
    for temp in (0, 0.5):
        for case in ("rewrite", "full", "small", "code") if temp == 0 else ("rewrite", "full"):
            speeds = []
            for width in (0, 8, 16):
                rows = [data[temp, case, i, width] for i in ((1, 2) if temp == 0 else (1,))]
                speeds.append(
                    round((sum_field(rows, "output") - len(rows)) / sum_field(rows, "decode_s"), 2)
                )
            result[f"{temp}/{case}"] = speeds
    require(len(data) == 30, "Unexpected lookup trial count")
    return result


def lookup_hybrid(root):
    data = table("lookup27", "series lap width", root)
    design = {"pilot": (1, (0, 8, 16)), "large": (2, (0, 8, 16)), "short": (2, (0, 5))}
    require(len(data) == sum(n * len(widths) for n, widths in design.values()), "Lookup rows")
    result = {}
    for series, (laps, widths) in design.items():
        rates, peaks = [], []
        for width in widths:
            rows = [data[series, lap, width] for lap in range(1, laps + 1)]
            for row in rows:
                require(
                    row["case"] == "rewrite"
                    and row["temperature"] == 0
                    and row["top_p"] == 1
                    and row["input"] == row["reused"] + 1 == 174
                    and row["output"] == 127
                    and not row["calls"]
                    and row["decode_s"] > 0
                    and row["peak_mib"] > 0
                    and all(row[k] == 1 for k in ("same", "payload_same", "strict", "syntax")),
                    "Hybrid lookup changed the file or decode conditions",
                )
                proposals, accepted = row["proposed"], row["accepted"]
                rounds, guessed, kept = (row["lookup_" + k] for k in ("rounds", "proposed", "accepted"))
                require(0 <= accepted <= proposals and proposals % 2 == 0, "MTP 3 draft count")
                require(0 <= kept <= guessed and bool(rounds) == bool(width), "Lookup acceptance")
                require(4 * rounds <= guessed <= rounds * (width - 1), "Lookup width")
                # This fixture ends with a complete round. Reconstruct the
                # initial token plus every verifier bonus and accepted guess.
                require(
                    1 + proposals // 2 + accepted + rounds + kept == row["output"],
                    "Lost or double-counted lookup tokens",
                )
            rates.append(round((sum_field(rows, "output") - laps) / sum_field(rows, "decode_s"), 2))
            peaks.append(max(r["peak_mib"] for r in rows))
        result[series] = dict(widths=list(widths), tps=rates, peak=peaks)
    return result


def tiled_decode(root):
    data = table("tiled27", "series lap width tiled", root)
    control = (0, 0)
    pair = (control, (5, 1))
    design = {
        "pilot": (1, (control, (0, 1), (5, 0), (5, 1))),
        "rewrite": (2, (*pair, (8, 1), (16, 1))),
        "small": (2, pair),
        "code": (2, pair),
    }
    require(len(data) == sum(n * len(arms) for n, arms in design.values()), "Tiled pairs")
    result = {}
    for series, (laps, arms) in design.items():
        name = "rewrite" if series == "pilot" else series
        expected = {
            "rewrite": (174, 127, 0, 1, 1),
            "small": (606, 72, 1, 1, None),
            "code": (36, 96, 0, None, None),
        }[name]
        stats = {}
        for width, tiled in arms:
            rows = [data[series, lap, width, tiled] for lap in range(1, laps + 1)]
            for row in rows:
                require(
                    row["case"] == name
                    and row["context"] == 1024
                    and row["block"] == 3
                    and row["temperature"] == 0
                    and row["top_p"] == 1
                    and row["input"] - row["reused"] == 1
                    and row["decode_s"] > 0
                    and row["peak_mib"] > 0
                    and row["same"] == row["payload_same"] == 1
                    and row["output_limit"] == (name == "code")
                    and tuple(row[k] for k in ("input", "output", "calls", "strict", "syntax"))
                    == expected,
                    "Mismatched tiled trial or task",
                )
                lookups, guesses, copied = (
                    row["lookup_" + k] for k in ("rounds", "proposed", "accepted")
                )
                drafts = row["proposed"]
                require(
                    0 <= row["accepted"] <= drafts
                    and drafts % 2 == 0
                    and 0 <= copied <= guesses
                    and 4 * lookups <= guesses <= lookups * max(0, width - 1)
                    and bool(lookups) == bool(width and name != "code"),
                    "Proposal counts",
                )
                blocks = drafts // 2 + lookups
                require(
                    row["gdn_blocks"] == tiled * 48 * blocks
                    and row["tiled_calls"] == tiled * 256 * blocks
                    and 0 <= row["gdn_replays"] <= row["gdn_blocks"]
                    and row["gdn_replays"] % 48 == 0,
                    "Verifier layer counts",
                )
            stats[f"{width}/{tiled}"] = dict(
                tps=round((sum_field(rows, "output") - laps) / sum_field(rows, "decode_s"), 2),
                seconds=round(sum_field(rows, "seconds") / laps, 3),
                peak=max(r["peak_mib"] for r in rows),
                copies=[sum_field(rows, k) for k in ("lookup_accepted", "lookup_proposed")],
            )
        result[series] = stats
    return result


def prefill_groups(root):
    data = table("prefill_groups", "length first lap group", root)
    lengths = {k[0] for k in data}
    require(
        {128, 768} <= lengths <= {128, 256, 512, 768} and len(data) == 24 * len(lengths),
        "Missing prefill checks",
    )
    results = {}
    for length in sorted(lengths):
        total = {}
        for width in (0, 8, 4):
            runs = [data[length, i, lap, width] for i in (0, 16, 32, 48) for lap in (1, 2)]
            for row in runs:
                require(
                    row["checked"] == 33 and row["points"] == 16 // (width or 16),
                    "Wrong checkpoint coverage",
                )
                require(
                    0 < row["longest_ms"] <= row["total_ms"] <= row["longest_ms"] * row["points"] + 0.01,
                    "Inconsistent prefill time",
                )
            total[width] = sum_field(runs, "total_ms")
            results[f"{length}/{width}"] = dict(
                checked=sum_field(runs, "checked"),
                median_max=round(median(r["longest_ms"] for r in runs), 2),
                largest=max(r["longest_ms"] for r in runs),
                relative=round(total[width] / total[0], 4),
            )
    return results


def interruptions(root):
    rows = table("interrupted27", "fixture", root)
    require(set(rows) == {("isolated",), ("package",)}, "Wrong interrupted controls")
    for (label,), r in rows.items():
        require(
            r["dependencies"] == int(label == "package") and r["status_errors"] == 1,
            "Not an interruption",
        )
        require(
            r["completed_forwards"] > 0 and r["reads"] >= 2 and r["edits"] == 0, "Incomplete diagnostic"
        )
        require(r["fault_returned"] == r["assertion_returned"] == 1, "Missing line evidence")
        require(r["pressure_at_stop"] in (1, 2) and 0 < r["stop_free_mib"] < 4608, "Invalid stop")
        require(r["wall_s"] > 0 and r["system_swap_delta_mib"] >= 0, "Invalid environment")
    return {k[0]: r["completed_forwards"] for k, r in rows.items()}


def verifier_layers(root):
    checks = table("tiled_checks", "bits", root)
    require(set(checks) == {(16,), (8,), (4,)}, "Missing KV mode")
    for (bits,), row in checks.items():
        require(row["depth"] == 64 and row["swap_mib"] == 0, "Incomplete verifier replay")
        require(row["prefix"] == 132 and row["retained"] == 72, "Input schedule")
        require(row["rounds"] == row["heads"] == 15 and row["aborted"] == 2, "Replay depth")
        # Full precision KV has two tensors per attention layer, packed KV
        # has six. Every group also compares three GDN pairs and one hidden.
        per_step = 7 + (2 if bits == 16 else 6)
        require(row["tensors"] == 16 * (1 + row["rounds"]) * per_step, "State coverage")
        require(row["tiled_calls"] == 4 * 64 * row["rounds"] + row["heads"], "Skipped tiles")
        require(
            row["gdn_blocks"] == 48 * row["rounds"] and row["gdn_replays"] == 48 * 9,
            "GDN replay schedule",
        )
    first = table("tiled_first", "reverse width tiled", root)
    require(len(first) == 20, "Missing timing arms")
    result = {}
    for width in (3, 5, 8, 11, 16):
        row = dict(medians=[], peaks=[], wins=0, pairs=0)
        for rev in (0, 1):
            a, b = (first[rev, width, flag] for flag in (0, 1))
            for arm in (a, b):
                require(
                    arm["layers"] == 4 and arm["pairs"] == 20 and arm["tensors"] == 21 * 9,
                    "Partial verifier compared the wrong states",
                )
                require(min(arm[k] for k in ("median_ms", "mean_ms", "extra_mib")) > 0, "Timing range")
            require(
                a["wins"] >= 0 and b["wins"] >= 0 and a["wins"] + b["wins"] <= b["pairs"],
                "Unpaired timing wins",
            )
            row["wins"] += b["wins"]
            row["pairs"] += b["pairs"]
            row["medians"].append([a["median_ms"], b["median_ms"]])
            row["peaks"].append([a["extra_mib"], b["extra_mib"]])
        result[width] = row
    return dict(
        tensors=sum_field(checks.values(), "tensors"),
        heads=sum_field(checks.values(), "heads"),
        timing=result,
    )


def operations(model, root):
    interrupts = table("interrupt" + model, "context bits resume edit early", root)
    for r in interrupts.values():
        require(r["cancelled"] == 499 and r["valid"] and r["same_reply"], "Invalid cancellation")
        require(not r["other_scope"], "Different scope reused cancelled input")
        require(0 <= r["reused"] <= r["retained"] < r["original"], "Unseen output was indexed")
        require(r["resume"] or not r["retained"], "Default retained cancelled input")
    saved = table("return" + model, "case", root)
    src = saved["leaf",]
    base = saved["ram-only",]
    hit = saved["ram-and-ssd",]
    exact = saved["warm-retry",]
    require(len(saved) == 8 and all(r["same_ids"] for r in saved.values()), "Missing switch check")
    require(
        all(r["input"] == src["input"] for r in (base, hit, exact, saved["other-scope",])),
        "Mismatched return",
    )
    require(hit["disk_parts"] == 2 and hit["disk_hits"] == hit["reused"], "Wrong disk chain")
    require(
        hit["disk_delta"] >= 512 and hit["disk_delta"] == hit["reused"] - base["reused"],
        "Unmatched RAM cursor",
    )
    require(
        not saved["other-scope",]["reused"] and exact["reused"] == exact["input"] - 1,
        "Scope or exact retry",
    )
    return dict(
        cancellations=len(interrupts),
        input=src["input"],
        extra=hit["disk_delta"],
        reused=[r["reused"] for r in (base, hit, exact)],
        first_token_s=[r["ttft_s"] for r in (base, hit, exact)],
    )


def growth(root):
    grows = table("growth4", "lap group reserved", root)
    require(len(grows) == 16, "Missing growth control")
    for (i, g, _), r in grows.items():
        baseline = grows[i, g, 0]
        require(r["correct"] and r["matched"], "Different replies")
        require(
            all(r[k] == baseline[k] for k in ("input", "reused", "output", "bits")), "Different workload"
        )
    return [[grows[lap, "append", on]["peak_mib"] for lap in (1, 2)] for on in (0, 1)]


def phases(root):
    grouped = groups(table("phases4", "variant phase", root))
    result = {}
    for key, rows in grouped.items():
        require([r["phase"] for r in rows] == list(range(1, len(rows) + 1)), "Missing release phase")
        require(all(r["passed"] for r in rows[:-1]), "Continued after a failed phase")
        for r in rows:
            if r["passed"]:
                require(all(r[k] for k in ("policy", "source", "edit", "pass")), "Invalid success")
        result[key] = dict(
            completed=sum_field(rows, "passed"),
            requests=sum_field(rows, "requests"),
            new_positions=work(rows),
            refused=sum_field(rows, "blocked"),
        )
    return result


def layouts(root):
    rows = table("layout4", "reverse restart one follow phase", root)
    result = {}
    n = 0
    for reverse in (0, 1):
        for restart in (0, 1):
            for one in (0, 1):
                for follow in range(1 + reverse * restart * one):
                    jobs = ["shipping.py", "booking.py", "quota.py", "renewal.py"][
                        :: (-1 if reverse else 1)
                    ]
                    series = []
                    for i, expected in enumerate(jobs, 1):
                        r = rows[reverse, restart, one, follow, i]
                        require(r["target"] == expected and r["cuts"] == i - 1, "Wrong phase")
                        require(r["restored"] == int(i == 3 and restart), "Wrong client restart")
                        require(r["remarks"] <= follow and 1 <= r["requests"] <= 8, "Invalid follow-up")
                        require(
                            r["input"] - r["reused"] + r["output"] == r["used_tokens"], "Invalid work"
                        )
                        if r["passed"]:
                            events = r["events"].split()
                            require(
                                r["stop"] == "done" and "edit" in events and "pass" in events,
                                "Invalid finish",
                            )
                            before = events[: events.index("edit")]
                            require("policy" in before and "source" in before, "Missing reads")
                            require(
                                "pass" in events[len(events) - events[::-1].index("edit") :],
                                "Missed tests",
                            )
                        series.append(r)
                        if not r["passed"]:
                            break
                    n += len(series)
                    result[f"{reverse}/{restart}/{one}/{follow}"] = dict(
                        completed=sum_field(series, "passed"),
                        output=sum_field(series, "output"),
                        fresh=work(series),
                        requests=sum_field(series, "requests"),
                        followups=sum_field(series, "remarks"),
                    )
    require(n == len(rows), "Extraneous phases")
    return result


def file_edits(root):
    trials = table("files", "version model case", root)
    require(len(trials) == 28, "Missing file edit measurements")
    results = {}
    for model in ("qwen4", "qwen27"):
        summary = results[model] = {}
        for case in ("retry", "prepend", "replace", "insert", "delete", "append", "move"):
            row = trials["indexed", model, case]
            original = trials["blocks", model, case]
            for r in (row, original):
                require(r["same"] and r["repeats"] == 6, "Tokenizer mismatch")
                require(0 <= r["message_hits"] <= r["line_hits"] <= r["input"], "Invalid CPU reuse")
                require(0 <= r["unchanged"] <= r["input"], "Invalid causal prefix")
                require(r["line_ms"] > 0 and r["message_ms"] > 0, "Invalid edit timing")
            require(
                all(row[k] == original[k] for k in ("input", "unchanged", "line_hits", "message_hits")),
                "Unmatched file workload",
            )
            summary[case] = [row["message_ms"], row["line_ms"], row["unchanged"], row["line_hits"]]
    return results


def shape_sensitivity(root):
    evidence = table("align4", "aligned step mode", root)
    require(len(evidence) == 14, "Missing edit controls")
    edits = {}
    for enabled, size in ((0, 512), (1, 128), (1, 256), (1, 512)):
        modes = ["first", "after_other", "cold_second"]
        if not enabled:
            modes.extend(("fresh_split", "fresh_whole"))
        cases = [evidence[enabled, size, key] for key in modes]
        first, warm, cold = cases[:3]
        for r in cases:
            require(
                r["same_prompt"] == 1
                and (r["first_input"], r["first_out"], r["input"]) == (420, 42, 601),
                "Unmatched prompt",
            )
            require(
                (r["split"], r["prefix_diffs"], r["tensors"]) == (408, 0, 72)
                and r["eq_embedding"] == r["eq_norm"] == 1
                and r["eq_q"] == r["eq_k"] == r["eq_v"] == 0,
                "Uncontrolled projection comparison",
            )
            require(0 < r["common_output"] <= min(first["output"], r["output"]), "Invalid output length")
            if r["same_tokens"]:
                require(
                    r["common_output"] == r["output"] == first["output"]
                    and r["action"] == first["action"],
                    "Invalid identical output",
                )
        require(first["first_used"] == cold["first_used"] == cold["reused"] == 0, "Invalid empty state")
        if enabled:
            require(
                all(r["same_tokens"] == 1 and not r["suffix_diffs"] for r in cases), "Aligned mismatch"
            )
            require(
                warm["first_used"] == 408 // size * size
                and first["reused"] == warm["reused"] == 419 // size * size,
                "Misaligned reuse",
            )
        else:
            for other, rebuilt in ((first, cases[4]), (warm, cases[3])):
                for k in (
                    "first_used",
                    "reused",
                    "suffix_diffs",
                    "action",
                    "same_tokens",
                    "common_output",
                    "output",
                ):
                    require(other[k] == rebuilt[k], "Reconstruction differs")
            require(warm["first_used"] == 408 and warm["suffix_diffs"] == 72, "Missing tail drift")
        edits[str(size) if enabled else "stock"] = dict(
            outcomes=[x["action"] for x in cases[:3]],
            common=warm["common_output"],
            warm_reuse=[warm["first_used"], warm["reused"]],
            matches=sum_field(cases, "same_tokens"),
        )
    data = table("paths4", "bits step mode", root)
    require(len(data) == 44, "Missing replay controls")
    phases = "retry branch different_scope extend edited shorten resume_prefill resume_decode write_child restore disk_isolation".split()
    replay = {}
    for bits, size in ((16, 512), (8, 512), (4, 512), (8, 128)):
        for phase in phases:
            row = data[bits, size, phase]
            pos = row["positions"]
            used = row["reused"]
            require(
                pos == row["input"] - 1 == 2421 and row["tensors"] == (72 if bits == 16 else 216),
                "Missing inputs or KV",
            )
            require(
                row["diffs"] == 0 and row["same_tokens"] == 1 and row["output"] == 2, "Unstable replay"
            )
            require(0 <= row["replay"] < size, "Invalid chunk remainder")
            if phase in ("different_scope", "disk_isolation"):
                require(not used and not row["disk"], "Leaked scope")
            elif phase in ("retry", "branch", "resume_decode"):
                require(
                    used == pos and bool(row["hot"]) == (phase == "branch"), "Failed retry or return"
                )
            else:
                require(0 < used < pos and used % size == 0, "Invalid prefill boundary")
            if phase == "restore":
                require(
                    used == row["disk"] == pos // size * size and row["parts"] == 2,
                    "Incomplete disk proof",
                )
            if bits == 16:
                replay[phase] = row["replay"]
    return dict(edits=edits, controls=len(data), replay512=replay)


def rounds(root):
    data = table("rounds", "case limit", root)
    require(len(data) == 6, "Expected unchanged and changing read controls")
    for case, limit in (
        ("same", 0),
        ("missing", 0),
        ("same", 3),
        ("missing", 3),
        ("changing", 3),
        ("different", 3),
    ):
        r = data[case, limit]
        stop = bool(limit and case in ("same", "missing"))
        steps = 3 if stop else 7
        require(r["generations"] == steps, "Unexpected forward count")
        require(r["finished"] == int(not stop) and bool(r["exit"]) == stop, "Wrong client result")
        require(r["refused"] >= 0 and bool(r["refused"]) == stop, "Unexpected pre-queue refusal")
        calls = steps - 1 if case != "different" else 0
        require(r["same_calls"] == calls, "Different read target")
        require(r["identical"] == (0 if case == "changing" else calls), "Unexpected result match")
        require(r["errors"] == (calls if case == "missing" else 0), "Missing receipt flags")
    return {name: sum_field(data.values(), name) for name in ("generations", "finished", "refused")}


def failure_stops(root):
    data = table("failure_stops", "case failure_limit", root)
    require(len(data) == 3, "Missing varying-error controls")
    for case, limit, steps, errors, consecutive in (
        ("changing-errors", 0, 7, 6, 6),
        ("changing-errors", 3, 3, 2, 2),
        ("recovery", 3, 7, 4, 2),
    ):
        row = data[case, limit]
        require(row["limit"] == 3 and not row["refused"], "Wrong repeat configuration")
        require(row["same_calls"] == row["identical"] == 0, "Expected different paths")
        require(row["errors"] == errors and row["max_failed_seen"] == consecutive, "Bad error run")
        require(row["generations"] == steps, "Unexpected responder invocations")
        stop = steps == 3
        require(row["finished"] == int(not stop) and bool(row["exit"]) == stop, "Wrong CLI exit")
        require(row["failed_refusals"] >= 0 and bool(row["failed_refusals"]) == stop, "Wrong stop")
    return dict(
        uncapped=data["changing-errors", 0]["generations"],
        capped=data["changing-errors", 3]["generations"],
        recovery=data["recovery", 3]["finished"],
    )


def repair_evidence(root):
    rows = table("repair_evidence", "model trial", root)
    groups = defaultdict(list)
    for (model, _), row in rows.items():
        fault, assertion = row["fault_returned"], row["assertion_returned"]
        require((fault is None) == (assertion is None), "Partial instrumentation")
        if fault is not None:
            require(0 <= fault <= row["read_source"], "Missing source receipt")
            require(0 <= assertion <= row["read_test"], "Missing test receipt")
        require(row["reads"] >= row["read_source"] + row["read_test"], "Missing read action")
        require(0 <= row["edited_source"] <= row["edits"], "Missing edit action")
        require(1 <= row["requests"] <= 18 and row["wall_s"] > 0, "Unexpected trial")
        if row["complete"]:
            require(
                row["reference"] and row["edited_source"] and row["read_source"] and row["read_test"],
                "Incomplete patch evidence",
            )
            require(
                not any(row[k] for k in ("exit", "status_errors", "guard_stop", "repeat_refusals")),
                "Incomplete client session",
            )
        groups[model].append(row)
    return {
        model: dict(
            trials=len(items),
            observed=sum(r["fault_returned"] is not None for r in items),
            both=sum(r["fault_returned"] == r["assertion_returned"] == 1 for r in items),
            interrupted=sum_field(items, "guard_stop"),
            complete=sum_field(items, "complete"),
        )
        for model, items in groups.items()
    }


def repairs(model, root, trials, *, reports=False):
    data = table(("diagnostics" if reports else "repairs") + model, "trial case", root)
    require(len(data) == 3 * trials, "Incomplete native repair trials")
    for trial in range(1, trials + 1):
        for case in ("parent", "budget", "fork"):
            row = data[trial, case]
            if reports:
                require(
                    row["failure_report"]
                    and row["dependencies"]
                    and row["reserve_mib"] == 5632
                    and row["max_identical_rounds"] == row["max_failed_rounds"] == 3
                    and not (row["repeat_refusals"] or row["failed_refusals"]),
                    "Unexpected diagnostic configuration",
                )
                require(
                    row["fault_returned"] <= row["read_source"]
                    and row["assertion_returned"] <= row["read_test"],
                    "Inline diagnostics counted as a file read",
                )
            require(row["standby"] and not row["excerpts_enabled"], "Changed client configuration")
            require(row["bits"] == 16 and row["context"] == 16384 and row["cap"] == 768, "Bad limits")
            require(0 < row["max_input"] <= row["context"] - row["cap"], "Unexpected overflow")
            require(0 < row["requests"] <= 18 and not row["first_reused"], "Trial isolation")
            require(row["status_errors"] <= row["requests"] and row["wall_s"] > 0, "Client status")
            require(row["edits"] >= row["edited_source"], "Missing edit action")
            require(row["reads"] >= row["read_source"] + row["read_test"], "Missing read")
            if row["reference"]:
                require(row["changed"] and row["intact"] and row["parseable"], "Incorrect match")
            if row["complete"]:
                require(not row["exit"] and not row["status_errors"], "Failed client")
                require(
                    all(row[k] for k in ("read_source", "read_test", "edited_source", "reference")),
                    "Missing evidence",
                )
    result = {
        key: sum_field(data.values(), key)
        for key in ("requests", "status_errors", "truncated", "edited_source", "changed", "complete")
    }
    if reports:
        for key in ("fault_returned", "assertion_returned", "intact", "parseable", "reference"):
            result[key] = sum_field(data.values(), key)
    return result


def native_projects(root):
    runs = table("native4", "arm", root)
    steps = groups(table("native4_turns", "arm request", root))
    short = {"hint3": 3, "hint4": 4, "hint5": 5, "hint5ex": 5}
    restarts = {"retry", "handoff", "examples", "brief", "minimal"}
    require(set(steps) == set(short) | restarts | {"wide"}, "Missing local client arm")
    require({k[0] for k in runs} == set(steps), "Session mix")
    result = {}
    for name, rows in steps.items():
        row = runs[name,]
        require(
            row["context"] == (6144 if name in short else 12288)
            and row["percent"] == short.get(name, 8)
            and row["compact_tools"] == (name == "hint5ex")
            and row["reserve_mib"] == 5632
            and row["kv_bits"] == 16
            and row["cap"] == 1536,
            "Different client settings",
        )
        require(
            [r["request"] for r in rows] == list(range(1, row["requests"] + 1))
            and not rows[0]["reused"]
            and all(
                r["input"] + row["cap"] <= row["context"]
                and 0 < r["output"] <= row["cap"]
                and 0 < r["ttft_s"] <= r["seconds"]
                for r in rows
            ),
            "Invalid client request",
        )
        require(
            work(rows) == row["new_input"]
            and sum_field(rows, "output") == row["output"]
            and sum_field(rows, "compacted") == row["cuts"]
            and max(r["peak_mib"] for r in rows) == row["peak_mib"]
            and not row["swap_mib"],
            "Unexpected project counters",
        )
        summaries = [r for r in rows if r["summary_request"]]
        require(
            len(summaries) == row["summary_requests"]
            and sum_field(summaries, "truncated") == row["summary_cap_hits"]
            and abs(sum_field(summaries, "seconds") - row["summary_s"]) <= 0.001,
            "Client summary costs disagree",
        )
        split = row["first_requests"]
        before, after = row["before"], row["after"]
        require(
            0 < split <= len(rows)
            and (name in restarts) == (split < len(rows))
            and row["strict"] <= row["retained"]
            and 0 <= before < 16
            and 0 <= after < 16
            and row["elapsed_s"] >= row["summary_s"],
            "Invalid task result",
        )
        if name in restarts:
            require(row["untouched"] and before & after == before, "Regressed a passing file")
        else:
            require(before == after and row["untouched"] is None, "Extra attempt")
        result[name] = dict(
            calls=len(rows),
            new=work(rows),
            seconds=row["elapsed_s"],
            ticket=row["strict"],
            summaries=len(summaries),
            before=before.bit_count(),
            after=after.bit_count(),
            extra=len(rows) - split,
            extra_positions=work(rows[split:]),
        )
    return result


def analyze(root=EVIDENCE):
    return dict(
        prefill_groups=prefill_groups(root),
        interrupted=interruptions(root),
        standby_counts=standby_counts(root),
        windows=cost_windows(root),
        physical4=physical("4", root),
        growth4=growth(root),
        lookup4=lookup("4", root),
        lookup27=lookup_hybrid(root),
        tiled27=tiled_decode(root),
        verifier_layers=verifier_layers(root),
        ops4=operations("4", root),
        phases4=phases(root),
        layouts4=layouts(root),
        shape4=shape_sensitivity(root),
        edits=file_edits(root),
        repairs4=repairs("4", root, 3),
        reported4=repairs("4", root, 1, reports=True),
        native4=native_projects(root),
        rounds=rounds(root),
        failure_stops=failure_stops(root),
        evidence=repair_evidence(root),
    )


if __name__ == "__main__":
    print(json.dumps(analyze(), indent=2))
