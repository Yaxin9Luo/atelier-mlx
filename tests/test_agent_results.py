"""Check experiment arithmetic on non-Apple CI, including negative controls."""

import tempfile
from pathlib import Path
from unittest import TestCase

from benchmarks.agent_replay import analyze, table
from benchmarks.memory_replay import analyze as memory
from benchmarks.serving_replay import analyze as serving
from scripts.measure_tools import verify_pair


class AgentResultsTests(TestCase):
    def test_native_dashboard_separates_client_events_and_avoids_logging_source(self):
        from atelier_mlx.report import standalone
        from benchmarks.replay_native import snapshot

        data = snapshot()
        runs = [data, *data["alternatives"]]
        self.assertEqual(len(runs), 12)
        self.assertEqual(sum(r["total"] for r in runs), 132)
        self.assertEqual(sum(r["total"] for r in runs[:2]), 14)
        self.assertEqual([r["info"]["id"] for r in runs[:2]], ["native-normal", "native-stress"])
        self.assertFalse(any(r["scenario"] == "summary" for r in runs[0]["rows"]))
        self.assertEqual({r["info"]["policy"]["output"] for r in runs}, {1536})
        summary = [r for r in runs[1]["rows"] if r["scenario"] == "summary"]
        self.assertEqual([r["id"] for r in summary], [3, 5])
        self.assertEqual(sum(r["output_limit"] for r in summary), 1)
        self.assertTrue(all(not r["has_ticket"] for r in runs[3]["rows"][7:]))
        self.assertEqual([r["id"] for r in runs[10]["rows"] if r["restart"]], [10])
        self.assertTrue(all("cache_mib" not in r for r in runs[10]["rows"]))
        self.assertTrue(all(r["seconds"] > 0 for t in runs for r in t["rows"]))
        html = standalone(data)
        self.assertNotIn("CORMORANT-417", html)
        self.assertNotIn("shipping.py", html)
        self.assertNotIn("/Users/", html)

    def test_native_summary_timing_and_fresh_followups_are_charged_to_the_release(self):
        data = serving()["native4"]
        for pct, count, strict in [(3, 3, 0), (4, 1, 1), (5, 0, 1)]:
            run = data[f"hint{pct}"]
            self.assertEqual((run["summaries"], run["ticket"], run["after"]), (count, strict, 2))
        self.assertEqual(data["retry"]["extra"], 13)
        self.assertEqual(data["retry"]["after"], 2)
        self.assertEqual(data["handoff"]["extra"], 3)
        self.assertEqual(data["handoff"]["after"], 3)
        self.assertEqual(data["examples"]["after"], 3)
        self.assertEqual((data["brief"]["after"], data["brief"]["extra_positions"]), (3, 1585))
        self.assertEqual((data["minimal"]["after"], data["minimal"]["ticket"]), (3, 0))
        self.assertGreater(data["retry"]["extra_positions"], data["handoff"]["extra_positions"])

    def test_inline_test_report_is_not_counted_as_a_tool_read_or_a_pass(self):
        r = serving()["reported4"]
        self.assertEqual((r["requests"], r["status_errors"], r["truncated"]), (9, 0, 0))
        self.assertEqual((r["fault_returned"], r["assertion_returned"]), (3, 0))
        self.assertEqual((r["changed"], r["parseable"], r["intact"]), (3, 3, 3))
        self.assertEqual((r["reference"], r["complete"]), (0, 0))

    def test_late_citations_report_correctness_and_recalculation_separately(self):
        data = memory()["follow"]
        for logs, cost in ((4, 5727), (8, 8711)):
            base, target = (data[f"qwen4/{logs}/{k}"] for k in (0, 1))
            self.assertEqual(
                (base["exact"], target["exact"], target["extra"], target["new"]), (0, 4, 52, cost)
            )
        self.assertEqual(data["qwen27/4/1"], dict(exact=1, new=1973, extra=14, ttft=15.778))
        self.assertEqual(data["qwen27/4/0"]["exact"], 0)

    def test_two_request_cost_and_full_read_regressions_are_visible(self):
        data = memory()["anticipated_lines"]
        for logs, before, after in ((4, 12759, 7193), (8, 18727, 10177)):
            for series in ("warm", "pin"):
                control = data[f"{series}/{logs}/0"]
                self.assertEqual((control["combined"], control["exact"]), (before, 4))
            target = data[f"warm/{logs}/1"]
            self.assertEqual((target["combined"], target["fresh"], target["exact"]), (after, 109, 4))
        self.assertEqual(data["pin/4/1"]["exact"], 3)
        self.assertEqual(data["pin/8/1"]["exact"], 2)
        self.assertEqual(data["warm/8/1"]["seconds"], 2.549)
        self.assertEqual(memory()["line_forks"], dict(checks=288, verified=2, cold=4759, suffix=289))

    def test_predicting_middle_lines_can_cost_more_in_mixed_traffic(self):
        baseline, guessed = memory()["mixed_lines"]
        self.assertEqual((baseline["exact"], guessed["exact"]), (8, 8))
        self.assertEqual((baseline["fresh"], guessed["fresh"]), (21202, 21465))
        self.assertEqual((baseline["seconds"], guessed["seconds"]), (24.605, 24.849))
        self.assertLess(guessed["by_case"]["hit"], baseline["by_case"]["hit"])
        self.assertEqual(guessed["by_case"]["edge"] - baseline["by_case"]["edge"], 1418)
        control, stable = memory()["stable_lines"]
        self.assertEqual(control["by_case"], baseline["by_case"])
        self.assertEqual(stable["by_case"], dict(guessed["by_case"], edge=1800))
        self.assertEqual((control["exact"], stable["exact"], stable["fresh"]), (8, 8, 20060))
        a, b = memory()["visible_edges"]
        self.assertEqual((a["exact"], b["exact"]), (5, 6))
        self.assertEqual((a["fresh"], b["fresh"]), (14330, 14434))

    def test_prefill_intervals_and_interrupted_sessions_have_separate_denominators(self):
        data = serving()
        self.assertEqual(data["interrupted"], {"package": 1, "isolated": 9})
        groups = data["prefill_groups"]
        self.assertEqual(groups["768/4"]["checked"], 264)
        self.assertEqual(groups["768/4"]["median_max"], 285.5)
        self.assertEqual(groups["768/0"]["median_max"], 1060.03)
        self.assertLess(groups["768/4"]["largest"], groups["768/8"]["largest"])
        self.assertGreater(groups["768/4"]["relative"], 1.0)

    def test_numbered_location_answers_and_greedy_paths(self):
        self.assertEqual(
            memory()["location_answers"],
            {
                "full": dict(input4=32351, input27=33315, exact4=4),
                "base": dict(input4=13262, input27=14258, exact4=0, paths27=0, exact27=0),
                "symbols": dict(input4=13314, input27=14314, exact4=4, paths27=4, exact27=4),
            },
        )

    def test_full_hybrid_log_fork_and_rollback_checks(self):
        self.assertEqual(memory()["fork_layers"], {16: 640, 8: 960, 4: 960})

    def test_native_numbered_line_controls(self):
        rows = memory()["native_locations"]
        for model, extra in (("qwen4", 21), ("qwen27", 23)):
            self.assertEqual(rows[model + "/8"], [0, 6, extra])
            self.assertEqual(rows[model + "/64"], [0, 63, extra])

    def test_real_27b_wakes_after_source_excerpts(self):
        self.assertEqual(
            memory()["field_wakes"],
            dict(correct=3, counts=9, recovered=[0, 1582, 2565], stable=False),
        )

    def test_replaying_a_second_trim_with_and_without_weight_unloads(self):
        data = memory()
        for key, n in (("growth_wakes", 3), ("paired_forks", 2)):
            old, new = (data[key][mode] for mode in ("single", "two"))
            self.assertEqual([r["new"] for r in old], [13933] * n)
            self.assertEqual([r["new"] for r in new], [10677] * n)
            for a, b in zip(old, new, strict=True):
                self.assertGreater(b["read_mib"], a["read_mib"])
                self.assertLess(b["write_mib"], a["write_mib"])
        for rows, seconds in ((old, 30.91031), (new, 24.65936)):
            self.assertAlmostEqual(sum(r["seconds"] for r in rows), seconds)
        cold = data["growth_wakes"]
        self.assertGreater(cold["two"][0]["wall_s"], cold["single"][0]["wall_s"])

    def test_summary_triggers_do_not_change_the_enforced_window(self):
        rows = memory()["client_timing"]
        self.assertFalse(rows["large"][22]["passed"])
        self.assertEqual(rows["mixed"][40]["headroom"], 325)
        self.assertEqual(rows["mixed"][22]["summaries"], 36)
        self.assertEqual(rows["burst"][0]["overflows"], 1)
        self.assertTrue(all(x[40]["passed"] and not x[40]["overflows"] for x in rows.values()))

    def test_second_stage_cut_paths_and_reply_reserve(self):
        data = memory()["trim_answers"]
        for arm in data.values():
            self.assertEqual(arm["paths27"], 7)
            self.assertEqual(arm["exact4"], 7)
        self.assertEqual(data["symbols"]["positions27"] - data["trim"]["positions27"], 5040)
        self.assertEqual(data["symbols"]["positions4"] - data["trim"]["positions4"], 5544)

    def test_coverage_is_independent_of_final_response_and_error_count(self):
        from scripts.check_native_compact import Coverage

        c = Coverage(1, 3)
        last = "Batch 0 entry 00002 ends in a stable record."
        c.observe(last + last)
        self.assertEqual(c.totals()["tails_received"], 1)
        self.assertEqual(c.totals()["full_files"], 0)
        c.observe("Batch 0 entry 00000 ends in a stable record.")
        c.observe("Batch 0 entry 00001 ends in a stable record.")
        self.assertEqual(c.totals()["full_files"], 1)
        mixed = Coverage(2, (1, 2))
        mixed.observe("Batch 0 entry 00000 ends in a stable record. " + last)
        mixed.observe("Batch 1 entry 00001 ends in a stable record.")
        self.assertEqual(
            mixed.totals(), dict(tails_received=2, full_files=1, unique_rows=2, required_rows=3)
        )
        with self.assertRaises(ValueError):
            Coverage(2, (3,))

        controls = memory()["enforced_windows"]
        for group in controls.values():
            self.assertTrue(group["trim"]["passed"])
            self.assertEqual(group["trim"]["errors"], 0)
        self.assertEqual(controls["64x380"]["default"]["errors"], 21)
        self.assertTrue(controls["64x380"]["default"]["passed"])
        self.assertEqual(controls["24x720"]["early"]["summary_errors"], 4)
        group = controls["64x720"]
        self.assertFalse(group["both"]["passed"])
        self.assertEqual(group["both"]["errors"], 0)
        self.assertEqual(group["symbols"]["errors"], 2)
        self.assertEqual(group["trim"]["rows"], 46080)
        self.assertEqual(group["trim"]["trim_saved"], 3518)

    def test_memory_controls_and_failed_alternatives(self):
        a = memory()
        self.assertEqual(a["cold_cuts"]["16/64/0"]["disk"], [1434, 1810])
        self.assertEqual(a["cold_cuts"]["4/64/0"]["equal"], 0)
        self.assertEqual(a["cold_cuts"]["4/64/1"]["equal"], 2)
        self.assertEqual(a["cold_cuts"]["4/64/1"]["correct"], 1)
        self.assertEqual(a["cold_cuts"]["4/32/0"]["correct"], 2)
        self.assertEqual(a["standby"]["completed"], 18)
        self.assertEqual(a["standby"]["unloads"], 12)
        self.assertEqual(a["standby"]["probes"], 42)
        self.assertEqual(a["standby"]["idle_mib"], 0)
        self.assertEqual(a["admission"]["qwen4"], dict(preserved=1561, credit_mib=216))
        self.assertEqual(a["admission"]["qwen27"], dict(preserved=1733, credit_mib=96))
        self.assertEqual(a["parked_admission"], a["admission"])
        self.assertEqual(
            a["yield_idle"]["qwen4"],
            dict(idle_release_s=1.302, freed_mib=2663.78, live_mib=0, correct=7),
        )
        self.assertEqual(
            a["yield_idle"]["qwen27"],
            dict(idle_release_s=1.494, freed_mib=16073.94, live_mib=0, correct=7),
        )
        self.assertEqual(
            a["wake_warning"], dict(evaluated=8, status=429, added_mib=1633.56, remaining_mib=0)
        )
        self.assertEqual(a["wake"]["fresh"]["completed"], 12)
        self.assertEqual(a["wake"]["reuse"]["completed"], 12)
        self.assertEqual(a["wake"]["fresh"]["wait_ms"], 489.5)
        self.assertEqual(a["wake"]["reuse"]["wait_ms"], 165.6)
        self.assertEqual(a["trim_wakes"]["ssd"]["append_s"], [1.4027, 1.4348])
        self.assertEqual(a["trim_wakes"]["fresh"]["retry_s"], [3.6129, 2.7598])
        self.assertEqual(a["branch_encoding"]["qwen27/620/retry"], [9.701, 0.159])
        self.assertEqual(a["client_windows"]["claude"]["peaks"], [64340, 26078])
        self.assertEqual(a["client_windows"]["codex"]["peaks"], [20083, 10876])
        probes = a["symbol_answers"]
        self.assertEqual([r["exact4"] for r in probes.values()], [6, 1, 7])
        self.assertEqual([r["value_visible"] for r in probes.values()], [8, 1, 7])
        self.assertEqual(probes["symbols"]["symbol_lines"], 6)
        self.assertEqual(probes["symbols"]["input4"] - probes["base"]["input4"], 58)
        self.assertEqual(probes["symbols"]["input27"] - probes["base"]["input27"], 66)
        self.assertNotIn("paths27", probes["full"])
        self.assertEqual([probes[k]["paths27"] for k in ("base", "symbols")], [1, 7])
        for n, peak, cuts in [(8, 18032, 3), (24, 22666, 11)]:
            group = a["symbol_cli"][n]
            self.assertEqual(group["uncut"]["oversized"], n - 3)
            self.assertEqual(group["symbols"]["server"], cuts)
            self.assertEqual(group["symbols"]["peak"], peak)
            self.assertEqual(group["tools"]["port"], 0)
            self.assertEqual(group["symbols"]["port"], 1)
            self.assertEqual(group["all"]["port"], 1)
        for run in a["client_windows"].values():
            self.assertEqual(run["oversized"], [5, 0])
            self.assertEqual(run["cuts"], 3)
        self.assertEqual(a["precision"]["16g64"]["edits"], 8)
        self.assertEqual(a["precision"]["4g64"]["edits"], 0)
        self.assertEqual(a["precision"]["4g32"]["edits"], 7)
        self.assertEqual(a["precision"]["4g32"]["max_kv_mib"], 146.25)
        self.assertEqual(a["branches"]["180-partial"]["new"], 3434)
        self.assertEqual(a["branches"]["190-balance"]["reused"], [768, 1280])
        self.assertEqual(a["terminal"]["positive_pairs"], 6)
        self.assertEqual(a["kernels"]["wrong_online_edits"], 2)
        self.assertEqual(a["kernels"]["retained_edits"], 8)
        self.assertEqual(a["values"]["checks"], 560)
        self.assertEqual(a["values"]["median"]["24/1"], 2.1)
        self.assertEqual(a["values"]["median"]["24/2"], 1.63)
        self.assertEqual(a["values"]["decode"], [98.7, 103.96])
        self.assertEqual(a["streamed"]["0/edit-1"], [15] * 4)
        self.assertEqual(a["streamed"]["1/edit-1"], [50] * 4)
        self.assertEqual(a["streamed"]["1/edit-8"], [49] * 4)
        self.assertEqual(a["streamed"]["1/retention-8"], [8, 8, 8, 0])
        self.assertEqual(
            a["shapes"], dict(verified=24, positions=404, changed_hidden=24, changed_picks=0)
        )

    def test_changing_decisions(self):
        runs = memory()["receipts"]
        full, old, chosen = (runs[x] for x in ("full", "first", "selected"))
        self.assertEqual([old["paths27"], chosen["paths27"]], [0, 7])
        self.assertEqual(old["bilingual"], [0, 1, 0])
        self.assertEqual(chosen["bilingual"], [1, 1, 0])
        self.assertEqual([r["both"] for r in (full, old, chosen)], [8, 0, 8])
        self.assertEqual([r["answers4"] for r in (full, old, chosen)], [5, 0, 7])
        self.assertEqual(chosen["tokens4"] - old["tokens4"], 72)
        self.assertEqual(chosen["tokens27"] - old["tokens27"], 87)

    def test_return_and_restart(self):
        a = memory()
        self.assertEqual(a["turnback"]["single"]["new"], [1153, 1153])
        self.assertEqual(a["turnback"]["saved"]["new"], [1, 1])
        self.assertEqual(a["mixed"]["qwen27"]["suffixes"], [468014, 603179, 472165])
        self.assertEqual(a["mixed"]["qwen4"]["cuts"], [93, 63, 90])
        self.assertEqual(a["bridges"][16]["disk_mib"], [242.73, 134.87])
        self.assertEqual(a["bridges"][4]["disk_mib"], [68.3, 37.95])

    def test_replay(self):
        a = analyze()
        self.assertEqual(
            [a["tools"][m]["aggregate_tps"] for m in ("base1", "mtp3", "df5")], [16.38, 24.47, 25.03]
        )
        self.assertTrue(all(h["desired_action"] == 4 for h in a["tools"].values()))
        self.assertEqual(a["boundaries"][1]["new_per_lap"], [9802, 9802])
        self.assertEqual(a["boundaries"][0]["new_per_lap"], [12767, 12767])
        self.assertEqual(a["kv_mib"][4], [72, 135, 198])
        self.assertEqual(a["kv_mib"][16], [256, 480, 704])
        self.assertEqual(a["handoff"]["none"]["completed"], 3)
        self.assertEqual(a["handoff"]["adaptive"]["completed"], 4)
        self.assertEqual(a["handoff"]["4b-rescue"]["completed"], 1)
        self.assertEqual(a["forks_passed"], 3)
        self.assertFalse(a["client"]["stress"]["exact"])
        self.assertEqual(a["client"]["stress"]["cap_hits"], 1)
        self.assertEqual(a["disk"]["27b"]["restored"], 1853)
        self.assertFalse(a["disk"]["27b"]["stable"])
        cpu = a["tokenizer_windows"]
        self.assertEqual(cpu["qwen27/7168"]["fitted_phases"], [5, 14, 128, 128])
        self.assertEqual(cpu["qwen27/28672"]["input_suffixes"], [260002, 326950])

    def test_serving_replay(self):
        a = serving()
        counts = a["standby_counts"]
        self.assertEqual(counts["qwen27/A"]["input"], 13672)
        self.assertEqual(counts["qwen4/B"]["input"], 12737)
        self.assertTrue(all(x["peak"][0] > x["peak"][1] for x in counts.values()))
        self.assertEqual(counts["qwen27/B"]["median_ms"], [182.629, 261.704])
        self.assertEqual(a["rounds"], dict(generations=34, finished=4, refused=6))
        self.assertEqual(
            a["evidence"]["qwen4"], dict(trials=7, observed=5, both=1, interrupted=0, complete=0)
        )
        self.assertEqual(a["evidence"]["qwen27"]["interrupted"], 1)
        self.assertEqual(a["failure_stops"], dict(uncapped=7, capped=3, recovery=1))
        repairs = a["repairs4"]
        self.assertEqual((repairs["requests"], repairs["status_errors"]), (31, 0))
        self.assertEqual((repairs["edited_source"], repairs["changed"], repairs["complete"]), (8, 8, 0))
        sims = a["windows"]
        self.assertEqual(sims["fewer_suffixes"], 15)
        arms = [sims[k] for k in ("handoff", "eager", "guarded")]
        self.assertEqual([r["phases"] for r in arms], [2080] * 3)
        self.assertEqual([r["cuts"] for r in arms], [371, 316, 346])
        self.assertEqual([r["changed_suffix"] for r in arms], [1916471, 2443148, 2071789])
        actual = a["physical4"]
        self.assertEqual(actual["eager"]["new"] - actual["guarded"]["new"], 282)
        self.assertEqual(actual["guarded"]["deferred"], 6)
        self.assertEqual(a["ops4"]["cancellations"], 8)
        self.assertEqual(a["ops4"]["reused"], [273, 1726, 1853])
        self.assertEqual(a["growth4"][1], [3793.6, 3823.1])
        self.assertEqual(a["lookup4"]["0/rewrite"], [125.77, 177.32, 180.19])
        large = a["lookup27"]["large"]
        self.assertEqual(large["widths"], [0, 8, 16])
        self.assertEqual(large["tps"], [33.54, 29.41, 16.20])
        self.assertEqual(large["peak"], [15735.6, 16455.1, 17608.4])
        self.assertEqual(a["lookup27"]["short"]["tps"], [40.74, 39.30])
        tiles = a["tiled27"]
        self.assertEqual([v["tps"] for v in tiles["rewrite"].values()], [26.66, 34.19, 33.6, 31.68])
        self.assertEqual(tiles["rewrite"]["5/1"]["copies"], [154, 160])
        self.assertEqual(tiles["rewrite"]["5/1"]["peak"], 15335.1)
        self.assertEqual(tiles["small"]["5/1"]["copies"], [4, 8])
        self.assertEqual([v["tps"] for v in tiles["code"].values()], [26.92, 22.30])
        checks = a["verifier_layers"]
        self.assertEqual((checks["tensors"], checks["heads"]), (8960, 45))
        self.assertEqual(checks["timing"][3]["wins"], 20)
        self.assertEqual(checks["timing"][16]["wins"], 40)
        self.assertLess(max(v["completed"] for v in a["phases4"].values()), 4)
        self.assertEqual(a["phases4"]["feedback"]["refused"], 1)
        layout = a["layouts4"]
        for restart in (0, 1):
            self.assertEqual([layout[f"0/{restart}/{one}/0"]["completed"] for one in (0, 1)], [3, 4])
            self.assertEqual([layout[f"1/{restart}/{one}/0"]["completed"] for one in (0, 1)], [2, 2])
        self.assertEqual(layout["1/1/1/1"]["followups"], 1)
        self.assertEqual(layout["1/1/1/1"]["completed"], 2)
        shape = a["shape4"]
        self.assertEqual(shape["controls"], 44)
        self.assertEqual(shape["replay512"]["shorten"], 369)
        self.assertEqual(shape["edits"]["stock"]["outcomes"], ["pass", "shape", "shape"])
        self.assertEqual(shape["edits"]["stock"]["common"], 131)
        for step, action in (("128", "limit"), ("256", "shape"), ("512", "shape")):
            self.assertEqual(shape["edits"][step]["outcomes"], [action] * 3)
        self.assertEqual(a["edits"]["qwen27"]["prepend"], [75.604, 3.943, 14, 89975])
        self.assertEqual(a["edits"]["qwen4"]["replace"][-2:], [45001, 84153])

    def test_invalid_counters_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            for entries in ("1,13,13", "1,12,-1", "1,10,9\n1,10,9"):
                (Path(d) / "trace.csv").write_text("case,input,reused\n" + entries)
                with self.assertRaises(ValueError):
                    table("trace", "case", Path(d))

    def test_head_comparison_requires_identical_target(self):
        from dataclasses import replace

        from .support import HYBRID

        alt = replace(HYBRID, draft_kind="dflash")
        verify_pair(HYBRID, alt)
        for invalid in (HYBRID, replace(alt, path=Path("/different"))):
            with self.assertRaises(ValueError):
                verify_pair(HYBRID, invalid)
