import csv
import unittest
from pathlib import Path
from statistics import median

from atelier_mlx.report import standalone
from benchmarks import replay, replay27


class PublishedSamples(unittest.TestCase):
    def test_agent_replay_reconciles_request_and_task_records(self):
        first = replay27.snapshot()
        runs = [first, *first["alternatives"]]
        self.assertEqual([len(r["rows"]) for r in runs], [16, 16, 14, 7, 7])
        self.assertEqual([sum(s.get("handoff", 0) for s in r["rows"]) for r in runs], [1, 3, 0, 0, 0])
        self.assertEqual([s["rows"][2]["reused"] for s in runs[3:]], [1836, 0])
        for run in runs:
            self.assertNotIn("since", run["info"])
            for row in run["rows"]:
                self.assertTrue(row.keys().isdisjoint(("prompt", "at", "text", "arguments", "scope")))
        self.assertIn("1,764", standalone(first))

    def test_4b_evidence_and_offline_report(self):
        data = replay.snapshot()
        self.assertEqual(len(data["rows"]), 12)
        self.assertNotIn("since", data["info"])
        self.assertTrue(all("at" not in r and "prompt" not in r for r in data["rows"]))
        self.assertIn('id="snapshot"', standalone(data))
        for item, case, count, ratio in zip(
            data["info"]["benchmark"], ("repeat", "suffix"), (2197, 2184), (2.98, 3.03), strict=True
        ):
            self.assertEqual(item["scenario"], case)
            self.assertTrue(item["valid"])
            self.assertEqual((item["count"], item["matched"]), (3, 3))
            self.assertEqual((item["positions"], item["total"]), (3 * count, 3 * 2198))
            self.assertAlmostEqual(item["overall"], ratio, places=2)

    def test_resident_27b_paths_are_paired_before_reporting_retry_gain(self):
        with (replay.ROOT / "m4-max-qwen3.8-27b-prefix.csv").open(encoding="utf-8", newline="") as fp:
            rows = list(csv.DictReader(fp))
        self.assertEqual(len(rows), 20)
        self.assertEqual([int(r["sequence"]) for r in rows], list(range(1, 21)))
        self.assertEqual(
            [r["path"] for r in rows[::5]], ["6fc9532", "checkpoint", "checkpoint", "6fc9532"]
        )
        references = set()
        for row in rows:
            self.assertEqual((row["input"], row["output"]), ("2203", "48"))
            variant = row["input_variant"]
            self.assertEqual(row["agreement"], "exact" if variant in references else "reference")
            references.add(variant)
        self.assertEqual(references, {"0", "1"})
        old, new = (
            [r for r in rows if r["path"] == version and r["scenario"] == "repeat"]
            for version in ("6fc9532", "checkpoint")
        )
        pairs = list(zip(old, new, strict=True))
        self.assertEqual(len(pairs), 6)
        for a, b in pairs:
            self.assertEqual((a["lap"], a["input_variant"]), (b["lap"], b["input_variant"]))
            self.assertEqual((a["reused"], b["reused"]), ("2075", "2202"))
        note = (replay.ROOT / "prefix27.md").read_text(encoding="utf-8")
        for field in ("ttft_s", "seconds"):
            paired = median(float(a[field]) / float(b[field]) for a, b in pairs)
            self.assertIn(f"{paired:.2f}×", note)
            times = [median(float(r[field]) for r in group) for group in (old, new)]
            self.assertIn(f"{times[0]:.3f} → {times[1]:.3f} s", note)

    def test_27b_archived_rates_use_same_input_and_temperature(self):
        with (replay.ROOT / "mtp27-historical.csv").open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 15)
        conditions = set()
        for start in range(0, len(rows), 3):
            group = rows[start : start + 3]
            self.assertEqual([r["block"] for r in group], ["1", "2", "3"])
            inputs = {(r["input"], r["output"], r["temperature"]) for r in group}
            self.assertEqual(len(inputs), 1)
            conditions.update(inputs)
            base = float(group[0]["median_tps"])
            for row in group:
                pair = float(row["decode_tps_forward"]), float(row["decode_tps_reverse"])
                median = sum(pair) / 2
                self.assertEqual(row["both_exact"], "1")
                self.assertAlmostEqual(median, float(row["median_tps"]), delta=0.000001)
                self.assertAlmostEqual(median / base, float(row["relative_to_single"]), delta=0.000001)
        self.assertEqual(len(conditions), 5)

    def test_documented_ratios_and_rates_match_samples(self):
        measures = replay.snapshot()["info"]["benchmark"]
        with (replay.ROOT / "mtp27-historical.csv").open(encoding="utf-8") as handle:
            code = [
                row
                for row in csv.DictReader(handle)
                if row["input"] == "7077" and row["temperature"] == "0.0" and row["block"] in ("1", "3")
            ]
        for name in ("README.md", "README.zh-CN.md"):
            text = (Path(__file__).resolve().parents[1] / name).read_text(encoding="utf-8")
            for scenario in measures:
                self.assertIn(f"{scenario['overall']:.2f}×", text)
            for row in code:
                self.assertIn(f"{float(row['median_tps']):.2f}", text)
