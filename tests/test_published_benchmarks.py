import csv
import unittest
from pathlib import Path

from atelier_mlx.report import standalone
from benchmarks import replay


class PublishedSamples(unittest.TestCase):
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
