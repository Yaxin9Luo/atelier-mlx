import json
import threading
from unittest.mock import patch

from atelier_mlx.bench import benchmark, summarize
from atelier_mlx.engine import Completion
from atelier_mlx.telemetry import timing_window
from atelier_mlx.tune import calibrate, read_profile

from .support import MAC, PLAN, TEXT, HomeTest


class Paired:
    def __init__(self, *args):
        self.closed = False
        self.calls = 0

    def reset(self):
        self.previous = None

    def close(self):
        self.closed = True

    def run(self, turn, keep_tokens=False):
        self.calls += 1
        text = turn.messages[0]["content"]
        hit = 0 if not self.previous else 99 if text == self.previous else 85
        self.previous = text
        return Completion(
            [],
            dict(
                input=100,
                output=16,
                reused=hit,
                seconds=1 if hit else 2,
                ttft_s=0.1 if hit else 1,
                decode_tps=16,
                peak_mib=100,
                raw="private-text",
            ),
            "length",
            tuple(range(16)),
        )


class BenchTests(HomeTest):
    def setUp(self):
        super().setUp()
        self.enterContext(patch("atelier_mlx.telemetry.read_vm", return_value=None))
        self.memory = self.enterContext(patch("atelier_mlx.telemetry.sample"))
        self.memory.side_effect = lambda: dict(pressure=1, swap_mib=100)

    def test_pressure_recovers_before_endpoint(self):
        seen = threading.Event()

        def warning():
            seen.set()
            return 2

        with patch("atelier_mlx.telemetry.pressure", side_effect=warning):
            with timing_window(interval=0.001) as system:
                self.assertTrue(seen.wait(2))
        self.assertEqual((system["pressure"], system["peak_pressure"]), (1, 2))
        self.assertTrue(system["timing_unstable"])

    @patch("atelier_mlx.bench.pressure", return_value=1)
    def test_swap_growth_or_missing_reading_withholds_both_ratios(self, _):
        for end in (dict(pressure=1, swap_mib=106), dict(pressure=1)):
            with self.subTest(end=end):
                self.memory.side_effect = [dict(pressure=1, swap_mib=100) for _ in range(4)] + [end]
                data = benchmark(TEXT, MAC, PLAN, make_engine=Paired)
                self.assertTrue(data["system"]["timing_unstable"])
                self.assertEqual(data["system"].get("swap_mib"), 6 if "swap_mib" in end else None)
                for pair in data["info"]["benchmark"]:
                    self.assertEqual(pair["matched"], 2)
                    self.assertFalse(pair["valid"])
                    self.assertIsNone(pair["paired"])
                    self.assertIsNone(pair["overall"])
                    self.assertEqual(pair["cold_s"], 1)

    @patch("atelier_mlx.tune.pressure", return_value=1)
    def test_stable_tuning_writes_profile_and_unloads(self, _):
        engine = Paired()
        profile = calibrate(TEXT, MAC, make_engine=lambda *_: engine)
        self.assertTrue(engine.closed)
        self.assertEqual(engine.calls, 18)
        self.assertEqual(profile["pick"], profile["baseline"])
        self.assertEqual(read_profile(TEXT, MAC), profile)

    @patch("atelier_mlx.tune.pressure", return_value=1)
    def test_tuning_refuses_unstable_measurements(self, _):
        self.memory.side_effect = [dict(pressure=1, swap_mib=100) for _ in range(4)] + [
            dict(pressure=1, swap_mib=150)
        ]
        with patch("atelier_mlx.tune.save") as write:
            with self.assertRaisesRegex(ValueError, "No calibration written"):
                calibrate(TEXT, MAC, make_engine=Paired)
            write.assert_not_called()

    @patch("atelier_mlx.bench.pressure", return_value=1)
    def test_unmeasured_warmup_and_declared_pairs(self, _):
        engine = Paired()
        data = benchmark(TEXT, MAC, PLAN, make_engine=lambda *_: engine)
        self.assertTrue(engine.closed)
        self.assertEqual(engine.calls, 9)
        self.assertEqual(data["total"], 8)
        self.assertEqual([r["reused"] for r in data["rows"]], [0, 99, 85, 0] * 2)
        self.assertNotIn("private-text", json.dumps(data))
        for pair in data["info"]["benchmark"]:
            self.assertEqual((pair["paired"], pair["overall"], pair["matched"]), (10, 2, 2))

    @patch("atelier_mlx.bench.pressure", return_value=1)
    def test_hide_speedups_on_mismatch_and_false_hits(self, _):
        data = benchmark(TEXT, MAC, PLAN, make_engine=Paired)
        rows = data["rows"]
        rows[1]["exact"] = 0
        rows[2]["reused"] = 0
        for pair in summarize(rows):
            self.assertIsNone(pair["overall"])
            self.assertIsNone(pair["paired"])
        with self.assertRaises(ValueError):
            summarize(rows[:-1])

    def test_memory_warning_abandons_run_and_releases_backend(self):
        engine = Paired()
        with patch("atelier_mlx.bench.pressure", side_effect=[1, 2]), self.assertRaises(RuntimeError):
            benchmark(TEXT, MAC, PLAN, make_engine=lambda *_: engine)
        self.assertTrue(engine.closed)
        self.assertEqual(engine.calls, 1)
