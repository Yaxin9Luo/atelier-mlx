import io
import json
from contextlib import redirect_stdout
from dataclasses import replace
from unittest.mock import Mock, patch

from atelier_mlx.server import Gateway
from atelier_mlx.startup import loaded_engine
from atelier_mlx.telemetry import Monitor, sample
from atelier_mlx.tune import calibrate

from .support import HYBRID, MAC, PLAN, TEXT, HomeTest


def memory(level, swap=100):
    return dict(pressure=level, swap_mib=swap)


class StartupTests(HomeTest):
    def setUp(self):
        super().setUp()
        self.read = self.enterContext(patch("atelier_mlx.telemetry.sample"))
        self.worker = Mock()
        self.make = Mock(return_value=self.worker)
        self.monitor = Monitor({}, record=False)

    def test_load_warning_primes_in_isolation_then_rechecks_before_ready(self):
        self.read.side_effect = [memory(1), memory(2), memory(2), memory(1)]
        app = Gateway(HYBRID, replace(PLAN, output=1), MAC, idle=0.001)
        app.snapshots = object()
        self.worker.backend.disk = None

        def run(turn, update):
            self.assertIsNone(self.worker.backend.disk)
            self.assertEqual(app.availability, "warming")
            self.assertEqual((turn.scope, turn.temp, turn.cap), ("startup", 0, 1))
            update(phase="prepare")

        self.worker.run.side_effect = run
        with redirect_stdout(io.StringIO()):
            app.work(self.make)
        self.worker.reset.assert_called_once()
        self.worker.close.assert_called_once()
        self.assertIs(self.worker.backend.disk, app.snapshots)
        report = json.loads(app.monitor.file.read_text())
        self.assertEqual((report["state"], report["total"], report["rows"]), ("ready", 0, []))
        self.assertNotIn("three colors", str(report))
        self.assertEqual(report["system"]["pressure"], 1)
        self.assertGreaterEqual(report["info"]["startup"]["ready_s"], 0)

    def test_text_startup_never_generates(self):
        self.read.return_value = memory(1)
        with loaded_engine(TEXT, PLAN, self.make, self.monitor):
            self.assertEqual(self.monitor.info["startup"]["warmup_s"], 0)
            self.worker.run.assert_not_called()
        self.worker.close.assert_called_once()

    def test_preexisting_pressure_never_loads(self):
        self.read.return_value = memory(2)
        with self.assertRaisesRegex(RuntimeError, "before model load"):
            with loaded_engine(HYBRID, PLAN, self.make):
                self.fail()
        self.make.assert_not_called()

    def test_unsafe_load_never_primes_or_serves(self):
        for bad in (memory(4), memory(0), memory(2, 613), memory(1, 613), dict(pressure=2)):
            with self.subTest(bad=bad):
                self.read.side_effect = [memory(1), bad]
                self.worker.reset_mock()
                with self.assertRaises(RuntimeError):
                    with loaded_engine(HYBRID, PLAN, self.make):
                        self.fail()
                self.worker.run.assert_not_called()
                self.worker.close.assert_called_once()

    def test_critical_during_primer_clears_state_and_stops(self):
        self.read.side_effect = [memory(1), memory(2), memory(4)]
        self.worker.run.side_effect = lambda turn, update: update(phase="decode")
        app = Gateway(HYBRID, PLAN, MAC)
        with self.assertRaises(RuntimeError):
            app.work(self.make)
        self.assertTrue(app.stopping.is_set())
        self.worker.reset.assert_called_once()
        self.worker.close.assert_called_once()
        self.assertFalse(app.monitor.file.exists())

    def test_tuning_unloads_without_saving_under_persistent_warning(self):
        self.read.side_effect = [memory(1), memory(2), memory(2)]
        with patch("atelier_mlx.startup.SETTLE_SECONDS", 0), patch("atelier_mlx.tune.save") as save:
            with self.assertRaisesRegex(RuntimeError, "did not clear"):
                calibrate(HYBRID, MAC, make_engine=self.make)
            save.assert_not_called()
        self.worker.close.assert_called_once()

    def test_startup_polls_do_not_advance_long_pressure_guard(self):
        self.read.side_effect = [memory(1)] + [memory(2, 3300) for _ in range(6)]
        m = self.monitor
        m.state = "ready"
        m.refresh()
        for _ in range(3):
            m.refresh()
            self.assertEqual(m.snapshot()["state"], "pressure")
        m.refresh(tick=True)
        m.refresh(tick=True)
        self.assertFalse(m.abort)
        m.refresh(tick=True)
        self.assertTrue(m.abort)
        self.assertEqual(m.availability, "stopping")

    def test_missing_gpu_statistics_do_not_hide_swap(self):
        with (
            patch(
                "atelier_mlx.telemetry.subprocess.check_output",
                side_effect=[OSError(), b"Swapouts: 256."],
            ),
            patch("atelier_mlx.telemetry.os.sysconf", return_value=16384),
        ):
            self.assertEqual(sample(), {"pressure": 1, "swap_mib": 4})
