import io
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from dataclasses import replace
from unittest.mock import Mock, patch

from atelier_mlx.backends.vision import materialize_text
from atelier_mlx.memory import Reading
from atelier_mlx.server import Gateway
from atelier_mlx.startup import WakeDeferred, loaded_engine
from atelier_mlx.telemetry import Monitor, sample
from atelier_mlx.tune import calibrate

from .support import HYBRID, MAC, PLAN, TEXT, HomeTest


def memory(level, swap=100):
    return dict(pressure=level, swap_mib=swap)


class StartupTests(HomeTest):
    def test_reserved_wake_pauses_before_loading_further_decoder_groups(self):
        model = Mock(layers=[Mock() for _ in range(64)])
        for sensor in (Reading(2, 0, 6400), Reading(1, 129, 8200), Reading(1, 0, 1199)):
            evaluate = Mock()

            class Factory:
                def __init__(self, spec, plan, *, resources, load_check, evaluate=evaluate):
                    materialize_text(model, evaluate, load_check)

            mon = Monitor({}, record=False)
            self.vm.side_effect = [Reading(1, 0, 23000), Reading(1, 0, 22000), sensor]
            with patch("atelier_mlx.startup.Engine", Factory), self.assertRaises(WakeDeferred):
                with loaded_engine(HYBRID, PLAN, Factory, mon, wake_margin=1200):
                    self.fail("Unexpected admission")
            evaluate.assert_called_once()
            self.assertFalse(mon.abort)
            self.assertNotIn("loading", mon.info)
        model.layers[8].parameters.assert_not_called()

    def test_disconnected_cold_request_closes_primer_only(self):
        cancel = threading.Event()
        self.vm.return_value = Reading(1, 0, 12000)

        def run(turn, update):
            cancel.set()
            update()

        self.worker.run.side_effect = run
        with self.assertRaises(WakeDeferred):
            with loaded_engine(HYBRID, PLAN, self.make, self.monitor, wake_cancel=cancel):
                self.fail("Disconnected user reached generation")
        self.worker.reset.assert_called_once()
        self.worker.close.assert_called_once()
        self.assertFalse(self.monitor.abort)

    def test_decoder_load_checks_each_group_before_requesting_more_weights(self):
        model = Mock(layers=[Mock() for _ in range(19)])
        for i, layer in enumerate(model.layers):
            layer.parameters.return_value = i
        groups, checks = [], []
        materialize_text(model, groups.append, lambda i, n: checks.append((i, n)))
        self.assertEqual(checks, [(0, 19), (8, 19), (16, 19), (19, 19)])
        self.assertEqual([len(item) for item in groups[:-1]], [8, 8, 3])
        self.assertEqual(sum(groups[:-1], []), list(range(19)))
        self.assertIs(groups[-1], model.parameters.return_value)
        groups.clear()
        materialize_text(model, groups.append, None)
        self.assertEqual(groups, [model.parameters.return_value])

    def test_critical_pressure_aborts_loading_before_the_next_group(self):
        model = Mock(layers=[Mock() for _ in range(64)])
        evaluate = Mock()

        class Factory:
            def __init__(self, spec, plan, *, resources, load_check):
                materialize_text(model, evaluate, load_check)

        def sensor():
            if not evaluate.call_count:
                return Reading(1, 0, 24000)
            self.assertEqual(self.monitor.info["loading"], {"done": 0, "layers": 64})
            return Reading(4, 0, 1024)

        self.vm.side_effect = sensor
        with patch("atelier_mlx.startup.Engine", Factory):
            with self.assertRaisesRegex(RuntimeError, "Unsafe"):
                with loaded_engine(HYBRID, PLAN, Factory, self.monitor):
                    self.fail("Unexpectedly loaded all weights")
        evaluate.assert_called_once()
        model.layers[8].parameters.assert_not_called()
        model.parameters.assert_not_called()
        self.assertNotIn("loading", self.monitor.info)

    def test_one_warning_reclaims_hybrid_marks_even_without_an_idle_pool(self):
        app = Gateway(HYBRID, PLAN, MAC, record=False)
        app.last_inference = 1
        app.monitor.system = memory(2)
        self.worker.shed_idle.return_value = 3 * 1024**2
        app.maintain(self.worker)
        self.worker.shed_idle.assert_called_once_with()
        self.worker.release_prefixes.assert_not_called()
        self.assertEqual(app.monitor.info["pressure_evicted_mib"], 3)

    def test_swap_and_warning_shed_idle_then_drop_prefixes_without_unloading(self):
        app = Gateway(HYBRID, replace(PLAN, hot_mib=512), MAC, record=False)
        app.last_inference = 1
        m = app.monitor
        self.read.side_effect = [memory(1), memory(1, 420), memory(2, 420), memory(2, 420)]
        m.refresh(tick=True)
        self.worker.shed_idle.return_value = 128 * 1024**2
        self.worker.release_prefixes.return_value = 512 * 1024**2
        app.maintain(self.worker)
        self.worker.shed_idle.assert_not_called()
        m.refresh(tick=True)
        app.maintain(self.worker)
        self.worker.shed_idle.assert_called_once()
        self.worker.shed_idle.return_value = 0
        m.refresh(tick=True)
        app.maintain(self.worker)
        self.worker.release_prefixes.assert_not_called()
        m.refresh(tick=True)
        app.maintain(self.worker)
        app.maintain(self.worker)
        self.worker.release_prefixes.assert_called_once()
        self.assertEqual(m.info["pressure_evicted_mib"], 640)
        self.assertFalse(m.abort)
        self.assertFalse(app.stopping.is_set())

    def test_expire_ram_once_keeps_the_model_and_clears_no_clock_on_count(self):
        app = Gateway(HYBRID, PLAN, MAC, record=False, cache_idle=4)
        self.worker.release_prefixes.return_value = 22 * 1024**2
        with patch("atelier_mlx.server.time.monotonic", return_value=100):
            app.maintain(self.worker)
            app.last_inference = 97
            app.maintain(self.worker)
            self.worker.release_prefixes.assert_not_called()
            app.last_inference = 96
            app.maintain(self.worker)
            app.maintain(self.worker)
        self.worker.release_prefixes.assert_called_once()
        self.assertEqual(app.monitor.info["expiry_evicted_mib"], 22)
        self.assertFalse(app.stopping.is_set())

    def test_expire_older_branches_during_traffic_without_expiring_live_prefix(self):
        plan = replace(PLAN, hot_mib=512)
        app = Gateway(HYBRID, plan, MAC, record=False, cache_idle=30)
        self.worker.shed_idle.return_value = 33 * 1024**2
        app.last_inference = 98
        with patch("atelier_mlx.server.time.monotonic", return_value=100):
            app.maintain(self.worker)
        self.worker.shed_idle.assert_called_once_with(30)
        self.worker.release_prefixes.assert_not_called()
        self.assertEqual(app.monitor.info["expiry_evicted_mib"], 33)
        self.assertEqual(app.last_inference, 98)

    def setUp(self):
        super().setUp()
        self.vm = self.enterContext(patch("atelier_mlx.telemetry.read_vm", return_value=None))
        self.read = self.enterContext(patch("atelier_mlx.telemetry.sample"))
        self.worker = Mock()
        self.make = Mock(return_value=self.worker)
        self.monitor = Monitor({}, record=False)

    def test_vm_only_startup_checks_every_phase_without_sampling_gpu(self):
        self.vm.side_effect = [Reading(level, 300, 6000) for level in (1, 2, 2, 2, 1)]
        self.read.side_effect = AssertionError("Slow path on a healthy VM probe")

        def run(turn, update):
            update(phase="prefill")
            update(phase="decode")

        self.worker.run.side_effect = run
        with loaded_engine(HYBRID, PLAN, self.make, self.monitor):
            self.assertEqual(self.monitor.system["reclaimable_mib"], 6000)
            self.assertEqual(self.monitor.bad, 0)
            self.assertEqual(self.vm.call_count, 5)
        self.read.assert_not_called()
        self.worker.close.assert_called_once()

    def test_hybrid_primer_stops_on_a_vm_swap_burst(self):
        self.vm.side_effect = [Reading(1, n, 6000) for n in (30, 80, 542)]
        self.read.side_effect = AssertionError("Slow path on a healthy VM probe")
        self.worker.run.side_effect = lambda turn, update: update(phase="decode")
        with self.assertRaises(RuntimeError):
            with loaded_engine(HYBRID, PLAN, self.make, self.monitor):
                self.fail("Swap burst during startup")
        self.assertTrue(self.monitor.abort)
        self.worker.reset.assert_called_once()
        self.worker.close.assert_called_once()

    def test_slow_gpu_sample_does_not_block_an_urgent_vm_check(self):
        entered, stop = threading.Event(), threading.Event()
        self.vm.side_effect = [Reading(1, 700, 20000), Reading(2, 740, 5000)]

        def gpu():
            entered.set()
            self.assertTrue(stop.wait(4))
            return {"gpu": 15}

        with patch("atelier_mlx.telemetry.gpu_sample", gpu), ThreadPoolExecutor(2) as pool:
            watching = pool.submit(self.monitor.watch, stop)
            try:
                self.assertTrue(entered.wait(2))
                data = pool.submit(self.monitor.pulse).result(timeout=1)
                self.assertEqual(data["reclaimable_mib"], 20000)
            finally:
                stop.set()
            watching.result(timeout=2)
        self.assertEqual(self.monitor.system["gpu"], 15)
        self.assertEqual(self.monitor.system["swap_recent_mib"], 40)
        self.assertEqual(self.monitor.system["reclaimable_mib"], 5000)
        self.assertEqual(self.monitor.bad, 1)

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
