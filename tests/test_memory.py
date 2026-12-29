from unittest import TestCase
from unittest.mock import patch

from atelier_mlx.memory import MemoryStop, Reading, Swaps, WorkerGuard, read_vm, start_budget
from atelier_mlx.telemetry import Monitor

from .support import HYBRID


class FenceTests(TestCase):
    def test_late_prefill_group_is_never_admitted_after_a_mid_chunk_interruption(self):
        from types import SimpleNamespace

        from atelier_mlx.backends.vision import settle_prefill

        layers = [SimpleNamespace(state=i) for i in range(19)]
        groups = []
        checks = []

        def stop():
            checks.append(len(groups))
            if len(checks) == 2:
                raise MemoryStop()

        with self.assertRaises(MemoryStop):
            settle_prefill(layers, groups.append, stop)
        self.assertEqual([len(x) for x in groups], [8, 8])
        self.assertEqual(checks, [1, 2])
        groups.clear()
        settle_prefill(layers, groups.append, lambda: None)
        self.assertEqual([len(x) for x in groups], [8, 8, 3])
        self.assertEqual(sum(groups, []), list(range(19)))
        groups.clear()
        settle_prefill(layers, groups.append)
        self.assertEqual(groups, [list(range(19))])

    def test_mach_speculative_pages_are_in_both_free_and_external_totals(self):
        # 16 KiB pages on Apple Silicon. Values are the same fields returned
        # by HOST_VM_INFO64 in 32-bit word order, including 64-bit swapouts.
        class Kernel:
            def host_statistics64(self, host, flavor, words, n):
                n._obj.value = 40
                words[0] = 341671 + 152099
                words[22] = 30986  # purgeable count is a different field
                words[23] = 152099
                words[30] = 1485723
                words[34] = 989009
                return 0

            def sysctlbyname(self, key, level, length, value, size):
                level._obj.value = 1
                return 0

        with patch("atelier_mlx.memory._native", return_value=(Kernel(), 1, 16384)):
            self.assertEqual(read_vm(), Reading(1, 23214, (341671 + 989009) // 64))

    def test_monotone_sliding_counter(self):
        track = Swaps()
        self.assertEqual(track.add(22000, 0), 0)
        self.assertEqual(track.add(22130, 0.25), 130)
        self.assertEqual(track.add(22144, 8), 144)
        self.assertEqual(track.add(22145, 8.01), 15)
        self.assertEqual(track.add(22240, 100), 0)
        self.assertEqual(track.add(0, 101), 0)

    @patch("atelier_mlx.telemetry.read_vm")
    def test_macos_pressure_can_stay_normal_during_swap_storm(self, read):
        m = Monitor({}, record=False)
        m.state = "ready"
        read.side_effect = [Reading(1, 21000 + v, 1800) for v in (0, 127, 128, 351, 512, 512)]
        for state in ("ready", "ready", "pressure", "pressure", "stopping", "stopping"):
            m.pulse()
            self.assertEqual(m.availability, state)
        self.assertEqual(m.system["swap_recent_mib"], 512)
        self.assertEqual(m.info["memory_stop"], "swap")
        self.assertTrue(m.abort)

    @patch("atelier_mlx.telemetry.read_vm")
    def test_fallback_and_no_time_bias_after_burst(self, read):
        m = Monitor({}, record=False)
        m.state = "ready"
        read.side_effect = [Reading(1, 999, 200), Reading(1, 1170, 150), None, Reading(1, 1170, 200)]
        with patch("atelier_mlx.memory.time.monotonic", side_effect=[1, 2, 12]):
            for expected in ("ready", "pressure", "pressure", "ready"):
                m.pulse()
                self.assertEqual(m.availability, expected)
        self.assertFalse(m.abort)
        self.assertEqual(m.info["peak_swap_8s_mib"], 171)

    @patch("atelier_mlx.telemetry.sample")
    def test_fallback_full_samples_guard_a_burst_even_when_pressure_is_normal(self, sample):
        m = Monitor({}, record=False)
        sample.side_effect = [dict(pressure=1, swap_mib=v) for v in (1200, 1712)]
        m.refresh(tick=True)
        self.assertFalse(m.abort)
        m.refresh(tick=True)
        self.assertTrue(m.abort)

    @patch("atelier_mlx.memory._native", return_value=None)
    def test_no_probe(self, _):
        self.assertIsNone(read_vm())

    @patch("atelier_mlx.memory.read_vm")
    def test_worker_start_checks_only_when_a_native_sample_is_available(self, read):
        read.return_value = None
        WorkerGuard(HYBRID)
        read.return_value = Reading(1, 7000, start_budget(HYBRID) - 1)
        with self.assertRaisesRegex(MemoryStop, "before load"):
            WorkerGuard(HYBRID)

    @patch("atelier_mlx.memory.read_vm")
    def test_standalone_run_check_frequency_and_emergency(self, read):
        read.side_effect = [Reading(1, 21000, 24000), Reading(1, 21512, 2200)]
        with patch("atelier_mlx.memory.time.monotonic", side_effect=[1, 1.02, 1.2, 1.3]):
            guard = WorkerGuard(HYBRID)
            guard.check()
            guard.check()
            self.assertEqual(read.call_count, 1)
            with self.assertRaisesRegex(MemoryStop, "swap-out"):
                guard.check()
