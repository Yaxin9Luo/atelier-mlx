import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

from atelier_mlx.backends.text import parent_end
from atelier_mlx.cache import Checkpoints
from atelier_mlx.config import MIB, policy
from atelier_mlx.resident import Branches, Prompt, aligned_boundary, parking_limit

from .support import HYBRID, MAC, TEXT


class Backend:
    def __init__(self):
        self.active = None

    def prompt(self):
        return self.active

    def activate(self, entry):
        self.active = entry


def turn(scope, images=()):
    return SimpleNamespace(scope=scope, images=images)


def entry(tag, num=320, kib=384, marks=None):
    return Prompt([tag] * num, object(), kib * 1024, marks)


class BranchTests(unittest.TestCase):
    def test_reserve_preview_and_switch_select_the_same_recurrent_cursor(self):
        pool = Branches(3)
        parked = entry(1, 1400, marks=(550, 800, 1399))
        pool.park("work", parked)
        backend = Backend()
        backend.active = entry(2, 1024, marks=(1023,))
        before = (pool.used, parked.parked_at, backend.active)
        ids = [1] * 1100 + [0] * 400
        for name, tokens, expected in (
            ("unrelated", ids, 0),
            ("work", ids, 800),
            ("work", [1] * 500, 0),
            ("side", [2] * 1024, 1023),
        ):
            self.assertEqual(pool.credit(backend.active, "side", turn(name), tokens), expected)
        self.assertEqual(pool.credit(backend.active, "side", turn("work", [{}]), ids), 0)
        self.assertEqual((pool.used, parked.parked_at, backend.active), before)
        self.assertEqual(pool.idle, [("work", parked)])
        stats = {}
        pool.switch(backend, "side", turn("work"), ids, stats)
        self.assertIs(backend.active, parked)
        self.assertEqual(stats["hot_hit"], 1)
        self.assertEqual(backend.active.usable(1100, len(ids)), 800)

    def test_reserve_preview_excludes_copies_and_rebalancing(self):
        pool = Branches(1)
        stored = entry(4, 1000)
        pool.park("work", stored)
        large = entry(8, 1400, kib=1152)
        with patch.object(large, "fit", side_effect=AssertionError):
            self.assertEqual(pool.credit(large, "side", turn("work"), [4] * 1000), 0)
        current = entry(9, 1600)
        with patch.object(current, "fork", side_effect=AssertionError):
            # The prefix is long, but keeping both branches would copy it.
            self.assertEqual(pool.credit(current, "side", turn("side"), [9] * 700 + [2]), 0)
            self.assertEqual(pool.credit(current, "side", turn("side"), [9] * 1599 + [2]), 1599)
        stored.prefill = (517, 128)
        self.assertEqual(pool.credit(None, "side", turn("work"), [4] * 900, aligned=128), 512)
        self.assertEqual(pool.credit(None, "side", turn("work"), [4] * 900, aligned=256), 0)

    def test_durable_parent_preserves_both_a_tail_margin_and_chunk_alignment(self):
        # Next tool result shares 1523 positions. Position 1536 would miss.
        self.assertEqual(parent_end(1562, 1561, 512, 512), 1024)
        self.assertEqual(parent_end(1562, 1561, 512, None), 1434)
        self.assertEqual(parent_end(1562, 1561, 0, 512), 1536)
        self.assertEqual(parent_end(1562, 1561, 0, None), 1561)
        self.assertEqual(parent_end(1562, 900, 512, 512), 512)
        self.assertEqual(parent_end(110, 109, 512, 512), 0)

    def test_aligned_reuse_only_counts_cold_prefill_rows(self):
        # An edit inside a chunk cannot reuse its leading rows. The old
        # assistant output must never be mistaken for prefill on an append.
        self.assertEqual(aligned_boundary(408, (419, 128), (419, 128)), 384)
        self.assertEqual(aligned_boundary(419, (419, 128), (419, 128)), 419)
        self.assertEqual(aligned_boundary(608, (419, 128), (700, 128)), 384)
        self.assertEqual(aligned_boundary(300, (419, 128), (300, 128)), 256)
        self.assertEqual(aligned_boundary(419, (419, 128), (419, 256)), 0)
        self.assertEqual(aligned_boundary(419, None, (419, 128)), 0)
        self.assertEqual(aligned_boundary(408, (419, 512), (419, 512)), 0)
        for n in range(1, 210, 3):
            for k in range(1, 230, 5):
                got = aligned_boundary(min(n + 15, k), (n, 32), (k, 32))
                self.assertLessEqual(got, min(n, k))
                self.assertTrue(got % 32 == 0 or (got == n == k))
        plain = policy(TEXT, MAC)
        self.assertNotIn("aligned_prefill", plain.public())
        self.assertTrue(replace(plain, aligned_prefill=True).public()["aligned_prefill"])
        with self.assertRaises(ValueError):
            replace(plain, aligned_prefill=1)

    def test_aligned_branch_selection_prefers_applicable_cache(self):
        b = Backend()
        pool = Branches(4)
        stored = entry(7, 400)
        stored.prefill = (399, 128)
        pool.park("p", stored)
        b.active = entry(7, 400)
        b.active.prefill = (255, 128)
        stats = {}
        pool.switch(b, "p", turn("p"), [7] * 400, stats, aligned=128)
        self.assertIs(b.active, stored)
        self.assertTrue(stats["hot_hit"])
        self.assertEqual(b.active.usable(400, 400, 128), 399)

    def test_large_fork_previews_the_exact_affordable_boundary(self):
        # An active hybrid branch can be much larger than the idle cap.
        bank = Checkpoints("owner")
        bank.ids = [9] * 4100
        layer = SimpleNamespace(
            offset=4100,
            step=256,
            keys=SimpleNamespace(shape=(1, 1, 4352, 1)),
            nbytes=272 * MIB,
        )
        bank.state = [layer]
        bank.prompt_end = 4100
        bank.marks = {
            n: [(object, [SimpleNamespace(nbytes=147 * MIB)], None, None)]
            for n in (256, 1536, 4099, 4100)
        }
        current = Prompt(bank.ids, bank, 860 * MIB, tuple(bank.marks))
        self.assertEqual(current.parkable(320 * MIB), 1536)
        self.assertEqual(current.parkable(512 * MIB), 4099)
        self.assertEqual(current.parkable(160 * MIB), 0)
        backend = Backend()
        backend.active = current
        trial = Branches(320)
        with (
            patch.object(current, "fork", return_value=entry(5)) as split,
            patch.object(trial, "park") as park,
        ):
            trial.switch(backend, "a", turn("a"), [9] * 1400 + [2] * 15, {})
            split.assert_not_called()
            park.assert_not_called()
            # This detour shares a much shallower root, so preserving the
            # 1,536 checkpoint can save more than 512 prefill positions.
            trial.switch(backend, "a", turn("a"), [9] * 330 + [2] * 15, {})
            split.assert_called_once_with(256)
            park.assert_called_once()
        self.assertEqual(layer.offset, 4100)
        self.assertEqual(tuple(bank.marks), current.marks)

    def test_preview_plain_text_respects_page_rounding(self):
        layer = SimpleNamespace(
            offset=2741,
            step=256,
            keys=SimpleNamespace(shape=(1, 8, 2816, 128)),
            nbytes=396 * MIB,
            is_trimmable=lambda: True,
        )
        main = Prompt([7] * 2741, [layer], layer.nbytes)
        self.assertEqual(main.parkable(180 * MIB), 1024)
        self.assertEqual(main.parkable(144 * MIB), 768)
        self.assertEqual(main.parkable(0), 0)
        self.assertEqual(layer.offset, 2741)

    def test_branch_clock_is_independent_of_other_traffic(self):
        pool = Branches(1)
        a, b = entry(3, kib=20), entry(4, kib=23)
        with patch("atelier_mlx.resident.time.monotonic", side_effect=(10, 13, 16)):
            pool.park("first", a)
            pool.park("second", b)
            self.assertEqual(pool.expire(0, now=15), 0)
            self.assertEqual(pool.expire(5, now=14.99), 0)
            self.assertEqual(pool.expire(5, now=15), a.charge)
            self.assertEqual(pool.used, b.charge)
            pool.park("first", a)
            self.assertEqual(pool.expire(5, now=18), b.charge)
            self.assertEqual(pool.idle, [("first", a)])
            self.assertEqual(pool.expire(5, now=21), a.charge)
        self.assertEqual(pool.used, 0)
        self.assertEqual(pool.evictions, 3)

    def test_parking_counts_one_actual_recurrence_and_whole_pages(self):
        # Approximate a 27B branch, then a lower precision with metadata.
        layer = SimpleNamespace(
            offset=768, step=256, keys=SimpleNamespace(shape=(1, 1, 1024, 1)), nbytes=64 * MIB
        )
        state = [layer, SimpleNamespace(cache=[None, SimpleNamespace(nbytes=147 * MIB)])]
        self.assertEqual(parking_limit(state, 320 * MIB), 2560)
        self.assertEqual(parking_limit(state, 146 * MIB), 0)
        layer.nbytes = 18 * MIB
        layer.keys = (layer.keys, layer.keys)
        self.assertEqual(parking_limit(state, 320 * MIB), 9728)

    def test_select_uses_compatible_prefix_in_the_requested_scope_only(self):
        pool = Branches(1)
        backend = Backend()
        a, b = entry(10), entry(10)
        backend.active = a
        stats = {}
        pool.switch(backend, "a", turn("b"), b.ids, stats)
        self.assertEqual(stats["hot_hit"], 0)
        self.assertIsNone(backend.active)
        self.assertEqual(pool.used, a.charge)
        backend.active = b
        pool.switch(backend, "b", turn("a"), a.ids, stats)
        self.assertEqual(stats["hot_hit"], 1)
        self.assertIs(backend.active, a)
        self.assertIs(pool.idle[0][1], b)
        self.assertEqual(pool.used, b.charge)
        self.assertEqual(pool.evictions, 0)
        self.assertEqual(pool.clear(), b.charge)
        self.assertFalse(pool.idle)
        self.assertEqual(pool.used, 0)

    def test_best_recurrent_boundary_wins_not_largest_text_overlap(self):
        pool = Branches(2)
        first = entry(3, marks=(50, 319))
        better = entry(3, marks=(182, 280))
        weaker = entry(3, marks=(141, 300))
        pool.park("a", better)
        pool.park("a", weaker)
        b = Backend()
        b.active = first
        stats = {}
        pool.switch(b, "a", turn("a"), [3] * 200 + [4] * 99, stats)
        self.assertIs(b.active, better)
        self.assertEqual([x[1] for x in pool.idle], [weaker, first])
        self.assertEqual(pool.used, first.charge + weaker.charge)
        self.assertEqual(stats["hot_hit"], 1)
        pool.switch(b, "a", turn("a"), [3] * 320, stats)
        self.assertIs(b.active, first)
        self.assertNotIn(first, [e for _, e in pool.idle])

    def test_expensive_branch_survives_an_unrelated_short_turn(self):
        pool = Branches(2)
        b = Backend()
        b.active = big = entry(27)
        pool.switch(b, "a", turn("a"), [4, 5], {})
        self.assertIsNone(b.active)
        self.assertIs(pool.idle[0][1], big)
        b.active = entry(4, num=10)
        stats = {}
        pool.switch(b, "a", turn("a"), [27] * 320, stats)
        self.assertIs(b.active, big)
        self.assertEqual(stats["hot_hit"], 1)

    def test_no_text_slot_reused_on_image_transition(self):
        pool = Branches(2)
        b = Backend()
        pool.park("a", entry(4))
        pool.switch(b, None, turn("a", [{}]), [4] * 350, {})
        self.assertIsNone(b.active)
        self.assertEqual(len(pool.idle), 1)

    def test_bytes_and_cardinality_are_both_bounded(self):
        pool = Branches(1)
        for i in range(20):
            pool.park(str(i), entry(i))
            self.assertLessEqual(pool.used, MIB)
        self.assertEqual([x[0] for x in pool.idle], ["18", "19"])
        pool.park("huge", entry(343, kib=1025))
        self.assertEqual(len(pool.idle), 2)
        self.assertEqual(pool.evictions, 19)
        pool.clear()
        for i in range(20):
            pool.park(str(i), entry(i, kib=1))
        self.assertEqual(len(pool.idle), 8)
        self.assertEqual(pool.used, sum(x[1].charge for x in pool.idle))

    def test_plan_reserves_hot_budget_without_changing_the_default(self):
        self.assertNotIn("hot_mib", policy(TEXT, MAC).public())
        with self.assertRaises(ValueError):
            policy(HYBRID, MAC, hot_mib=-1)
        hw = replace(MAC, memory=27 * 1024 * MIB)
        self.assertGreater(policy(HYBRID, hw).context, 0)
        with self.assertRaises(ValueError):
            policy(HYBRID, hw, hot_mib=1024)

    def test_only_native_dflash_can_use_the_wider_blocks(self):
        df = replace(HYBRID, draft_kind="dflash")
        self.assertEqual(policy(df, MAC).width(512), 5)
        self.assertEqual(policy(df, MAC, block=8).width(512), 8)
        self.assertEqual(policy(df, MAC).width(65536), 3)
        for spec, width in ((df, 2), (HYBRID, 8), (TEXT, 5)):
            with self.assertRaises(ValueError):
                policy(spec, MAC, block=width)
