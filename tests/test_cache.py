import io
import sys
from contextlib import redirect_stderr, redirect_stdout
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from atelier_mlx import cli
from atelier_mlx.cache import Checkpoints, common, compatible, signature, state_position
from atelier_mlx.snapshots import Page, Snapshots, ancestry, files, measured, pack, prefix_key, unpack

from .support import HomeTest


class KV:
    def __init__(self):
        self.offset = 0
        self.nbytes = 2


class GDN:
    def __init__(self):
        self.cache = [None, None]
        self.left_padding = self.lengths = None


def blank():
    return [KV(), GDN(), KV()]


def advance(state, n):
    state[0].offset = state[2].offset = n
    state[1].cache = [SimpleNamespace(nbytes=2, position=n), SimpleNamespace(nbytes=1, position=n)]


class BoundaryTests(TestCase):
    def setUp(self):
        self.owner = object()
        self.bank = Checkpoints(self.owner, extra=2, spacing=4)
        self.ids = list(range(14))

    def start(self):
        first = self.bank.begin(self.owner, self.ids, [], blank)
        for n in (4, 8, 13):
            advance(first.cache, n)
            self.bank.progress(n, 14)
        advance(first.cache, 15)
        marks = self.bank.close([50, 51])
        self.assertEqual(marks, [4, 8, 13, 15])
        return first.cache

    def test_rollback_kv_and_recurrence_use_same_boundary(self):
        prev = self.start()
        self.assertEqual(self.bank.usable(self.ids[:11] + [90, 91], []), 8)
        self.assertEqual(self.bank.usable(self.ids, [(6, b"added")]), 4)
        self.assertEqual(self.bank.usable(self.ids[:8], []), 4)
        self.assertEqual(state_position(prev), 15)
        fork = self.bank.begin(self.owner, self.ids[:11] + [90, 91], [], blank)
        self.assertEqual((fork.n, fork.common, fork.reason), (8, 11, "rewind"))
        self.assertIs(prev[0], fork.cache[0])
        self.assertEqual(state_position(fork.cache), 8)
        self.assertEqual(fork.cache[1].cache[0].position, 8)
        self.assertEqual(sorted(self.bank.marks), [4, 8])
        self.assertIsNot(prev[1].cache, fork.cache[1].cache)
        self.assertEqual(self.bank.bytes(), 10)

    def test_interrupt_keeps_only_input_boundaries_and_no_generated_rows(self):
        state = self.start()
        self.assertEqual(self.bank.interrupt(self.ids), 13)
        self.assertEqual(self.bank.ids, self.ids[:13])
        self.assertEqual(self.bank.marks.keys(), {4, 8, 13})
        self.assertEqual(state_position(state), 13)
        self.assertEqual(state[1].cache[0].position, 13)
        self.assertEqual(self.bank.begin(self.owner, self.ids, [], blank).n, 13)

    def test_interrupt_during_prefill_uses_the_last_completed_chunk(self):
        state = self.bank.begin(self.owner, self.ids, [], blank).cache
        advance(state, 6)
        self.assertEqual(self.bank.interrupt(self.ids), 6)
        self.assertEqual(self.bank.ids, self.ids[:6])
        self.assertEqual(self.bank.begin(self.owner, self.ids, [], blank).n, 6)
        self.assertEqual(self.bank.interrupt([0, 9]), 0)
        self.bank.images = [(1, b"image")]
        self.assertEqual(self.bank.interrupt(self.ids), 0)

    def test_tool_mark_pinned_across_retries_and_long_decodes(self):
        state = self.bank.begin(self.owner, self.ids, [], blank).cache
        self.bank.anchor = 2
        self.bank.boundary = 8
        for n in (2, 4, 6, 8, 13, 14, 15, 19, 22):
            advance(state, n)
            self.bank._mark(n)
        self.assertEqual(sorted(self.bank.marks), [2, 8, 13, 22])
        self.bank.close([70] * 8)
        new = self.bank.begin(self.owner, self.ids[:2] + [90], [], blank)
        self.assertEqual(new.n, 2)
        self.assertEqual(new.cache[1].cache[0].position, 2)

    def test_generated_token_not_consumed_by_target_is_not_reused(self):
        self.start()
        fork = self.bank.begin(self.owner, self.ids + [50, 51, 52], [], blank)
        self.assertEqual((fork.n, fork.common, fork.reason), (15, 15, "append"))
        self.assertEqual(fork.cache[1].cache[0].position, 15)

    def test_parking_limit_protects_a_concrete_mark_with_four_slots(self):
        state = self.bank.begin(self.owner, self.ids, [], blank).cache
        self.bank.anchor = 2
        self.bank.boundary = 8
        self.bank.parking = 6
        for n in (2, 4, 6, 8, 13, 14, 15, 19, 22):
            advance(state, n)
            self.bank._mark(n)
        self.assertEqual(sorted(self.bank.marks), [2, 6, 13, 22])
        restored = self.bank.begin(self.owner, self.ids[:7] + [91], [], blank)
        self.assertEqual(restored.n, 6)
        self.assertEqual(restored.cache[1].cache[0].position, 6)
        self.assertIsNone(self.bank.parking)

    def test_identical_input_recomputes_last_position(self):
        self.start()
        same = self.bank.begin(self.owner, self.ids, [], blank)
        self.assertEqual(same.n, len(self.ids) - 1)

    def dual(self):
        state = self.bank.begin(self.owner, self.ids, [], blank).cache
        self.bank.protect(6, 2)
        self.bank.boundary = 8
        for n in (2, 4, 6, 8, 13, 14, 15, 19, 22):
            advance(state, n)
            self.bank._mark(n)
        self.bank.close([90] * 8)
        self.assertEqual(sorted(self.bank.marks), [2, 6, 8, 13, 22])
        self.assertEqual(self.bank.bytes(), 4 + 3 * 5)

    def test_root_and_tool_survive_until_the_client_changes_history(self):
        self.dual()
        for k in (13, 8, 6, 2):
            self.assertEqual(self.bank.usable(self.ids[:k] + [99], []), k)
        ret = self.bank.begin(self.owner, self.ids[:2] + [99], [], blank)
        self.assertEqual(ret.n, 2)
        self.assertEqual(ret.cache[1].cache[0].position, 2)
        self.bank.protect()
        self.assertEqual(list(self.bank.marks), [2])

    def test_transient_pressure_evicts_spares_but_preserves_retry_and_append(self):
        self.dual()
        live = self.bank.state
        self.assertEqual(self.bank.shed_spares(), 9)
        self.assertEqual(self.bank.shed_spares(), 0)
        self.assertEqual(sorted(self.bank.marks), [13, 22])
        self.assertIsNone(self.bank.root)
        self.assertIsNone(self.bank.anchor)
        self.assertIs(self.bank.state, live)
        self.assertEqual(self.bank.usable(self.ids, []), 13)
        self.assertEqual(self.bank.usable(self.ids + [90] * 9, []), 22)
        again = self.bank.begin(self.owner, self.ids, [], blank)
        self.assertFalse(self.bank.lean)
        self.assertEqual(again.cache[1].cache[0].position, 13)
        self.assertEqual(state_position(again.cache), 13)

    def test_pressure_during_prefill_never_saves_a_speculative_suffix(self):
        state = self.bank.begin(self.owner, self.ids, [], blank).cache
        for n in (2, 4, 6):
            advance(state, n)
            self.bank._mark(n)
        self.assertEqual(self.bank.shed_spares(), 6)
        for n in (7, 8, 11, 12, 13):
            advance(state, n)
            self.bank.progress(n, len(self.ids), before_fork=True)
        # The newest complete mark is also the exact-retry mark.
        self.assertEqual(sorted(self.bank.marks), [13])
        advance(state, 17)
        self.bank.close([51], lookahead=2)
        self.assertEqual(state_position(state), 13)
        self.assertEqual(state[1].cache[0].position, 13)

    def test_picture_replaces_secondary_text_pin_and_cut_cannot_leak(self):
        self.dual()
        self.bank.begin(self.owner, self.ids + [90, 90, 99], [(16, b"photo")], blank)
        self.bank.protect(6, 2)
        self.assertIsNone(self.bank.root)
        self.assertIsNotNone(self.bank.pin)
        self.assertLessEqual(len(self.bank.marks), 4)
        self.bank.clear()
        self.assertEqual(self.bank.bytes(), 0)

    def test_leaving_dual_mode_keeps_exact_retry(self):
        self.dual()
        same = self.bank.begin(self.owner, self.ids, [], blank)
        self.bank.protect(2)
        self.assertEqual(same.n, 13)
        self.assertLessEqual(len(self.bank.marks), 4)
        self.assertIsNone(self.bank.root)

    def test_long_decode_and_exact_retries_preserve_suffix_boundary(self):
        owner, bank = self.owner, self.bank
        state = bank.begin(owner, self.ids, [], blank).cache
        bank.boundary = 8
        advance(state, 8)
        bank.progress(8, 14)
        advance(state, 13)
        bank.progress(13, 14)
        for _ in range(3):
            for n in (14, 17, 19, 23, 29):
                advance(state, n)
                bank._mark(n)
                self.assertLessEqual(len(bank.marks), 4)
            bank.close([50] * 15)
            replay = bank.begin(owner, self.ids, [], blank)
            self.assertEqual(replay.n, 13)
            self.assertEqual(replay.cache[1].cache[0].position, 13)
            state = replay.cache
        advance(state, 14)
        bank.close([1])
        changed = bank.begin(owner, self.ids[:-2] + [20, 21], [], blank)
        self.assertEqual((changed.n, changed.cache[1].cache[0].position), (8, 8))

    def test_changed_media_backtracks_before_image(self):
        ids = [8, 9, 99, 99, 10, 99, 3]
        blobs = [dict(data="a"), dict(data="b")]
        pair = signature(ids, blobs, pad=99)
        swap = signature(ids, blobs[::-1], pad=99)
        self.assertEqual(compatible(ids, ids, pair, swap), 2)
        self.assertEqual(compatible(ids, ids, pair, pair), len(ids))
        self.assertEqual(compatible(ids, ids, pair, pair[:1]), 5)
        with self.assertRaises(ValueError):
            signature(ids, blobs[:1], pad=99)
        self.start()
        new = self.bank.begin(self.owner, self.ids + [99, 100], [(14, b"x")], blank)
        self.assertEqual(new.n, 13)
        self.assertEqual(self.bank.pin[0], 13)

    def test_invalid_or_unseen_state_fails_closed(self):
        with self.assertRaises(ValueError):
            self.bank.begin(object(), self.ids, [], blank)
        state = self.bank.begin(self.owner, self.ids, [], blank).cache
        state[0].offset = 1
        with self.assertRaises(ValueError):
            state_position(state)
        advance(state, 80)
        with self.assertRaises(ValueError):
            self.bank.close([1])
        self.assertIsNone(self.bank.state)
        state = self.bank.begin(self.owner, self.ids, [], blank).cache
        advance(state, len(self.ids) + 2)
        self.assertEqual(self.bank.close([1]), [])
        self.assertIsNone(self.bank.state)

    def test_stop_mid_block_releases_unreachable_recurrence_and_rewinds_attention(self):
        state = self.bank.begin(self.owner, self.ids, [], blank).cache
        for n in (4, 8, 13):
            advance(state, n)
            self.bank.progress(n, len(self.ids))
        advance(state, len(self.ids) + 3)
        before = self.bank.bytes()
        self.assertEqual(self.bank.close([99], lookahead=2), [4, 8, 13])
        self.assertEqual(self.bank.bytes(), before - 3)
        self.assertEqual(self.bank.ids, self.ids[:13])
        self.assertEqual(state_position(state), 13)
        self.assertEqual(state[1].cache[0].position, 13)
        self.assertIs(state[1].cache[0], self.bank.marks[13][0][1][0])
        replay = self.bank.begin(self.owner, self.ids, [], blank)
        self.assertEqual(replay.n, 13)
        self.assertEqual(replay.cache[1].cache[1].position, 13)

    def test_chunked_common_boundary(self):
        seq = list(range(9100))
        for cut in (0, 1, 1023, 1024, 1025, 4500, 9099, 9100):
            self.assertEqual(common(seq, seq[:cut] + [-1]), cut)


class ColdTierTests(HomeTest):
    def test_secondary_fork_reserves_a_third_recurrent_state(self):
        disk = Snapshots("case", 1, interval=512)
        state = blank()
        advance(state, 600)
        for kv in (state[0], state[2]):
            kv.keys = SimpleNamespace(shape=(1, 1, 768, 8))
            kv.nbytes = 768 * 8
        state[1].cache[0].nbytes = 300_000
        ids = list(range(1700))
        with (
            patch(
                "atelier_mlx.snapshots.read_vm",
                return_value=SimpleNamespace(pressure=1, reclaimable=4096),
            ),
            patch.object(disk, "write") as write,
        ):
            disk.write_root("a", ids, 600, 1600, state, {}, following=2)
            write.assert_not_called()
            disk.write_root("a", ids, 600, 1600, state, {})
            write.assert_called_once()

    def test_subdivide_only_a_newly_written_trim_segment(self):
        disk = Snapshots("case", 1, interval=512)
        page = Page(disk.root, 1234, "a", "b", 0, "")
        stats = {"disk_trim_saved": 1234}
        self.assertFalse(disk._eligible(page, 1240, stats))
        disk.written_page = page
        self.assertFalse(disk._eligible(page, 1234, stats))
        self.assertFalse(disk._eligible(page, 1240, {}))
        self.assertTrue(disk._eligible(page, 1240, stats))
        self.assertTrue(disk._eligible(page, 1746, {}))
        disk.written_page = None
        self.assertFalse(disk._eligible(page, 1240, stats))

    def test_disk_only_supersedes_a_resident_branch_with_safe_headroom_and_gain(self):
        disk = Snapshots("case", 4)
        ids = list(range(2200))
        tag = prefix_key("case", "a", ids, [], 1500)
        path = disk.root / f"1500-{tag}-{'1' * 64}.safetensors"
        path.write_bytes(b"stub")
        vm = SimpleNamespace(pressure=1, reclaimable=4096)
        with (
            patch("atelier_mlx.snapshots.read_vm", return_value=vm) as mem,
            patch("atelier_mlx.snapshots._restore", return_value="marked") as restore,
        ):
            self.assertIsNone(disk.load("a", ids, [], blank, {}, resident=989))
            self.assertIsNone(disk.load("a", ids, [(3, b"changed")], blank, {}, resident=0))
            self.assertIsNone(disk.load("b", ids, [], blank, {}, resident=0))
            mem.assert_not_called()
            for probe in (
                None,
                SimpleNamespace(pressure=2, reclaimable=4096),
                SimpleNamespace(pressure=1, reclaimable=1536),
            ):
                mem.return_value = probe
                stats = {}
                self.assertIsNone(disk.load("a", ids, [], blank, stats, resident=988))
                self.assertEqual(stats["disk_skips"], 1)
            restore.assert_not_called()
            mem.return_value = vm
            stats = {}
            result = disk.load("a", ids, [], blank, stats, resident=988)
            self.assertEqual(result, (1500, "marked"))
            self.assertEqual(stats["disk_delta"], 512)
            restore.assert_called_once()

    def test_never_slice_a_mixed_stack_to_an_earlier_position(self):
        state = blank()
        advance(state, 33)
        with self.assertRaises(ValueError):
            pack(state, 32)

    def test_file_changed_after_load_keeps_resident_and_does_not_publish_stale_state(self):
        disk = Snapshots("case", 1, interval=512)
        ids = list(range(1700))
        owner = prefix_key(disk.identity, "a", ids, [], 1600)
        path = disk.root / f"1600-{owner}-{'1' * 64}.safetensors"
        path.write_bytes(b"stub")
        source = blank()
        advance(source, 600)
        stats, saved = {}, {}

        def mutate(chain, state, **kw):
            kw["retained"][100] = []
            path.write_bytes(b"changed")
            return state

        with (
            patch(
                "atelier_mlx.snapshots.read_vm",
                return_value=SimpleNamespace(pressure=1, reclaimable=4096),
            ),
            patch("atelier_mlx.snapshots._restore", side_effect=mutate),
        ):
            result = disk.load(
                "a", ids, [], blank, stats, resident=600, source=source, root=100, retained=saved
            )
        self.assertIsNone(result)
        self.assertEqual((state_position(source), saved, stats["disk_errors"]), (600, {}, 1))
        self.assertNotIn("disk_hits", stats)

    def test_incremental_links_are_scoped_and_eviction_is_leaf_first(self):
        disk = Snapshots("case", 1, interval=512)
        with self.assertRaises(ValueError):
            Snapshots("case", 1, interval=17)

        def page(end, digit, base=None):
            suffix = f"-{base.end}-{base.uid}" if base else ""
            f = disk.root / f"{end}-{'0' * 64}-{digit * 64}{suffix}.safetensors"
            f.write_bytes(b"x" * 400000)
            return Page.read(f)

        a = page(700, "a")
        b = page(1800, "b", a)
        c = page(2200, "c", a)
        index = {p.uid: p for p in (a, b, c)}
        self.assertEqual(ancestry(c, index), (a, c))
        self.assertEqual(ancestry(b, index), (a, b))
        with self.assertRaises(ValueError):
            ancestry(b, {})
        layer = KV()
        disk.origins[layer] = (a, c)
        layer.offset = 1800
        self.assertEqual(disk._shared((a, b), 800, [layer], (), None), 0)
        disk.verified[a.uid] = disk._stamp(a)
        self.assertEqual(disk._shared((a, b), 800, [layer], (), None), 1)
        self.assertEqual(disk._shared((a, b), 699, [layer], (), None), 0)
        self.assertEqual(disk._shared((a, b), 800, [layer], (700,), {}), 0)
        self.assertEqual(disk._shared((a, b), 800, [layer], (700,), {700: [1]}), 1)
        self.assertEqual(disk._shared((a, b), 800, [layer], (512, 700), {512: [1]}), 0)
        self.assertEqual(disk._shared((a, b), 800, [layer], (512, 700), {700: [1]}), 1)
        self.assertEqual(disk._shared((a, b), 800, [KV()], (), None), 0)
        layer.offset = 500
        self.assertEqual(disk._shared((a, b), 800, [layer], (), None), 0)
        layer.offset = 1800
        a.path.write_bytes(b"y" * 400001)
        self.assertEqual(disk._shared((a, b), 800, [layer], (), None), 0)
        disk.rewind([layer], 1001)
        self.assertEqual(disk.origins[layer], (a,))
        disk.rewind([layer], 699)
        self.assertEqual(disk.origins[layer], ())
        disk._trim(0, protect=(a, b))
        self.assertEqual(set(files(disk.root)), {a.path, b.path})
        disk._trim(500000)
        self.assertEqual(files(disk.root), [a.path])

    def test_content_key_includes_history_before_cut_and_all_scopes(self):
        ids = [2, 3, 5, 7]

        def k(identity="one", scope="a", tokens=ids, images=(), n=3):
            return prefix_key(identity, scope, tokens, images, n)

        self.assertEqual(k(), k(tokens=[2, 3, 5, 8]))
        self.assertEqual(k(), k(images=[(3, b"y")]))
        self.assertEqual(
            6,
            len(
                {
                    k(),
                    k(identity="two"),
                    k(scope="other"),
                    k(tokens=[2, 3, 9, 7]),
                    k(images=[(2, b"y")]),
                    k(n=4),
                }
            ),
        )

    def test_invalid_tensor_shape_and_extra_layers_are_rejected(self):
        tensor = SimpleNamespace(ndim=4, shape=(1, 8, 2, 16), dtype="bf16")
        tensors = {"0.0": tensor, "0.1": tensor}
        with self.assertRaises(ValueError):
            unpack(tensors, [KV()], 3)
        self.assertEqual(unpack(tensors, [KV()], 2)[0].offset, 2)
        with self.assertRaises(ValueError):
            unpack({**tensors, "1.0": tensor}, [KV()], 2)

    def test_affine_snapshot_rejects_inconsistent_group_shape(self):
        def tensor(dim):
            return SimpleNamespace(ndim=4, shape=(1, 8, 2, dim), dtype="u32" if dim == 16 else "bf16")

        layer = KV()
        layer.group_size, layer.bits = 64, 8
        tensors = {f"0.{i}": tensor(n) for i, n in enumerate([16, 1, 1, 16, 1, 1])}
        self.assertEqual(unpack(tensors, [layer], 2)[0].offset, 2)
        self.assertEqual(len(layer.keys), 3)
        with self.assertRaises(ValueError):
            unpack({**tensors, "0.2": tensor(2)}, [layer], 2)
        with self.assertRaises(ValueError):
            unpack({**tensors, "0.0": tensor(8), "0.3": tensor(8)}, [layer], 2)

    def test_explicit_clear_removes_only_private_snapshot_files(self):
        disk = Snapshots("case", 1)
        name = "1-" + "1" * 64 + "-" + "2" * 64 + ".safetensors"
        one = disk.root / name
        one.write_bytes(b"fixture")
        other = disk.root / "not-a-snapshot"
        other.write_bytes(b"x")
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            self.assertEqual(cli.main(["cache"]), 0)
            self.assertEqual(cli.main(["cache", "clear"]), 1)
            self.assertTrue(one.exists())
            self.assertEqual(cli.main(["cache", "clear", "--yes"]), 0)
        self.assertFalse(one.exists())
        self.assertTrue(other.exists())

    def test_corrupt_snapshot_is_not_loaded_and_non_cache_files_survive_trim(self):
        disk = Snapshots("case", 1)
        name = prefix_key("case", "a", [1, 2], [], 1)
        fail = disk.root / ("1-" + name + "-" + "0" * 64 + ".safetensors")
        fail.write_bytes(b"bad")
        note = disk.root / "note"
        note.write_text("preserve")
        fake = SimpleNamespace(load=lambda *_: self.fail("checksum bypass"))
        stats = {}
        with patch.dict(sys.modules, {"mlx": SimpleNamespace(core=fake), "mlx.core": fake}):
            self.assertIsNone(disk.load("a", [1, 2], [], blank, stats))
        self.assertEqual(stats["disk_errors"], 1)
        self.assertEqual(files(disk.root), [fail])
        disk._trim(disk.limit)
        self.assertFalse(fail.exists())
        self.assertTrue(note.exists())
        with measured(stats):
            raise OSError("simulated write failure")
        self.assertEqual(stats["disk_errors"], 2)
