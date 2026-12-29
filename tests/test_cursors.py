from __future__ import annotations

import contextlib
import copy
import io
import json
from dataclasses import replace
from unittest.mock import patch

from atelier_mlx import cli, cursors
from atelier_mlx.context import ToolWindows
from atelier_mlx.snapshots import Page, Snapshots

from .support import PLAN, HomeTest
from .test_context import case, tokens


class WindowRestartTests(HomeTest):
    def setUp(self):
        super().setUp()
        self.plan = replace(PLAN, context=32768)
        self.turn = case()
        self.disk = Snapshots("fixture", 1)
        self.warm, _, self.cut = ToolWindows().plan(self.turn, PLAN, tokens)
        assert self.cut and self.warm != tokens(self.turn.messages)
        checkpoint = self.disk.root / f"512-{'a' * 64}-{'b' * 64}.safetensors"
        checkpoint.write_bytes(b"not loaded by this test")
        self.page = Page.read(checkpoint)
        self.disk.written_page = self.page
        self.marker = cursors.path(self.page)

    def remember(self):
        stats = {"disk_base": 0, "disk_rows": 512}
        self.disk.remember_cut(self.turn.scope, self.cut, stats)
        self.assertEqual(stats["disk_cut_saved"], 1)
        self.assertTrue(self.marker.is_file())

    def attempt(self, turn=None, disk=None):
        return ToolWindows().plan(
            turn or self.turn, self.plan, tokens, resume=(disk or self.disk).resume_cut
        )

    def test_cut_is_only_a_boundary_and_recomputed_from_unmodified_source(self):
        self.remember()
        end, rounds, proof = json.loads(self.marker.read_text())
        self.assertEqual((end, rounds), (self.cut.end, 1))
        self.assertEqual(len(proof), 64)
        self.assertNotIn(self.cut.digest.hex(), proof)
        self.assertLessEqual(self.marker.stat().st_size, cursors.MAX_SIZE)
        self.assertEqual(self.marker.stat().st_mode & 0o777, 0o600)
        original = copy.deepcopy(self.turn.messages)
        ids, metrics, cut = self.attempt(disk=Snapshots("fixture", 1))
        self.assertEqual(ids, self.warm)
        self.assertEqual(self.turn.messages, original)
        self.assertEqual(metrics["disk_cut_restored"], 1)
        self.assertNotIn("indexed_excerpts", metrics)
        self.assertEqual(cut, self.cut)
        self.assertIsNone(self.attempt(disk=Snapshots("other", 1))[2])
        self.assertIsNone(self.attempt(replace(self.turn, scope="new"))[2])
        self.assertIsNone(self.attempt(replace(self.turn, mode="on"))[2])
        self.assertIsNone(self.attempt(replace(self.turn, tools=[{"name": "other"}]))[2])
        self.assertIsNone(self.attempt(case(2))[2])
        changed = copy.deepcopy(self.turn)
        changed.messages[2]["content"] += "x"
        self.assertIsNone(self.attempt(changed)[2])
        later = copy.deepcopy(self.turn)
        later.messages[-1]["content"] = "Another question"
        seq, _, next_cut = self.attempt(later)
        self.assertEqual(self.cut, next_cut)
        self.assertIn("Another question", seq)
        self.assertEqual(self.attempt(case(4))[2], self.cut)

    def test_corrupt_or_detached_advice_is_ignored(self):
        self.remember()
        a, b, digest = json.loads(self.marker.read_text())
        for body in (
            b"[",
            b"\x00\xff",
            b"x" * 129,
            b"[]",
            b"{}",
            b"null",
            json.dumps([a, b + 1, digest]).encode(),
            json.dumps([a, b, "f" * 64]).encode(),
            json.dumps([a, True, digest]).encode(),
        ):
            self.marker.write_bytes(body)
            self.assertIsNone(self.attempt()[2])
        self.marker.unlink()
        self.remember()
        self.page.path.unlink()
        self.assertIsNone(self.attempt()[2])
        Snapshots("fixture", 1)
        self.assertFalse(self.marker.exists())

    def test_two_boundaries_round_trip_with_the_same_verified_input(self):
        self.turn = case(8)
        self.plan = replace(PLAN, context=3800, compact_tools=True, trim_excerpts=True)
        ids, stats, self.cut = ToolWindows().plan(self.turn, self.plan, tokens)
        self.assertEqual(stats["trimmed_excerpts"], 5)
        self.remember()
        self.plan = replace(self.plan, context=32768)
        recovered, again, cut = self.attempt(disk=Snapshots("fixture", 1))
        self.assertEqual(ids, recovered)
        self.assertEqual(cut, self.cut)
        self.assertEqual(again["trimmed_excerpts"], 5)
        self.assertEqual(again["disk_cut_restored"], 1)
        self.assertNotIn("trim_saved", again)
        end, rounds, digest, boundary = json.loads(self.marker.read_bytes())
        self.assertEqual(boundary, self.cut.trim_end)
        self.assertLess(self.marker.stat().st_size, cursors.MAX_SIZE)
        # A valid digest for the original pair can't authorize a different
        # group, an arbitrary offset, a downgrade or a boolean boundary.
        for suffix in ([], [0], [True], [boundary - 4], [boundary + 1], [end], [2**30], ["3"]):
            self.marker.write_text(json.dumps([end, rounds, digest, *suffix]))
            self.assertIsNone(self.attempt()[2])

    def test_observes_quota_and_cache_clear(self):
        self.disk.remember_cut(self.turn.scope, self.cut, {})
        self.assertFalse(self.marker.exists())
        self.disk.limit = self.page.path.stat().st_size
        self.disk.remember_cut(self.turn.scope, self.cut, {"disk_rows": 512})
        self.assertFalse(self.marker.exists())
        self.disk.limit += cursors.MAX_SIZE
        self.remember()
        self.disk._trim(cursors.MAX_SIZE)
        self.assertFalse(self.marker.exists())
        self.assertFalse(self.page.path.exists())
        self.page.path.write_bytes(b"again")
        self.remember()
        extra = self.disk.root / "keep.json"
        extra.write_text("keep")
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(cli.main(["cache", "clear", "--yes"]), 0)
        self.assertFalse(self.marker.exists())
        self.assertEqual(extra.read_text(), "keep")

    def test_cannot_follow_link_or_fail_the_answer_when_disk_is_full(self):
        with patch("atelier_mlx.cursors.save", side_effect=OSError):
            stats = {"disk_rows": 512}
            self.disk.remember_cut(self.turn.scope, self.cut, stats)
            self.assertEqual(stats["disk_errors"], 1)
        source = self.folder / "keep"
        source.write_text("other")
        self.marker.symlink_to(source)
        self.assertIsNone(self.attempt()[2])
        self.disk.remember_cut(self.turn.scope, self.cut, {"disk_rows": 512})
        self.disk._trim(self.disk.limit)
        self.assertTrue(self.marker.is_symlink())
        self.assertEqual(source.read_text(), "other")
