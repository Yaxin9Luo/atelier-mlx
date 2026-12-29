import json
from pathlib import Path

from atelier_mlx.handoff import MAX_FILES, Handoff, ReadReceipts, WindowBudget
from scripts.check_coding import TASKS, Project, check
from scripts.check_long_agent import Release

from .support import HomeTest


class ContinuityTests(HomeTest):
    def test_progress_check_uses_only_current_public_checks(self):
        project = Release(self.folder)
        path = "shipping.py"
        project.start(path)
        self.assertIsNone(project.outstanding())
        for item in ("release.txt", path):
            project.perform("read_file", dict(path=item))
        self.assertNotEqual(project.perform("run_tests", {}), "PASS")
        self.assertIn("failed", project.outstanding())
        project.perform("edit_file", dict(path=path, old="> 5000", new="> 5000"))
        self.assertEqual(project.events[-1], "invalid")
        project.perform("edit_file", dict(path=path, old="> 5000", new=">= 5000"))
        self.assertIn("No test pass", project.outstanding())
        self.assertFalse(project.passed())
        self.assertEqual(project.perform("run_tests", {}), "PASS")
        self.assertIsNone(project.outstanding())
        self.assertTrue(project.passed())
        project.perform("edit_file", dict(path=path, old=">= 5000", new="> 5000"))
        self.assertFalse(project.passed())
        self.assertIn("No test pass", project.outstanding())

    def test_edits_require_current_bytes_and_a_previous_tool_turn(self):
        project = Release(self.folder)
        path = "shipping.py"
        project.start(path, verify_reads=True)
        edit = dict(path=path, old="> 5000", new=">= 5000")
        original = (self.folder / path).read_bytes()
        project.perform("read_file", dict(path="release.txt"))
        project.perform("read_file", dict(path=path))
        self.assertIn("No change", project.perform("edit_file", edit))
        self.assertEqual((self.folder / path).read_bytes(), original)
        project.delivered()
        (self.folder / path).write_bytes(original + b"# changed\n")
        self.assertIn(path, project.perform("edit_file", edit))
        project.perform("read_file", dict(path=path))
        project.delivered()
        self.assertEqual(project.perform("edit_file", edit), "File updated.")
        self.assertEqual(project.perform("run_tests", {}), "PASS")
        self.assertTrue(project.passed())
        project.start(path, verify_reads=True)
        self.assertIn("No change", project.perform("edit_file", edit))

    def test_missing_or_changed_file_invalidates_receipt_until_read_again(self):
        proof = ReadReceipts(("a.py", "b.py"))
        original = {"a.py": b"one", "b.py": b"two"}
        self.assertEqual(proof.missing(original), ("a.py", "b.py"))
        for path, data in original.items():
            proof.delivered(path, data)
        self.assertFalse(proof.missing(original))
        self.assertEqual(proof.missing({"b.py": b"two"}), ("a.py",))
        self.assertEqual(proof.missing(original), ("a.py",))
        self.assertNotIn(b"two", proof.seen.values())
        with self.assertRaises(ValueError):
            proof.delivered("other.py", b"other")
        for paths in ([], ["../p"], "a.py"):
            with self.assertRaises(ValueError):
                ReadReceipts(paths)

    def test_mid_phase_cannot_orphan_a_parallel_result(self):
        messages = [
            dict(
                role="assistant",
                content=[dict(type="tool_use", id=k, name="read", input={}) for k in ("a", "b")],
            ),
            dict(
                role="user",
                content=[dict(type="tool_result", tool_use_id=k, content="data") for k in ("b", "a")],
            ),
        ]
        fresh = self.work.begin("Do the next edit", last_exchange=messages)
        self.assertEqual(fresh[-2:], messages)
        messages[1]["content"].pop()
        self.assertEqual(len(fresh[-1]["content"]), 2)
        for broken in (messages, messages[:1], fresh[:2]):
            with self.assertRaises(ValueError):
                self.work.begin("Do the next edit", last_exchange=broken)
        self.assertEqual(self.work.cuts, 1)

    def test_reserve_matches_phase_history_and_forgets_old_peaks(self):
        b = WindowBudget(2304, 384)
        self.assertFalse(b.rotate(1536))
        self.assertTrue(b.rotate(1537))
        b.observe(500, 1300)
        self.assertEqual(b.reserve, 1000)
        self.assertTrue(b.rotate(921))
        for _ in range(8):
            b.observe(720, 740)
        self.assertEqual(b.reserve, 384)
        for pair in ((0, 100), (190, 115), (1200, 1921)):
            with self.assertRaises(ValueError):
                b.observe(*pair)

    def test_single_request_separates_facts_from_real_tool_output(self):
        w = self.work
        w.observe("main.py", b"private bytes", edited=True)
        w.tested("unit", False)
        pre = w.summary(inspect=("main.py",))
        pair = [
            dict(role="assistant", content=[dict(type="tool_use", id="x", name="read_file", input={})]),
            dict(role="user", content=[dict(type="tool_result", tool_use_id="x", content="raw log")]),
        ]
        seen = []

        def count(messages):
            seen.append(messages)
            return 42

        msgs = w.begin(
            "Next action",
            single_request=True,
            inspect=("main.py",),
            last_exchange=pair,
            count=count,
            budget=42,
        )
        self.assertIs(seen[0], msgs)
        self.assertEqual(
            msgs[0], dict(role="user", content=self.goal + "\n\n" + pre + "\n\nNext action")
        )
        self.assertIn('"unit":"fail"', msgs[0]["content"])
        self.assertNotIn("private bytes", msgs[0]["content"])
        self.assertNotIn("raw log", msgs[0]["content"])
        self.assertEqual(msgs[1:], pair)
        with self.assertRaises(ValueError):
            w.begin("Next action", single_request=True, count=count, budget=41)
        with self.assertRaises(ValueError):
            w.begin("Next action", single_request="no")
        self.assertEqual(w.cuts, 1)

    def setUp(self):
        super().setUp()
        self.goal = "Preserve the input contract; no publishing."
        self.work = Handoff("fixture", self.goal)

    def test_reconcile_after_restart_and_edit_invalidates_checks(self):
        work = self.work
        data = b"secret project data"
        work.observe("src/fee.py", data, edited=True)
        work.observe("tests/fee.py", b"second input")
        work.tested("fee", True)
        self.assertTrue(work.verified("fee"))
        state = json.loads(work.summary().splitlines()[-1])
        self.assertEqual(state["files"], {"src/fee.py": "previously_edited", "tests/fee.py": "tracked"})
        path = work.write(self.folder)
        self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        for text in (data.decode(), self.goal):
            self.assertNotIn(text, path.read_text())
            self.assertNotIn(text, work.summary())
        fresh = Handoff.restore(self.folder, "fixture", self.goal)
        self.assertFalse(fresh.verified("fee"))
        missing = json.loads(fresh.summary().splitlines()[-1])
        self.assertEqual(set(missing["files"].values()), {"recheck"})
        self.assertEqual(missing["tests"], {})
        fresh.observe("src/fee.py", data)
        self.assertFalse(fresh.verified("fee"))
        fresh.observe("tests/fee.py", b"second input")
        self.assertTrue(fresh.verified("fee"))
        fresh.observe("src/fee.py", b"a different tree")
        self.assertFalse(fresh.verified("fee"))
        fresh.tested("fee", True)
        fresh.invalidate("tests/fee.py")
        self.assertFalse(fresh.verified("fee"))
        with self.assertRaises(ValueError):
            fresh.tested("fee", True)

    def test_bounded_contract_and_read_only_budget_failure(self):
        work = self.work
        for _ in range(50):
            prompt = work.begin("Continue", count=lambda _: 70, budget=70)
            self.assertEqual([m["role"] for m in prompt], ["user", "assistant", "user"])
            self.assertEqual(prompt[0]["content"], self.goal)
            self.assertEqual(prompt[-1]["content"], "Continue")
        with self.assertRaises(ValueError):
            work.begin("Continue", count=lambda _: 71, budget=70)
        self.assertEqual(work.cuts, 50)

    def test_focused_handoff_keeps_required_reads_and_unresolved_paths(self):
        work = self.work
        for p in ("policy.md", "current.py", "prior.py", "issue.md"):
            work.observe(p, b"private")
        work.tested("regression", False)
        focus = ["policy.md", "current.py", "policy.md"]
        prompt = work.begin("Next task", inspect=focus)
        data = json.loads(prompt[1]["content"].splitlines()[-1])
        self.assertEqual(data["read_before_editing"], focus[:2])
        self.assertEqual(data["other_files_omitted"], 2)
        self.assertEqual(data["tests"], {"regression": "fail"})
        self.assertNotIn("prior.py", prompt[1]["content"])
        self.assertEqual(prompt[0]["content"], self.goal)
        work.invalidate("issue.md")
        data = json.loads(work.summary(inspect=focus).splitlines()[-1])
        self.assertEqual(data["files"]["issue.md"], "recheck")
        self.assertEqual(data["tests"], {})
        for invalid in (["missing.py"], "../bad", [".."], [42]):
            with self.assertRaises(ValueError):
                work.begin("Next task", inspect=invalid)
        self.assertEqual(work.cuts, 1)

    def test_bounded_manifest_and_relative_names(self):
        work = self.work
        for n in range(MAX_FILES):
            work.observe(f"src/p{n}.py", b"ok")
        with self.assertRaises(ValueError):
            work.observe("file", b"overflow")
        for name in ("../tmp", "/tmp", "path/file\n", "x/../y", "x//y", "a:/b", "x/."):
            with self.assertRaises(ValueError):
                work.observe(name, b"untrusted")

    def test_different_contract_and_corrupt_metadata_never_restore(self):
        work = self.work
        path = work.write(self.folder)
        with self.assertRaises(FileNotFoundError):
            Handoff.restore(self.folder, "fixture", "Other task")
        with self.assertRaises(FileNotFoundError):
            Handoff.restore(self.folder, "other", self.goal)
        before = json.loads(path.read_text())
        for diff in (
            dict(files={"../bad": "0" * 64}),
            dict(cuts=-1),
            dict(owner=""),
            dict(checks={"suite": True}),
        ):
            path.write_text(json.dumps({**before, **diff}))
            with self.assertRaises(ValueError):
                Handoff.restore(self.folder, "fixture", self.goal)
        path.chmod(0o644)
        with self.assertRaises(ValueError):
            Handoff.restore(self.folder, "fixture", self.goal)
        path.unlink()
        path.symlink_to(Path(__file__))
        with self.assertRaises(OSError):
            Handoff.restore(self.folder, "fixture", self.goal)
        with self.assertRaises(ValueError):
            work.write(self.folder)

    def test_read_only_project_and_held_out_cases(self):
        job = Project(self.folder, TASKS["booking"])
        job.perform("read_file", {"path": "rules.py"})
        job.perform("edit_file", {"old": "a <= d and c <= b", "new": "a < d and c < b"})
        self.assertFalse(job.passed())
        self.assertEqual(job.perform("run_tests", {}), "PASS")
        self.assertTrue(job.passed())
        (self.folder / "rules.py").write_text("raise AssertionError('unexpected')\n")
        self.assertIn("comparison", check(self.folder, job.task))

    def test_long_fixture_against_the_oracle(self):
        job = Release(self.folder)
        for path, old, new in (
            ("shipping.py", "> 5000", ">= 5000"),
            ("booking.py", "a <= d and c <= b", "a < d and c < b"),
            ("quota.py", "size < free", "size <= free"),
            ("renewal.py", "today >= end_day", "today > end_day"),
        ):
            job.start(path)
            job.perform("read_file", dict(path="release.txt"))
            job.perform("read_file", dict(path=path))
            self.assertNotEqual(job.perform("run_tests", {}), "PASS")
            job.perform("edit_file", dict(path=path, old=old, new=new))
            self.assertEqual("PASS", job.perform("run_tests", {}))
            job.restart()
            self.assertTrue(job.passed())
        self.assertEqual(job.memory.changed, set(job.targets))
