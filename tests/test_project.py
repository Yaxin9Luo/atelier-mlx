import io
import json
import os
from contextlib import redirect_stderr, redirect_stdout

from atelier_mlx.cli import main
from atelier_mlx.project import MAX_FILE

from .support import HomeTest


class FileReceipts(HomeTest):
    def setUp(self):
        super().setUp()
        self.root = self.folder / "project"
        (self.root / "src").mkdir(parents=True)
        self.task = self.root / "TASK.md"
        self.task.write_text("Private test description")
        self.code = self.root / "src" / "fee.py"
        self.code.write_text("private implementation")
        (self.root / "tests.py").write_text("test fixture")
        self.inputs = [
            "--edited",
            "src/fee.py",
            "--watch",
            "tests.py",
            "--passed",
            "basic",
            "--failed",
            "lint",
        ]

    def command(self, action, *extra, ok=True, session="work", root=None, task="TASK.md"):
        args = [
            "handoff",
            action,
            "--session",
            session,
            "--root",
            str(root or self.root),
            "--task",
            task,
            *extra,
        ]
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            result = main(args)
        self.assertEqual(result, 0 if ok else 1, err.getvalue())
        for text in (out.getvalue(), err.getvalue()):
            self.assertNotIn("Private test description", text)
            self.assertNotIn("private implementation", text)
        if action == "brief":
            return out.getvalue()
        return json.loads(out.getvalue()) if out.getvalue() else None

    def test_brief_focus_limits_output_without_weakening_revalidation(self):
        self.command("save", *self.inputs)
        (manifest,) = (self.folder / "handoffs").glob("*.json")
        original = manifest.read_bytes()
        focus = ("--inspect", "src/fee.py")
        note = self.command("brief", *focus, *focus)
        self.assertIn("First read TASK.md", note)
        stats = json.loads(note.splitlines()[-1])
        self.assertEqual(stats["read_before_editing"], ["TASK.md", "src/fee.py"])
        self.assertEqual(stats["tests"], {"basic": "pass", "lint": "fail"})
        self.assertEqual(stats["other_files_omitted"], 1)
        self.assertNotIn("tests.py", note)
        self.assertNotIn(str(self.root), note)
        self.assertIn("tests.py", self.command("brief"))
        self.assertEqual(self.command("brief", "--inspect", "unknown.py", ok=False), "")
        self.assertEqual(self.command("brief", "--inspect", "../up", ok=False), "")
        self.assertEqual(self.command("brief", session="other", ok=False), "")
        # Even a file excluded from the displayed set must invalidate the note.
        test = self.root / "tests.py"
        test.write_text("new tests")
        self.assertEqual(self.command("brief", *focus, ok=False), "")
        test.unlink()
        test.symlink_to(self.code)
        self.assertEqual(self.command("brief", *focus, ok=False), "")
        self.assertEqual(manifest.read_bytes(), original)

    def test_hash_and_revalidate_across_multiple_resumes(self):
        saved = self.command("save", *self.inputs)
        self.assertEqual(saved["watched"], 3)
        (manifest,) = (self.folder / "handoffs").glob("*.json")
        snapshot = manifest.read_bytes()
        self.assertNotIn(b"Private test description", snapshot)
        self.assertNotIn(b"private implementation", snapshot)
        self.assertEqual(manifest.stat().st_mode & 0o077, 0)
        for _ in range(3):
            checked = self.command("check")
            self.assertEqual(checked["reported_checks"], {"lint": False, "basic": True})
            self.assertEqual(checked["previously_edited"], ["src/fee.py"])
        self.code.write_text("corrected")
        self.task.write_text("changed task")
        result = self.command("check", ok=False)
        self.assertFalse(result["inputs_match"])
        self.assertEqual(result["reported_checks"], {})
        self.assertEqual(result["changed_since_save"], ["TASK.md", "src/fee.py"])
        self.command("save", *self.inputs, ok=False)
        self.assertEqual(manifest.read_bytes(), snapshot)
        self.command("save", "--watch", "src/fee.py", "--replace")
        self.assertEqual(self.command("check")["reported_checks"], {})

    def test_new_project_cannot_read_or_delete_another_session(self):
        self.command("save", *self.inputs)
        self.command("check", session="elsewhere", ok=False)
        self.command("check", root=self.folder, ok=False)
        self.command("check", task="tests.py", ok=False)
        self.command("forget", ok=False)
        self.command("forget", "--yes", session="elsewhere", ok=False)
        self.assertTrue(self.command("check")["inputs_match"])
        self.assertTrue(self.command("forget", "--yes")["forgotten"])
        self.command("check", ok=False)
        self.assertTrue(self.code.is_file())

    def test_unsafe_inputs_never_preserve_green_checks(self):
        self.command("save", *self.inputs)
        self.code.unlink()
        self.code.symlink_to(self.task)
        checked = self.command("check", ok=False)
        self.assertEqual(checked["reported_checks"], {})
        self.assertEqual(checked["unavailable"], ["src/fee.py"])
        self.code.unlink()
        self.code.parent.rmdir()
        self.code.parent.symlink_to(self.folder)
        self.assertFalse(self.command("check", ok=False)["inputs_match"])
        self.command("save", *self.inputs, "--replace", ok=False)
        self.command("save", "--watch", "../outside", "--replace", ok=False)

    def test_bounds_missing_file_and_conflicting_receipts(self):
        self.command("save", *self.inputs, "--failed", "basic", ok=False)
        self.command("save", ok=False)
        self.command("save", "--watch", "TASK.md", ok=False)
        (self.root / "tests.py").unlink()
        self.command("save", *self.inputs, ok=False)
        with (self.root / "tests.py").open("wb") as f:
            f.truncate(MAX_FILE + 1)
        self.command("save", *self.inputs, ok=False)
        (self.root / "tests.py").unlink()
        os.mkfifo(self.root / "tests.py")
        self.command("save", *self.inputs, ok=False)
