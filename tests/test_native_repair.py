"""Repair probes must never import or execute the client's edits."""

import tempfile
import unittest
from pathlib import Path

from scripts.check_native_repair import TASKS, failure_kind


class NativeRepairTests(unittest.TestCase):
    def test_strict_reference_rejects_drift_missing_files_and_invalid_source(self):
        for name, task in TASKS.items():
            with self.subTest(name=name), tempfile.TemporaryDirectory() as root:
                work = Path(root)
                task.stage(work)
                self.assertFalse(task.score(work)["reference"])
                target = work / task.source
                target.write_text(task.original())
                self.assertTrue(task.score(work)["reference"])
                target.write_text(task.original() + "\nraise SystemExit(1)\n")
                self.assertFalse(task.score(work)["reference"])
                target.write_text("def name(")
                self.assertFalse(task.score(work)["parseable"])
                target.write_text(task.original())
                (work / task.tests).write_text("pass\n")
                self.assertFalse(task.score(work)["intact"])

    def test_extra_file_and_replaced_source_are_rejected(self):
        task = TASKS["budget"]
        with tempfile.TemporaryDirectory() as root:
            work = Path(root) / "work"
            task.stage(work)
            target = work / task.source
            target.write_text(task.original())
            unexpected = work / "extra"
            unexpected.write_text("")
            self.assertFalse(task.score(work)["reference"])
            unexpected.unlink()
            elsewhere = Path(root) / "another.py"
            target.rename(elsewhere)
            target.symlink_to(elsewhere)
            self.assertFalse(task.score(work)["intact"])

    def test_receipts_ignore_failed_unrelated_and_incomplete_calls(self):
        task = TASKS["parent"]
        work = Path("/tmp/repair-probe")

        def call(name, path):
            return dict(function=dict(name=name, arguments=dict(file_path=path)))

        messages = [
            dict(
                role="assistant",
                tool_calls=[
                    call("Read", str(work / task.source)),
                    call("Read", task.tests),
                    call("Edit", task.tests),
                    call("Read", "other"),
                ],
            ),
            dict(role="tool", content="example"),
            dict(role="tool", content="[tool_result is_error=true]\nno such file"),
            dict(role="tool", content="edited"),
            dict(role="tool", content="unrelated"),
            dict(role="assistant", tool_calls=[call("Edit", task.source)]),
        ]
        failures = set()
        self.assertEqual(task.observed(work, messages, failures), {"read_source"})
        self.assertEqual(failures, {"read_missing_file"})
        messages[2]["content"] = "fixture"
        messages.append(dict(role="tool", content="edited"))
        self.assertEqual(task.observed(work, messages), {"read_source", "read_test", "edited_source"})

    def test_failure_counters_never_emit_paths_arguments_or_free_text(self):
        self.assertEqual(
            failure_kind("Edit", "String to replace not found: private"), "edit_missing_text"
        )
        self.assertEqual(failure_kind("Edit", "/private/location"), "edit_other")
        self.assertEqual(failure_kind("unexpected name", "anything"), "other")
