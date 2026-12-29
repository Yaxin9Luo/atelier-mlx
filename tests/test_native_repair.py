"""Repair probes must never import or execute the client's edits."""

import tempfile
import unittest
from pathlib import Path

from scripts.check_native_repair import TASKS, failure_kind, failure_report


class NativeRepairTests(unittest.TestCase):
    def test_failure_report_retains_only_the_observed_test_line_and_difference(self):
        task = TASKS["parent"]
        diagnostic = f"/private/local/site\n    {task.assertion}\nAssertionError: 1536 != 1024\n"
        report = failure_report(task, diagnostic.encode())
        self.assertEqual(len(report.splitlines()), 3)
        self.assertIn(task.tests + ":", report)
        self.assertIn(task.assertion, report)
        self.assertIn("1536 != 1024", report)
        self.assertNotIn("private", report)
        request = task.prompt(Path("/tmp/example"), report=report)
        self.assertIn(report, request)
        self.assertNotIn(task.expected, request)
        self.assertNotIn(task.bad, request)
        with self.assertRaises(ValueError):
            task.prompt(Path("/tmp/example"), full_read=True, report=report)
        for missing in ("", diagnostic + diagnostic, diagnostic.replace("1536", "other")):
            with self.assertRaises(ValueError):
                failure_report(task, missing.encode())

    def test_package_fixture_preserves_defect_and_checks_helpers(self):
        task = TASKS["budget"]
        with tempfile.TemporaryDirectory() as root:
            work = Path(root) / "work"
            extras = task.stage(work, dependencies=True)
            target, helper = work / task.source, work / "atelier_mlx/config.py"
            self.assertNotIn(target, extras)
            self.assertIn(helper, extras)
            self.assertEqual(target.read_text(), task.broken())
            self.assertFalse(task.score(work, extras)["reference"])
            target.write_text(task.original())
            self.assertTrue(task.score(work, extras)["reference"])
            helper.write_text("# altered")
            self.assertFalse(task.score(work, extras)["intact"])
            helper.unlink()
            self.assertFalse(task.score(work, extras)["intact"])
            helper.symlink_to(work / task.tests)
            self.assertFalse(task.score(work, extras)["intact"])

    def test_path_tags_do_not_emit_arguments_or_traverse(self):
        work = Path("/tmp/probe")
        task = TASKS["budget"]
        for value, category in [
            (task.source, "source"),
            (str(work / task.tests), "test"),
            ("atelier_mlx/config.py", "dependency"),
            ("private", "other"),
            ("/etc/example", "outside"),
            ("../example", "unclassified"),
            (42, "unclassified"),
        ]:
            self.assertEqual(task.target_class(work, dict(input=dict(file_path=value))), category)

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

    def test_evidence_requires_returned_lines_in_the_right_file(self):
        task = TASKS["budget"]
        work = Path("/tmp/by-path")
        messages = [
            dict(
                role="assistant",
                tool_calls=[
                    dict(function=dict(name="Read", arguments=dict(file_path=path)))
                    for path in (task.tests, task.source)
                ],
            ),
            dict(role="tool", content=task.bad),
            dict(role="tool", content=task.assertion),
        ]
        evidence = set()
        flags = task.observed(work, messages, evidence=evidence)
        self.assertEqual(flags, {"read_test", "read_source"})
        self.assertFalse(evidence)
        messages[1]["content"] = "91 -> " + task.assertion
        messages[2]["content"] = "[tool_result is_error=true]\n" + task.bad
        task.observed(work, messages, evidence=evidence)
        self.assertEqual(evidence, {"assertion"})
        messages[2]["content"] = "21 -> " + task.bad
        task.observed(work, messages, evidence=evidence)
        self.assertEqual(evidence, {"fault", "assertion"})

    def test_user_ticket_controls_do_not_include_a_patch_or_test_output(self):
        for task in TASKS.values():
            request = task.prompt(Path("/tmp/example"), test_line=True, full_read=True)
            self.assertIn("failing assertion on line ", request)
            self.assertIn("without offset or limit", request)
            for code in (task.assertion, task.bad, task.expected):
                self.assertNotIn(code, request)
