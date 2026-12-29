"""The benchmark may give a second local client visible checks only."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.check_native_project import TICKET, check, followup, outcomes, prepare


class NativeProjectTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.project, self.headers = prepare(self.root)

    def test_failed_names_come_from_public_tests_not_an_answer_key(self):
        marker = "Never replay this tool output."
        p = self.root / "booking.py"
        p.write_text(p.read_text() + "\n# " + marker)
        s = self.root / "shipping.py"
        s.write_text(s.read_text().replace("> 5000", ">= 5000"))
        self.assertTrue(check(self.project, self.headers)["shipping.py"])
        with patch.object(self.project, "test", wraps=self.project.test) as test:
            for mode in ("retry", "handoff", "examples", "brief", "minimal"):
                msg = followup(self.project, self.headers, mode, "literal control")
                if mode == "retry":
                    self.assertEqual(msg, "literal control")
                    continue
                self.assertNotIn(TICKET, msg)
                self.assertNotIn(marker, msg)
                self.assertNotIn("shipping.py", msg)
                self.assertIn('"shipping":"pass"', msg)
                self.assertIn('"booking":"fail"', msg)
                self.assertIn("booking.py", msg)
                self.assertEqual("assert not conflicts(" in msg, mode == "examples")
                self.assertEqual("old_string" in msg, mode == "minimal")
                self.assertNotIn("for a in range(7)", msg)
            self.assertEqual(test.call_count, 20)
            self.assertTrue(all(c.kwargs["final"] is False for c in test.call_args_list))

    def test_no_extra_client_on_success_or_untrusted_tree(self):
        with patch.object(self.project, "test", return_value="PASS") as test:
            self.assertIsNone(followup(self.project, self.headers, "stop", "original"))
            test.assert_not_called()
            self.assertIsNone(followup(self.project, self.headers, "handoff", "original"))
        path = self.root / "booking.py"
        path.unlink()
        path.symlink_to("quota.py")
        with patch.object(self.project, "test") as test:
            self.assertIsNone(followup(self.project, self.headers, "examples", "original"))
            self.assertFalse(any(check(self.project, self.headers).values()))
            test.assert_not_called()

    def test_classify_only_after_assessment_never_print_code(self):
        bad = self.root / "booking.py"
        bad.write_text(bad.read_text().replace("a <= d", "a < d"))
        wrong = self.root / "renewal.py"
        wrong.write_text(wrong.read_text().replace("today >= end_day", "False"))
        cause = outcomes(self.project, self.headers, check(self.project, self.headers))
        self.assertEqual(cause["booking.py"], "comparison")
        self.assertEqual(cause["renewal.py"], "structure")
        self.assertEqual(cause["quota.py"], "unchanged")
