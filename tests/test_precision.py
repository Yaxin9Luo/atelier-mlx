from unittest import TestCase

from atelier_mlx.context import receipt
from scripts.measure_precision import edits, retention


class PrecisionProbeTests(TestCase):
    def test_visible_decision_survives_excerpt(self):
        tasks = list(edits())
        self.assertEqual(len(tasks), 8)
        self.assertEqual(len({t.source for t in tasks}), 8)
        for q in tasks:
            messages = q.body["messages"]
            log = messages[2]["content"][0]["content"]
            exact = next(line for line in log.splitlines() if "DECISION:" in line)
            self.assertIn(exact, receipt(log, 1))
            self.assertEqual(messages[-1]["content"][0]["content"], q.source)
            correct = dict(type="tool_use", name="edit_file", input=dict(old=q.source, new=q.expected))
            self.assertTrue(q.score([correct])["exact"])
            self.assertFalse(q.score([correct, correct])["exact"])
            self.assertFalse(q.score([dict(correct, input=dict(old=q.source, new=q.source))])["exact"])
            self.assertFalse(q.score([dict(correct, input=dict(old="<", new="<="))])["exact"])
            self.assertFalse(q.score([dict(correct, name="read_file")])["exact"])

    def test_exact_distinct_from_mentions(self):
        probes = list(retention())
        self.assertEqual(len(probes), 8)
        self.assertEqual(len({q.expected for q in probes}), 1)
        for q in probes:
            self.assertEqual(q.score([dict(type="text", text=q.expected)]), dict(exact=True, facts=True))
            self.assertEqual(
                q.score([dict(type="text", text="not " + q.expected)]), dict(exact=False, facts=True)
            )
