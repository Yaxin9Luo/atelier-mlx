from dataclasses import replace
from unittest import TestCase

from atelier_mlx.context import receipt
from atelier_mlx.protocol import MESSAGE, extract, parse
from scripts.check_streamed import Trial, candidate, score_free, spans
from scripts.measure_precision import edits, retention

from .support import HYBRID, PLAN


class PrecisionProbeTests(TestCase):
    def test_free_line_response_requires_a_stop_and_reports_no_text(self):
        class Tokenizer:
            eos_token_id = 11

            def decode(self, seq):
                return "".join(map(str, seq))

        target = [7, 1, 4, 11]
        q = Trial("js-line/symbols", [71] * 9, target, 3)
        result = score_free(q, target, Tokenizer())
        self.assertEqual(
            result,
            dict(
                case="js-line", arm="symbols", input=9, output=4, eos=True, token_match=True, exact=True
            ),
        )
        self.assertFalse(score_free(q, target[:-1], Tokenizer())["exact"])
        self.assertFalse(score_free(q, [9, 2, 0, 11], Tokenizer())["exact"])

    def test_second_log_fork_is_a_real_partition(self):
        q = Trial("log", [7] * 3260, [2, 3], 13, shape="tail", forks=(1947, 2303))
        chunks = list(spans(q))
        self.assertIn((1947, 2303), chunks)
        self.assertEqual(chunks[-3:], [(3132, 3259), (3259, 3260), (3260, 3261)])
        self.assertEqual([i for a, b in chunks for i in range(a, b)], list(range(3261)))
        for bad in ((0,), (-1,), (512, 512), (2303, 1947), (1947, 3132), (3300,)):
            with self.assertRaises(ValueError):
                list(spans(replace(q, forks=bad)))

    def test_shape_controls_repartition_only_the_prompt(self):
        baseline = Trial("tiny", [8] * 963, [1, 2, 3], 0)
        for name, shape in (
            ("plain", [512, 450]),
            ("tail", [512, 323, 127]),
            ("small", [256, 256, 256, 67, 127]),
            ("fork", [512, 323, 116, 11]),
        ):
            pairs = list(spans(replace(baseline, shape=name)))
            self.assertEqual([j - i for i, j in pairs], shape + [1, 1, 1])
            self.assertEqual([i for i, j in pairs], [0] + [j for i, j in pairs[:-1]])
            self.assertEqual(pairs[-1][1], 965)
        for change in (dict(shape="other"), dict(prompt=[1] * 74, shape="fork")):
            with self.assertRaises(ValueError):
                list(spans(replace(baseline, **change)))

    def test_conditional_paths_valid_and_end_before_the_last_candidate_token(self):
        for q in (*edits(), *retention()):
            t = parse(MESSAGE, dict(model="spec", **q.body), HYBRID, replace(PLAN, output=512))
            for indent in (True, False):
                self.assertTrue(q.score(extract(candidate(q, indent), t.tools))["exact"])
        for n in (1, 2, 511, 512, 513, 514, 1025, 4096):
            q = Trial("example", [1] * n, [5, 6, 7], 0)
            chunks = list(spans(q))
            self.assertEqual(chunks[-3:], [(n - 1, n), (n, n + 1), (n + 1, n + 2)])
            self.assertEqual([i for a, b in chunks for i in range(a, b)], list(range(n + 2)))
            self.assertTrue(all(0 < b - a <= 512 for a, b in chunks))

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
