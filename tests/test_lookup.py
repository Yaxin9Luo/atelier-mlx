from array import array
from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

from atelier_mlx.backends.lookup import Lookup, enabled, escaped_sources
from atelier_mlx.telemetry import sanitize

from .support import PLAN


class LookupTests(TestCase):
    def test_conditions_and_cache_namespace(self):
        default = PLAN.public()
        self.assertNotIn("lookup", default)
        for bad in (True, 1, 4, 7, 12, 200):
            with self.assertRaises(ValueError):
                replace(PLAN, lookup=bad)
        self.assertEqual(replace(PLAN, lookup=5).public()["lookup"], 5)
        with self.assertRaises(ValueError):
            replace(PLAN, lookup=8, kv_bits=8)
        p = replace(PLAN, lookup=16)
        self.assertEqual(p.public()["lookup"], 16)
        for temp, images, cap, wanted in (
            (0, [], 200, True),
            (0.25, [], 50, True),
            (0, [1], 80, False),
            (0, [], 10, False),
        ):
            turn = SimpleNamespace(temp=temp, images=images, cap=cap)
            self.assertEqual(enabled(turn, p), wanted)
            self.assertFalse(enabled(turn, PLAN))

    def test_prefix_alignment_budget_and_rejection(self):
        x = Lookup(list(range(80)), SimpleNamespace(tools=[]), None, 16, {})
        x.output.extend(range(12))
        self.assertEqual(x.propose(4), [])
        self.assertEqual(x.propose(9), list(range(12, 20)))
        self.assertEqual(x.propose(100), list(range(12, 27)))
        x.record(15, 1)
        self.assertEqual(x.propose(100), [])
        x.output.extend(range(12, 24))
        self.assertEqual(x.propose(100), list(range(24, 39)))
        x.record(15, 13)
        self.assertEqual(
            sanitize(x.stats), dict(lookup_accepted=14, lookup_proposed=30, lookup_rounds=2)
        )
        with self.assertRaises(ValueError):
            x.record(0, 1)

    def test_no_unaligned_or_cross_source_match(self):
        bad = array("I", range(33)).tobytes()
        shifted = array("I", b"\0" + bad[:-1])
        one = Lookup(shifted, SimpleNamespace(tools=[]), None, 8, {})
        one.output.extend(range(15))
        self.assertFalse(one.propose(32))
        one.sources = [bad[:28], bad[28:]]
        self.assertFalse(one.propose(32))

    def test_short_tool_argument_stays_on_the_usual_decoder(self):
        turn = SimpleNamespace(tools=[1], messages=[])
        lookup = Lookup(list(range(40)), turn, None, 8, {})
        lookup.output.extend(range(12))
        self.assertEqual(lookup.propose(100), [])
        self.assertIsNone(lookup.sources)
        lookup.output.extend(range(12, 16))
        self.assertEqual(lookup.propose(100), list(range(16, 23)))

    def test_never_draft_from_elided_tool_contents(self):
        source = 'name "quoted"\n' * 80
        turn = SimpleNamespace(tools=[1], messages=[{"role": "tool", "content": source}])
        tok = Mock()
        tok.encode.return_value = list(range(30))
        self.assertEqual(list(escaped_sources(turn, tok, {"excerpts": 1})), [])
        tok.encode.assert_not_called()
        self.assertEqual(list(escaped_sources(turn, tok, {})), [list(range(30))])
        self.assertIn(r"\n", tok.encode.call_args.args[0])
        self.assertFalse(tok.encode.call_args.kwargs["add_special_tokens"])
        x = Lookup([], turn, tok, 8, {"excerpts": 1})
        x.output.extend(range(15))
        self.assertEqual(x.propose(200), [])
