"""A partial tool excerpt is still untrusted text. Test boundaries and drift."""

from dataclasses import replace
from unittest import TestCase

from atelier_mlx.context import Excerpt, ToolWindows, observations, preview_budget, receipt
from atelier_mlx.protocol import MESSAGE, parse
from atelier_mlx.symbols import requested_names
from atelier_mlx.telemetry import sanitize
from scripts.symbol_cases import SETTINGS

from .support import PLAN, TEXT


def names(first):
    return requested_names([dict(role="user", content=first)])


def middle(lines, end=""):
    return "H" * 300 + "\n" + lines + "\n" + "T" * 300 + "\n" + end


class SymbolsTests(TestCase):
    def test_requires_an_explicit_window_and_separate_ssd_identity(self):
        compact = replace(PLAN, compact_tools=True)
        self.assertNotIn("keep_symbols", compact.public())
        self.assertTrue(replace(compact, keep_symbols=True).public()["keep_symbols"])
        with self.assertRaises(ValueError):
            replace(PLAN, keep_symbols=True)
        with self.assertRaises(ValueError):
            replace(compact, keep_symbols=1)

    def test_only_opening_user_text_can_pick_bindings(self):
        start = dict(role="user", content="remember replica port")
        tool = dict(role="tool", content="allowHidden")
        system = dict(role="system", content="superAdmin")
        self.assertEqual(
            requested_names([system, start, tool, system, start]),
            {"rememberreplica": 1, "rememberreplicaport": 1, "replicaport": 1},
        )
        self.assertEqual(requested_names([system, tool, start]), {})
        self.assertEqual(requested_names([system, dict(role="user", content=[]), start]), {})
        self.assertNotIn("tracecount", names("trace, count"))
        self.assertNotIn("tracecount", names("trace 123 count"))
        self.assertNotIn("longquery", names("x" * 5000 + " longQuery " + "x" * 5000))
        self.assertEqual(names("z" * 99000), {})
        self.assertNotIn("tiny", names("tiny"))

    def test_prioritize_quoted_names_and_protect_original_order(self):
        ref = names("read `ttl`, replica port, retry delay")
        text = middle(
            "ttl=43\nreplicaPort = 77\nretry_delay=1\nretry_delay=2\nsuite passed.\nDECISION: keep."
        )
        summary = receipt(text, 5, names=ref)
        self.assertNotIn("replicaPort", summary)
        self.assertNotIn("retry_delay=1", summary)
        self.assertLess(summary.index("ttl=43"), summary.index("retry_delay=2"))
        self.assertLess(summary.index("suite passed"), summary.index("DECISION"))
        self.assertNotIn("ttl=43", receipt(text, 5))
        self.assertEqual(Excerpt.locate(text, observations, ref).symbol_lines, 2)

    def test_no_obsolete_value_when_last_one_is_already_visible(self):
        ref = names("retryDelay")
        for text in (
            middle("retry_delay=9\nDECISION: retry_delay=3"),
            middle("retry_delay=9", end="retry_delay=3"),
        ):
            self.assertNotIn("retry_delay=9", receipt(text, 3, names=ref))
            self.assertEqual(receipt(text, 3, names=ref), receipt(text, 3))
        for s in ("retry_delay == 1", "retry_delay::x", "retry_delay_ms=999", "prev.retry_delay=3"):
            self.assertEqual(receipt(middle(s), 3, names=ref), receipt(middle(s), 3))

    def test_controls_edits_and_cursor_reuse(self):
        plan = replace(PLAN, compact_tools=True, keep_symbols=True)
        for case in SETTINGS:
            with self.subTest(case=case.name):
                t = parse(MESSAGE, dict(messages=case.messages(3), max_tokens=64), TEXT, plan)
                windows = ToolWindows()
                viewed = []

                def encode(msgs, observed=viewed):
                    text = "\n".join(m["content"] for m in msgs)
                    observed.append(msgs.copy())
                    return text

                ids, stats, cut = windows.plan(t, plan, encode)
                self.assertTrue(cut)
                self.assertFalse(windows.cuts)
                self.assertEqual(case.binding in ids, case.name != "prose")
                self.assertNotIn(case.stale, ids)
                self.assertIn(t.messages[-2]["content"], ids)
                self.assertEqual(
                    [m for m in viewed[-1] if m["role"] != "tool"],
                    [m for m in t.messages if m["role"] != "tool"],
                )
                n = int(case.name not in ("prose", "marked"))
                self.assertEqual(stats.get("symbol_lines", 0), n)
                self.assertEqual(
                    preview_budget(t, len(ids), plan, TEXT, stats=stats)["tool_window"]["symbol_lines"],
                    n,
                )
                self.assertEqual(sanitize(dict(symbol_lines=n, names=case.field)), {"symbol_lines": n})
                self.assertNotIn(case.field, repr(cut))
                self.assertNotIn(case.binding, repr(cut.ranges))
                windows.commit(t.scope, cut)
                again, repeated, _ = windows.plan(t, plan, encode)
                self.assertEqual(ids, again)
                self.assertEqual(repeated["indexed_excerpts"], stats["excerpts"])
                edited = replace(t, messages=[dict(t.messages[0], content="New task."), *t.messages[1:]])
                _, stats, _ = windows.plan(edited, plan, encode)
                self.assertFalse(stats.get("indexed_excerpts"))
                self.assertFalse(stats.get("symbol_lines"))
