"""A partial tool excerpt is still untrusted text. Test boundaries and drift."""

from dataclasses import replace
from unittest import TestCase

from atelier_mlx.context import Excerpt, ToolWindows, observations, preview_budget, receipt
from atelier_mlx.protocol import MESSAGE, parse
from atelier_mlx.symbols import requested_lines, requested_names, source_lines
from atelier_mlx.telemetry import sanitize
from scripts.symbol_cases import SETTINGS

from .support import PLAN, TEXT


def names(first):
    return requested_names([dict(role="user", content=first)])


def middle(lines, end=""):
    return "H" * 300 + "\n" + lines + "\n" + "T" * 300 + "\n" + end


class SymbolsTests(TestCase):
    def test_location_scope_forms_and_bounds(self):
        self.assertEqual(
            requested_lines([dict(role="user", content='File "pkg/main.py", line 43, in handler')]),
            [("pkg/main.py", 43)],
        )
        items = [
            dict(role="system", content="test.py:10"),
            dict(role="user", content="检查 ./src/main.py:52:9, tests/t.py:38 /a/t.py:6 src/main.py:52"),
            dict(role="tool", content="other.py:88"),
            dict(role="user", content="new.py:10"),
        ]
        self.assertEqual(
            requested_lines(items), [("src/main.py", 52), ("tests/t.py", 38), ("/a/t.py", 6)]
        )
        self.assertFalse(requested_lines(items[2:]))
        self.assertFalse(
            requested_lines(
                [
                    dict(
                        role="user",
                        content="../secret.py:99 /a/../b.py:3 https://user.net:443 x.py:-1 t.py:0",
                    )
                ]
            )
        )
        many = " ".join("src/t.py:" + str(i) for i in range(1, 200))
        self.assertEqual(len(requested_lines([dict(role="user", content=many)])), 8)

    def test_numbered_read_requires_matching_path_and_offset(self):
        items = [("src/a.py", i) for i in (43, 45, 47)]

        def call(name="Read", path="/repo/src/a.py", offset=41):
            return dict(function=dict(name=name, arguments=dict(file_path=path, offset=offset)))

        for delimiter in ("\t", "→"):
            lines = "\n".join(f"  {n}{delimiter}Code line {n}" for n in range(41, 60))
            spans = source_lines(lines, call(), items)
            self.assertEqual(
                [lines[a:b] for a, b in spans],
                [f"  43{delimiter}Code line 43", f"  45{delimiter}Code line 45"],
            )
            for bad in (
                call("Write"),
                call("Bash"),
                call(offset=42),
                call(offset=True),
                call(path="/tmp/not-src/a.py"),
                call(path="/repo/../src/a.py"),
            ):
                self.assertFalse(source_lines(lines, bad, items))
            self.assertFalse(source_lines(lines, call(), [("/src/a.py", 43)]))
            self.assertFalse(source_lines(lines, call(), [("a.py", 43)]))
            self.assertFalse(source_lines("unmarked\n" + lines, call(), items))
            self.assertFalse(source_lines(lines.replace("42", "77"), call(), items))
            self.assertFalse(source_lines("[tool_result is_error=true]\n" + lines, call(), items))

    def test_parallel_locations_are_matched_before_trim_and_invalidated_on_edit(self):
        def exchange(ids):
            assistant = dict(
                role="assistant",
                content=[
                    dict(type="tool_use", name="Read", id=k, input={"file_path": f"/repo/{k}/same.py"})
                    for k in ids
                ],
            )
            results = dict(
                role="user",
                content=[
                    dict(
                        type="tool_result",
                        tool_use_id=k,
                        content="\n".join(f"{i:6}\tproject {k} record {i:03}" for i in range(1, 49)),
                    )
                    for k in reversed(ids)
                ],
            )
            return [assistant, results]

        plan = replace(PLAN, compact_tools=True, keep_symbols=True, trim_excerpts=True)
        t = parse(
            MESSAGE,
            dict(
                messages=[
                    dict(role="user", content="Inspect src/same.py:23"),
                    *exchange(["src", "test"]),
                    *exchange(["recent"]),
                ],
                max_tokens=64,
            ),
            TEXT,
            plan,
        )
        windows = ToolWindows()

        def encode(msgs):
            return "\n".join(m["content"] for m in msgs)

        tokens, stats, cut = windows.plan(t, plan, encode, anchor=True)
        self.assertEqual(stats["source_lines"], 1)
        self.assertIn("project src record 023", tokens)
        self.assertNotIn("project test record 023", tokens)
        self.assertIn("project recent record 023", tokens)
        self.assertTrue(cut)
        self.assertNotIn("same.py", repr(cut))
        windows.commit(t.scope, cut)
        second, warm, _ = windows.plan(t, plan, encode)
        self.assertEqual(tokens, second)
        self.assertEqual(warm["indexed_excerpts"], 2)
        self.assertEqual(warm["source_lines"], 1)
        changed = list(t.messages)
        changed[2] = dict(
            changed[2], content=changed[2]["content"].replace("src record 023", "new content")
        )
        again, after, _ = windows.plan(replace(t, messages=changed), plan, encode)
        self.assertNotIn("project src record 023", again)
        self.assertIn("project new content", again)
        self.assertFalse(after.get("indexed_excerpts"))
        plain, no_hint, _ = ToolWindows().plan(t, replace(plan, keep_symbols=False), encode)
        self.assertFalse(no_hint.get("source_lines"))
        self.assertNotIn("project src record 023", plain)

    def test_location_near_edge_survives_second_cut_without_duplicate_lines(self):
        text = "\n".join(f"{i}\tLine {i:03} plus other content" for i in range(1, 55))
        call = dict(function=dict(name="Read", arguments=dict(file_path="src/x.py")))
        for pos in (3, 5, 22, 50, 52):
            loc = source_lines(text, call, [("src/x.py", pos)])
            index = Excerpt.locate(text, observations, cited=loc)
            for short in (False, True):
                out = index.render(text, 2, trim=short)
                self.assertEqual(out.count(f"Line {pos:03} plus other content"), 1)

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
