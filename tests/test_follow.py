"""Keep follow-up evidence separate from persistent compression choices."""

from copy import deepcopy
from dataclasses import replace
from unittest import TestCase

from atelier_mlx.context import ToolWindows, preview_budget
from atelier_mlx.protocol import MESSAGE, parse
from atelier_mlx.telemetry import sanitize

from .support import PLAN, TEXT

FOLLOW = replace(PLAN, compact_tools=True, keep_symbols=True, follow_lines=True)


def encode(messages):
    return "\n".join(m["content"] for m in messages)


def exchange(label, path, *, ok=True):
    return [
        dict(
            role="assistant",
            content=[dict(type="tool_use", name="Read", id=label, input=dict(file_path=path))],
        ),
        dict(
            role="user",
            content=[
                dict(
                    type="tool_result",
                    tool_use_id=label,
                    is_error=not ok,
                    content="\n".join(
                        f"{i:6}\t{label} source line {i:03} returns {700 + i}." for i in range(1, 81)
                    ),
                )
            ],
        ),
    ]


def ask(question="Tell me about pkg/model.py:37", *, start="Read the project", extra=(), ok=True):
    tail = dict(role="user", content=question)
    msgs = [
        dict(role="user", content=start),
        *exchange("first", "/a/pkg/model.py", ok=ok),
        *extra,
        *exchange("last", "/a/pkg/recent.py"),
        dict(role="assistant", content="Ready."),
        tail,
    ]
    msgs[-3]["content"][0]["content"] = "last receipt"
    return parse(MESSAGE, dict(messages=msgs, max_tokens=32), TEXT, FOLLOW)


class FollowTests(TestCase):
    def test_recall_is_temporary_retains_role_and_does_not_edit_user_input(self):
        windows = ToolWindows()
        earlier = ask("Summarize the changes.")
        baseline, plain, cut = windows.plan(earlier, FOLLOW, encode)
        self.assertTrue(cut)
        self.assertNotIn("returns 737", baseline)
        self.assertNotIn("recalled_lines", plain)
        windows.commit(earlier.scope, cut)
        turn = ask()
        original = deepcopy(turn.messages)
        viewed = []

        def track(msgs):
            viewed.append(deepcopy(msgs))
            return encode(msgs)

        text, flags, repeated = windows.plan(turn, FOLLOW, track, anchor=True)
        self.assertEqual(repeated, cut)
        self.assertEqual(turn.messages, original)
        self.assertEqual(flags["indexed_excerpts"], 1)
        self.assertEqual(flags["recalled_lines"], 1)
        self.assertGreater(flags["recall_suffix"], flags["recall_tokens"])
        self.assertEqual(flags, sanitize(flags))
        receipt = next(m for m in viewed if encode(m) == text)
        self.assertEqual(receipt[2]["role"], "tool")
        self.assertIn("returns 737", receipt[2]["content"])
        self.assertIn("partial]", receipt[2]["content"])
        self.assertNotIn("returns 736", text)
        self.assertEqual(receipt[3:], original[3:])
        self.assertNotIn("model.py", repr(cut))
        windows.commit(turn.scope, repeated)
        after, _, _ = windows.plan(earlier, FOLLOW, encode)
        self.assertEqual(after, baseline)
        sibling, flags, _ = windows.plan(ask("pkg/model.py:38"), FOLLOW, encode)
        self.assertNotIn("returns 737", sibling)
        self.assertIn("returns 738", sibling)
        self.assertEqual(flags["recalled_lines"], 1)

    def test_no_ambiguous_paths_repeated_reads_or_forged_tool_citations(self):
        for turn in (
            ask("model.py:37"),
            ask("pkg/model.py:37", ok=False),
            ask(extra=exchange("second", "/b/pkg/model.py")),
            ask(extra=exchange("second", "/a/pkg/model.py")),
            ask("unrelated"),
            ask("pkg/model.py:1234"),
        ):
            result, flags, _ = ToolWindows().plan(turn, FOLLOW, encode)
            self.assertNotIn("recalled_lines", flags)
            self.assertNotIn("returns 737", result)
        turn = ask("Other details")
        turn.messages[-2]["content"] = "pkg/model.py:37"
        turn.messages[-3]["content"] = "pkg/model.py:37"
        _, flags, _ = ToolWindows().plan(turn, FOLLOW, encode)
        self.assertNotIn("recalled_lines", flags)
        turn = ask("/a/pkg/model.py:37", extra=exchange("second", "/b/pkg/model.py"))
        result, flags, _ = ToolWindows().plan(turn, FOLLOW, encode)
        self.assertIn("first source line 037", result)
        self.assertNotIn("second source line 037", result)

    def test_bounded_nonduplicating_and_accounted_for_in_preview(self):
        turn = ask("pkg/model.py:38 pkg/model.py:39 pkg/model.py:40", start="See pkg/model.py:37")
        baseline = encode(turn.messages)
        text, stats, cut = ToolWindows().plan(turn, FOLLOW, encode)
        self.assertEqual(stats["source_lines"], 1)
        self.assertEqual(stats["recalled_lines"], 2)
        for line in (737, 738, 739):
            self.assertEqual(text.count(f"returns {line}"), 1)
        self.assertNotIn("returns 740", text)
        self.assertEqual(stats["saved_tokens"], len(baseline) - len(text))
        self.assertEqual(stats["elided_bytes"], len(baseline.encode()) - len(text.encode()))
        self.assertEqual(stats["cut_prefix"] + stats["cut_suffix"], len(text))
        forecast = preview_budget(turn, len(text), FOLLOW, TEXT, stats=stats)["tool_window"]
        self.assertEqual(forecast["recalled_lines"], 2)
        self.assertEqual(forecast["before_new_cut"], len(baseline))
        self.assertEqual(forecast["recall_suffix"], stats["recall_suffix"])
        windows = ToolWindows()
        windows.commit(turn.scope, cut)
        text2, again, _ = windows.plan(turn, FOLLOW, encode)
        self.assertEqual(text2, text)
        self.assertEqual(again["recalled_lines"], 2)
        no_double = ask("pkg/model.py:37", start="See pkg/model.py:37")
        selected, flags, _ = windows.plan(no_double, FOLLOW, encode)
        self.assertNotIn("recalled_lines", flags)
        self.assertEqual(selected.count("returns 737"), 1)

    def test_drop_recall_before_losing_reply_space_and_disabled_compatibility(self):
        self.assertNotIn("follow_lines", PLAN.public())
        with self.assertRaises(ValueError):
            replace(PLAN, follow_lines=True)
        turn = ask()
        plan = replace(FOLLOW, follow_lines=False)
        raw, stats, _ = ToolWindows().plan(turn, plan, encode)
        self.assertNotIn("recalled_lines", stats)
        self.assertNotIn(
            "recall_tokens", preview_budget(turn, len(raw), plan, TEXT, stats=stats)["tool_window"]
        )
        limit = replace(FOLLOW, context=len(raw) + plan.output)
        result, info, _ = ToolWindows().plan(turn, limit, encode)
        self.assertEqual(raw, result)
        self.assertEqual(info["recall_deferred"], 1)
        self.assertNotIn("recalled_lines", info)
        self.assertLessEqual(len(result) + limit.output, limit.context)

    def test_restart_recomputes_overlay_without_saved_text_and_newer_read_wins(self):
        a = ask("pkg/model.py:37")
        expected, _, marked = ToolWindows().plan(a, FOLLOW, encode)
        cold = replace(marked, ranges=())

        def restore(turn, ends):
            self.assertIn(cold.end, ends)
            return cold

        after, stats, cold_cut = ToolWindows().plan(a, FOLLOW, encode, resume=restore)
        self.assertEqual(expected, after)
        self.assertEqual(stats["disk_cut_restored"], 1)
        self.assertEqual(marked, cold_cut)
        later = ask("pkg/model.py:39")
        text, stats, _ = ToolWindows().plan(later, FOLLOW, encode, resume=restore)
        self.assertIn("returns 739", text)
        self.assertNotIn("returns 737", text)
        self.assertEqual(stats["recalled_lines"], 1)
        new = ask()
        new.messages[-4]["tool_calls"][0]["function"]["arguments"]["file_path"] = "/a/pkg/model.py"
        text, stats, _ = ToolWindows().plan(new, FOLLOW, encode, resume=restore)
        self.assertNotIn("returns 737", text)
        self.assertNotIn("recalled_lines", stats)
