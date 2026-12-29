"""Bounded speculative lines may warm a prefix, but an explicit ask always wins."""

from copy import deepcopy
from dataclasses import replace
from unittest import TestCase

from atelier_mlx.context import ToolWindows, exchanges, preview_budget
from atelier_mlx.symbols import early_lines, first_read
from atelier_mlx.telemetry import sanitize

from .support import PLAN, TEXT
from .test_follow import FOLLOW, ask, encode, exchange

WARM = replace(FOLLOW, warm_lines=True)


def session(question="Ready?", bindings=(37,), **kwargs):
    t = ask(question, **kwargs)
    lines = t.messages[2]["content"].splitlines()
    if lines[0].startswith("[tool_result"):
        return t
    for i in bindings:
        lines[i - 1] = f"{i:6}\tvalue_{i} = {700 + i}"
    t.messages[2]["content"] = "\n".join(lines)
    return t


class WarmTests(TestCase):
    def test_warm_then_cite_does_not_rewrite_the_receipt_or_cursor(self):
        t = session()
        original = deepcopy(t.messages)
        baseline, plain, cut = ToolWindows().plan(t, FOLLOW, encode)
        w = ToolWindows()
        text, stats, saved = w.plan(t, WARM, encode, anchor=True)
        self.assertEqual(original, t.messages)
        self.assertNotIn("value_37", baseline)
        self.assertNotIn("warmed_lines", plain)
        self.assertIn("value_37 = 737", text)
        self.assertEqual(stats["warmed_lines"], 1)
        self.assertEqual(stats["warm_tokens"], len(text) - len(baseline))
        self.assertEqual(stats["saved_tokens"], len(encode(original)) - len(text))
        self.assertEqual(stats["cut_prefix"] + stats["cut_suffix"], len(text))
        self.assertEqual(stats["elided_bytes"], len(encode(original).encode()) - len(text.encode()))
        self.assertNotIn("recalled_lines", stats)
        self.assertEqual(sanitize(stats), stats)
        forecast = preview_budget(t, len(text), WARM, TEXT, stats=stats)["tool_window"]
        self.assertEqual(forecast["warmed_lines"], 1)
        self.assertEqual(forecast["before_new_cut"], len(encode(original)))
        self.assertEqual(saved, cut)
        w.commit(t.scope, saved)
        for n in (37, 38, 999):
            question = f"pkg/model.py:{n}"
            follow = session(question)
            answer, info, after = w.plan(follow, WARM, encode)
            reference, _, _ = w.plan(follow, FOLLOW, encode)
            self.assertEqual(answer, reference)
            self.assertEqual(after, cut)
            self.assertNotIn("warmed_lines", info)
            if n == 37:
                self.assertEqual(text.removesuffix("Ready?"), answer.removesuffix(question))
                self.assertEqual(info["recalled_lines"], 1)
            else:
                self.assertNotIn("value_37 =", answer)
        self.assertEqual(w.plan(t, WARM, encode)[0], text)

    def test_warm_is_bounded_and_declines_ambiguous_or_incomplete_reads(self):
        t = session(bindings=(36, 37), extra=exchange("second", "/a/pkg/lib.py"))
        groups = exchanges(t.messages)
        self.assertEqual(first_read(t.messages, groups), 2)
        self.assertEqual(len(early_lines(t.messages, groups, groups[0].stop)[2]), 2)
        self.assertEqual(early_lines(t.messages, groups, groups[0].start), {})
        for kind in ("offset", "text", "bytes", "error", "other", "traversal", "small", "parallel"):
            turn = deepcopy(t)
            gs = groups
            call = turn.messages[1]["tool_calls"][0]["function"]
            if kind == "offset":
                call["arguments"]["offset"] = 4
            elif kind == "text":
                turn.messages[2]["content"] = "arbitrary data" * 200
            elif kind == "bytes":
                turn.messages[2]["content"] = "1\tHi" + "汉" * 3000
            elif kind == "error":
                turn = session(ok=False, extra=exchange("second", "/a/pkg/lib.py"))
            elif kind == "other":
                call["name"] = "Bash"
            elif kind == "traversal":
                call["arguments"]["file_path"] = "../unsafe"
            elif kind == "parallel":
                gs = [range(2, 4), *groups[1:]]
            else:
                turn.messages[2]["content"] = "1\tHi"
            self.assertEqual(first_read(turn.messages, gs), 4, kind)
            self.assertEqual(early_lines(turn.messages, gs, gs[-1].stop), {})
        for case in (session(bindings=()), session(bindings=(34, 35, 36)), session(bindings=(79,))):
            self.assertNotIn("warmed_lines", ToolWindows().plan(case, WARM, encode)[1])
        for before, after in (("    39\t", "   100\t"), ("= 736", "= " + "x" * 145)):
            broken = deepcopy(t)
            broken.messages[2]["content"] = t.messages[2]["content"].replace(before, after)
            self.assertEqual(early_lines(broken.messages, groups, groups[0].stop), {})
        for path in ("/a/pkg/model.py", "/b/pkg/model.py"):
            stale = session("pkg/model.py:37", extra=exchange("new", path))
            text, stats, _ = ToolWindows().plan(stale, WARM, encode)
            self.assertNotIn("value_37", text)
            self.assertNotIn("warmed_lines", stats)
            self.assertNotIn("recalled_lines", stats)
        for path in ("/a/pkg/model.py", "pkg/model.py", "./model.py"):
            turn = session(extra=exchange("second", path))
            self.assertNotIn("warmed_lines", ToolWindows().plan(turn, WARM, encode)[1])

    def test_wrong_prediction_and_different_file_use_the_regular_later_view(self):
        # Append the question after an assistant answer. Retain the real
        # history, including the earlier one or two predictions.
        for bindings in ((37,), (35, 37), (), (35, 36, 37)):
            t = session(bindings=bindings, extra=exchange("another", "/a/pkg/next.py"))
            w = ToolWindows()
            _, flags, cut = w.plan(t, WARM, encode)
            self.assertEqual(flags.get("warmed_lines", 0), len(bindings) if len(bindings) <= 2 else 0)
            w.commit(t.scope, cut)
            for p, n in (("model", 37), ("model", 42), ("model", 79), ("next", 63)):
                later = deepcopy(t)
                later.messages.extend(
                    [dict(role="assistant", content="OK"), dict(role="user", content=f"pkg/{p}.py:{n}")]
                )
                with self.subTest(bindings=bindings, path=p, n=n):
                    held = w.plan(later, WARM, encode)
                    if n == 79 and len(bindings) == 1:
                        self.assertIn("source line 079", held[0])
                        self.assertIn("value_37 = 737", held[0])
                        self.assertEqual(held[1]["warmed_lines"], 1)
                        self.assertNotIn("recalled_lines", held[1])
                        self.assertEqual(held[2], cut)
                        continue
                    self.assertEqual(held, w.plan(later, FOLLOW, encode))
                    self.assertNotIn("warmed_lines", held[1])
                    self.assertEqual(held[2], cut)

    def test_head_or_tail_already_visible_preserves_one_binding_under_the_same_budget(self):
        first = session()
        w = ToolWindows()
        prefix, _, cut = w.plan(first, WARM, encode)
        w.commit(first.scope, cut)
        for n in (2, 79):
            later = deepcopy(first)
            later.messages.extend(
                [dict(role="assistant", content="OK"), dict(role="user", content=f"pkg/model.py:{n}")]
            )
            ids, stats, saved = w.plan(later, WARM, encode)
            self.assertTrue(ids.startswith(prefix))
            self.assertIn(f"source line {n:03}", ids)
            self.assertEqual(stats["warmed_lines"], 1)
            self.assertEqual(cut, saved)
            replay = ToolWindows().plan(later, WARM, encode, resume=lambda *_: replace(cut, ranges=()))
            self.assertEqual(replay[0], ids)
            plain = w.plan(later, FOLLOW, encode)[0]
            tight = replace(WARM, context=len(plain) + WARM.output)
            bounded, info, _ = w.plan(later, tight, encode)
            self.assertEqual(bounded, plain)
            self.assertEqual(info["warm_deferred"], 1)
            later.messages[-1]["content"] += " and missing/file.py:37"
            self.assertEqual(w.plan(later, WARM, encode), w.plan(later, FOLLOW, encode))

    def test_no_reserved_space_lost_or_new_state_on_disk(self):
        self.assertNotIn("warm_lines", PLAN.public())
        with self.assertRaises(ValueError):
            replace(PLAN, warm_lines=True)
        with self.assertRaises(ValueError):
            replace(FOLLOW, warm_lines=1)
        t = session()
        normal, _, cut = ToolWindows().plan(t, FOLLOW, encode)
        limit = replace(WARM, context=len(normal) + WARM.output)
        limited, flags, _ = ToolWindows().plan(t, limit, encode)
        self.assertEqual(limited, normal)
        self.assertEqual(flags["warm_deferred"], 1)
        self.assertNotIn("warm_tokens", flags)
        self.assertTrue(
            preview_budget(t, len(limited), limit, TEXT, stats=flags)["tool_window"]["warm_deferred"]
        )
        ids, _, live = ToolWindows().plan(t, WARM, encode)
        cold, stats, restored = ToolWindows().plan(
            t, WARM, encode, resume=lambda *_: replace(cut, ranges=())
        )
        self.assertEqual((ids, live), (cold, restored))
        self.assertEqual(stats["disk_cut_restored"], 1)
        self.assertNotIn("value", repr(restored))
