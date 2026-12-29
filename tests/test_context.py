import copy
from dataclasses import replace
from unittest.mock import Mock

from atelier_mlx.context import ToolWindows, exchanges, observations, preview_budget, receipt
from atelier_mlx.engine import Engine
from atelier_mlx.protocol import COUNT, MESSAGE, ContextFull, Invalid, parse
from atelier_mlx.telemetry import sanitize
from scripts.check_context import trace

from .support import HYBRID, PLAN, TEXT, HomeTest


def case(n=3):
    return parse(MESSAGE, dict(messages=trace(n, 25), max_tokens=64), TEXT, PLAN)


def tokens(messages):
    return "\n".join(m["content"] for m in messages)


class MemoryTests(HomeTest):
    def test_secondary_fork_tracks_the_first_new_trim_without_changing_model_input(self):
        from atelier_mlx.cache import common

        p = replace(PLAN, compact_tools=True, trim_excerpts=True, context=3800)
        w = ToolWindows()
        first = case(8)
        ids, stats, cut = w.plan(first, p, tokens, anchor=True)
        plain, bare, same = w.plan(first, p, tokens)
        self.assertEqual((plain, same), (ids, cut))
        self.assertNotIn("trim_anchor", bare)
        self.assertEqual(sanitize(stats), stats)
        self.assertLess(stats["trim_anchor"], stats["tool_anchor"])
        w.commit(first.scope, cut)
        added, a, c = w.plan(case(9), p, tokens, anchor=True)
        self.assertEqual(common(ids, added), stats["tool_anchor"])
        self.assertEqual(a["trim_anchor"], stats["trim_anchor"])
        w.commit(first.scope, c)
        changed, b, _ = w.plan(case(10), p, tokens, anchor=True)
        self.assertEqual(common(added, changed), stats["trim_anchor"])
        self.assertGreater(b["trim_anchor"], stats["trim_anchor"])

    def test_second_stage_respects_the_reply_budget_and_never_touches_recent_groups(self):
        with self.assertRaisesRegex(ValueError, "compact-tools"):
            replace(PLAN, trim_excerpts=True)
        self.assertNotIn("trim_excerpts", PLAN.public())
        p = replace(PLAN, compact_tools=True, trim_excerpts=True, context=3800)
        turn = case(8)
        before = copy.deepcopy(turn)
        ordinary, _, _ = ToolWindows().plan(turn, replace(p, trim_excerpts=False), tokens)
        self.assertGreater(len(ordinary), p.context - p.output)
        w = ToolWindows()
        ids, stats, cut = w.plan(turn, p, tokens)
        self.assertLessEqual(len(ids), p.context - p.output)
        self.assertEqual(len(ordinary) - len(ids), stats["trim_saved"])
        self.assertEqual(stats["trimmed_excerpts"], 5)
        self.assertEqual(sanitize(stats), stats)
        self.assertEqual(cut.trim_end, exchanges(turn.messages)[-4].stop)
        self.assertIn("DECISION: selected target = COBALT.", ids)
        self.assertIn(turn.messages[-2]["content"], ids)
        self.assertEqual(turn, before)
        self.assertFalse(w.cuts, "Plans are advisory until the request is admitted")
        tool = preview_budget(turn, len(ids), p, TEXT, stats=stats)["tool_window"]
        self.assertEqual(tool["trim_saved"], stats["trim_saved"])
        self.assertEqual(tool["trimmed_excerpts"], 5)
        # Ordinary excerpts fit exactly. No earlier rewrite is justified.
        room = replace(p, context=len(ordinary) + p.output)
        result, _, initial = w.plan(turn, room, tokens)
        self.assertEqual(result, ordinary)
        self.assertEqual(initial.trim_end, 0)
        w.commit(turn.scope, initial)
        # An appended question can exhaust the budget without a new tool.
        after = copy.deepcopy(turn)
        after.messages[-1]["content"] += "x"
        result, extra, second = w.plan(after, room, tokens)
        self.assertEqual(result, ids + "x")
        self.assertEqual(extra["trim_saved"], stats["trim_saved"])
        self.assertEqual(second.end, initial.end)
        w.commit(turn.scope, second)
        repeated, again, _ = w.plan(after, room, tokens)
        self.assertEqual(repeated, result)
        self.assertEqual(again["compacted"], 0)
        self.assertNotIn("trim_saved", again)
        self.assertEqual(again["trimmed_excerpts"], 5)
        self.assertEqual(repeated.count("[Atelier tool excerpt"), 7)

    def test_second_stage_keeps_errors_edge_evidence_and_middle_bindings(self):
        turn = case(8)
        turn.messages[0]["content"] += " Check `cachePort`."
        first, second, third, fourth, fifth, *_ = exchanges(turn.messages)
        turn.messages[first.start]["content"] = "[tool_result is_error=true]\n" + "a" * 800
        turn.messages[second.start]["content"] = "b" * 760 + "\nTests passed: 72\n" + "b" * 62
        turn.messages[third.start]["content"] = "c" * 67 + "\ncachePort = 998\n" + "c" * 800
        turn.messages[fourth.start]["content"] = "d" * 380 + "\ncachePort = 123\n" + "d" * 400
        turn.messages[fifth.start]["content"] = "e" * 77 + "\n决策：保留接口\n" + "e" * 747
        p = replace(PLAN, compact_tools=True, keep_symbols=True, trim_excerpts=True)
        ids, stats, _ = ToolWindows().plan(turn, p, tokens)
        for group in (first, second, third, fifth):
            pos = group.start
            self.assertIn(receipt(turn.messages[pos]["content"], pos), ids)
        self.assertEqual(stats["trimmed_excerpts"], 1)
        self.assertIn("cachePort = 123", ids)

    def test_excerpt_keeps_latest_decision_and_outcome_under_distractors(self):
        from scripts.measure_receipts import CASES, original

        for case in CASES:
            with self.subTest(name=case.name):
                log = case.messages(1)[2]["content"][0]["content"]
                a, b = receipt(log, 1, select=original), receipt(log, 1)
                self.assertNotIn(case.result, a)
                self.assertIn(case.decision, b)
                self.assertIn(case.result, b)
                self.assertLess(b.index(case.decision), b.index(case.result))
                self.assertNotIn(case.stale, b)
                self.assertLess(len(b.encode()), len(log.encode()))

    def test_receipts_are_bounded_keep_order_and_ignore_speculative_results(self):
        log = (
            "[tool_result is_error=true]\n"
            + "a" * 311
            + "\n"
            + ("error: E123\n" * 3000)
            + "passed: later suite\n"
            + "d" * 80
            + " Decision: ready\n"
            + "WARNING: earlier material is deprecated.\n"
            + "z" * 500
        )
        reduced = receipt(log, 3)
        self.assertIn("is_error=true", reduced)
        self.assertNotIn("E123", reduced)
        self.assertLess(reduced.index("passed:"), reduced.index("Decision:"))
        self.assertLess(len(reduced), 600)
        self.assertEqual(receipt(log, 3), reduced)

    def test_budget_counts_only_attention_and_distinguishes_growth_from_overflow(self):
        body = dict(messages=trace(1), max_tokens=64, atelier_preflight=True, atelier_next_tokens=100)
        turn = parse(COUNT, body, HYBRID, PLAN)
        for bits, group, kib in ((16, 64, 64), (8, 64, 34), (4, 64, 18), (8, 32, 36), (4, 32, 20)):
            policy = replace(PLAN, kv_bits=bits, kv_group=group)
            for n, ok, action in (
                (1884, True, "continue"),
                (1885, True, "rotate_at_boundary"),
                (1984, True, "rotate_at_boundary"),
                (1985, False, "lower_cap_or_shorten_input"),
                (2048, False, "shorten_input"),
                (50000, False, "shorten_input"),
            ):
                b = preview_budget(turn, n, policy, HYBRID)
                self.assertEqual((b["action"], b["fits"]), (action, ok))
                self.assertEqual(b["headroom"], 1984 - n)
                self.assertEqual(b["max_output_now"], max(0, min(128, 2048 - n)))
                self.assertEqual(b["input_attention_bytes"], n * kib * 1024)

    def test_preflight_estimates_are_opt_in_and_cannot_raise_output_limit(self):
        body = dict(messages=trace(1), max_tokens=300, atelier_preflight=True)
        turn = parse(COUNT, body, TEXT, PLAN)
        result = preview_budget(turn, 10, PLAN, TEXT)
        self.assertFalse(result["fits"])
        self.assertEqual(result["max_output_now"], 128)
        for growth in (-1, 1.5, "8", True, 2**31):
            with self.assertRaises(Invalid):
                parse(COUNT, dict(body, atelier_next_tokens=growth), TEXT, PLAN)
        body.pop("atelier_preflight")
        with self.assertRaises(Invalid):
            parse(MESSAGE, body, TEXT, PLAN)
        for route in (MESSAGE, COUNT):
            with self.assertRaises(Invalid):
                parse(route, dict(body, max_tokens=32, atelier_next_tokens=0), TEXT, PLAN)

    def test_anchor_precedes_first_future_change_and_moves_on_cut(self):
        from atelier_mlx.cache import common

        w = ToolWindows()
        first = case(1)
        ids, stats, cut = w.plan(first, PLAN, tokens, anchor=True)
        self.assertIsNone(cut)
        self.assertEqual(ids, tokens(first.messages))
        after, later, cut = w.plan(case(3), PLAN, tokens, anchor=True)
        self.assertEqual(common(ids, after), stats["tool_anchor"])
        self.assertGreater(later["tool_anchor"], stats["tool_anchor"])
        self.assertIsNotNone(cut)
        self.assertEqual(sanitize(later), later)
        self.assertNotIn("tool_anchor", w.plan(first, PLAN, tokens)[1])

    def test_preserves_roles_and_does_not_mutate_the_request(self):
        w = ToolWindows()
        turn = case()
        original = copy.deepcopy(turn.messages)
        outputs = []

        def encode(messages):
            outputs.append(copy.deepcopy(messages))
            return tokens(messages)

        ids, stats, cut = w.plan(turn, PLAN, encode)
        self.assertEqual(turn.messages, original)
        self.assertEqual(len(outputs), 2)
        self.assertEqual(stats["excerpts"], 2)
        self.assertEqual(stats["compact_round"], 1)
        self.assertIn("COBALT", ids)
        self.assertEqual(len(w.cuts), 0)
        groups = exchanges(original)
        changed = {i for i, (a, b) in enumerate(zip(outputs[0], outputs[-1], strict=True)) if a != b}
        self.assertEqual(changed, {groups[0].start, groups[1].start})
        for i in changed:
            self.assertEqual(outputs[-1][i]["role"], "tool")
            self.assertIn("partial", outputs[-1][i]["content"])
        self.assertNotIn("COBALT", str(cut))
        self.assertEqual(stats["saved_tokens"], len(tokens(original)) - len(ids))
        self.assertEqual(sanitize(stats), stats)

    def test_stable_cut_invalidation_and_bounded_metadata(self):
        turn = case()
        w = ToolWindows()
        ids, _, cut = w.plan(turn, PLAN, tokens)
        w.commit("local", cut)
        big = replace(PLAN, context=64000)
        self.assertEqual(w.plan(turn, big, tokens)[0], ids)
        self.assertEqual(w.plan(turn, big, tokens)[1]["compacted"], 0)
        other = replace(turn, scope="other-project")
        self.assertEqual(w.plan(other, big, tokens)[0], tokens(turn.messages))
        for variant in (
            replace(turn, mode="low"),
            replace(turn, tools=[{}]),
            replace(turn, images=[{}]),
        ):
            self.assertIsNone(w.plan(variant, big, tokens)[2])
        turn.messages[0]["content"] = "Changed contract"
        self.assertIsNone(w.plan(turn, big, tokens)[2])
        for i in range(35):
            w.commit(str(i), cut)
        self.assertEqual(len(w.cuts), 32)
        self.assertNotIn("local", {key[0] for key in w.cuts})

    def test_warm_receipts_reuse_offsets_only_on_an_identical_history(self):
        pick = Mock(wraps=observations)
        windows = ToolWindows(select=pick)
        t = case()
        first, stats, old = windows.plan(t, PLAN, tokens)
        self.assertTrue(old)
        self.assertEqual(len(old.ranges), 2)
        self.assertNotIn("COBALT", str(old.ranges))
        self.assertEqual(pick.call_count, 2)
        windows.commit(t.scope, old)
        same, again, repeated = windows.plan(t, PLAN, tokens)
        self.assertEqual((same, repeated, pick.call_count), (first, old, 2))
        self.assertEqual(again["elided_bytes"], stats["elided_bytes"])
        self.assertEqual(sanitize(again)["indexed_excerpts"], 2)
        log = t.messages[exchanges(t.messages)[0].start]
        log["content"] = log["content"].replace("COBALT", "SAFFRON")
        changed, _, new = windows.plan(t, PLAN, tokens)
        self.assertNotEqual(old.digest, new.digest)
        self.assertIn("SAFFRON", changed)
        self.assertNotIn("COBALT", changed)
        self.assertEqual(pick.call_count, 4)
        self.assertEqual(list(windows.cuts.values()), [old])

    def test_range_budget_cannot_change_old_receipts(self):
        windows = ToolWindows()
        t = case(260)
        initial, _, cut = windows.plan(t, PLAN, tokens)
        self.assertEqual(len(cut.ranges), 256)
        windows.commit(t.scope, cut)
        self.assertEqual(windows.plan(t, PLAN, tokens)[0], initial)

    def test_parallel_histories_keep_independent_cuts_on_one_session(self):
        w = ToolWindows()
        originals = []
        for i in range(12):
            t = case()
            log = t.messages[exchanges(t.messages)[0].start]
            log["content"] = log["content"].replace("COBALT", f"BUILD{i:02d}")
            ids, _, cut = w.plan(t, PLAN, tokens)
            w.commit(t.scope, cut)
            originals.append((t, ids, cut))
        self.assertEqual(len(w.cuts), 9)
        ample = replace(PLAN, context=64000)
        # A short exchange containing no tool results cannot erase the
        # rendering for another branch under the same client namespace.
        w.commit(originals[-1][0].scope, None)
        for index, (t, expected, cut) in enumerate(originals):
            ids, _, current = w.plan(t, ample, tokens)
            if index < 3:
                self.assertIsNone(current)
                self.assertEqual(ids, tokens(t.messages))
            else:
                self.assertIs(current, cut)
                self.assertEqual(ids, expected)
                self.assertIn(f"BUILD{index:02d}", ids)
        self.assertIsNone(w.plan(replace(t, scope="other"), ample, tokens)[2])

    def test_longest_cut_wins_even_after_switching_back_to_a_shorter_history(self):
        w = ToolWindows()
        short, long = case(3), case(5)
        early, _, a = w.plan(short, PLAN, tokens)
        w.commit(short.scope, a)
        late, _, b = w.plan(long, PLAN, tokens)
        self.assertGreater(b.end, a.end)
        w.commit(long.scope, b)
        ample = replace(PLAN, context=64000)
        ids, _, again = w.plan(short, ample, tokens)
        self.assertEqual(ids, early)
        w.commit(short.scope, again)
        self.assertEqual(w.plan(long, ample, tokens)[0], late)

    def test_parallel_and_incomplete_groups(self):
        one = dict(role="assistant", content="", tool_calls=[{}, {}])
        result = dict(role="tool", content="R" * 900)
        self.assertFalse(exchanges([one, result]))
        self.assertFalse(exchanges([one, result, result, result]))
        turns = [one, result, result, one, result, result]
        self.assertEqual(exchanges(turns), [range(1, 3), range(4, 6)])
        last = []

        def encode(msgs):
            last[:] = msgs
            return tokens(msgs)

        w = ToolWindows()
        w.plan(replace(case(), messages=turns), PLAN, encode)
        self.assertEqual(last[3:], turns[3:])
        self.assertEqual(last[0], turns[0])
        self.assertNotEqual(last[1], result)
        self.assertNotEqual(last[2], result)

    def test_small_and_unhelpful_excerpts_leave_original(self):
        self.assertEqual(receipt("short", 0), "short")
        w = ToolWindows()
        ids, stats, cut = w.plan(case(), PLAN, lambda msgs: [1] * 2000)
        self.assertEqual(len(ids), 2000)
        self.assertEqual(stats["excerpts"], 0)
        self.assertIsNone(cut)

    def test_defer_an_expensive_rewrite_only_while_the_raw_input_fits(self):
        turn = case()
        ceiling = PLAN.context - PLAN.output
        for prefix, saved in ((80, 700), (1200, 100)):

            def render(messages, *, root=prefix, gain=saved, size=ceiling):
                if messages == turn.messages:
                    return [1] * size
                return [1] * root + [2] * (size - root - gain)

            windows = ToolWindows()
            ids, stats, cut = windows.plan(turn, PLAN, render)
            self.assertIsNone(cut)
            self.assertEqual(len(ids), ceiling)
            self.assertEqual(stats["cut_deferred"], 1)
            self.assertEqual(stats["excerpts"], 0)
            self.assertEqual(stats["elided_bytes"], 0)
            self.assertTrue(
                preview_budget(turn, len(ids), replace(PLAN, compact_tools=True), TEXT, stats=stats)[
                    "tool_window"
                ]["deferred"]
            )
            force = replace(PLAN, context=PLAN.context - 1)
            shrunk, active, cut = windows.plan(turn, force, render)
            self.assertIsNotNone(cut)
            self.assertEqual(active["saved_tokens"], saved)
            self.assertEqual(active["cut_prefix"], prefix)
            self.assertEqual(shrunk, ToolWindows(eager=True).plan(turn, PLAN, render)[0])

    def test_count_is_read_only_and_overflow_does_not_evict_hot_state(self):
        engine = Engine.__new__(Engine)
        engine.scope = "warm"
        engine.spec = TEXT
        engine.policy = replace(PLAN, compact_tools=True, context=2400)
        engine.backend = Mock()
        engine.backend.tok.apply_chat_template.side_effect = lambda msgs, **_: list(tokens(msgs))
        engine.windows = ToolWindows()
        turn = case()
        measured = {}
        n = engine.prepare(replace(turn, preflight=True), count=True, stats=measured)
        window = preview_budget(turn, n, engine.policy, engine.spec, stats=measured)["tool_window"]
        self.assertTrue(window["advances"])
        self.assertEqual(window["before_new_cut"], len(tokens(turn.messages)))
        self.assertEqual(window["changed_suffix"] + window["unchanged_prefix"], n)
        self.assertLessEqual(n + turn.cap, engine.policy.context)
        self.assertFalse(engine.windows.cuts)
        engine.backend.expand.side_effect = lambda ids, images: (ids, [])
        stats = {}
        actual, _ = engine.prepare(turn, stats=stats)
        self.assertEqual(n, len(actual))
        self.assertEqual(measured, {k: stats[k] for k in measured})
        repeated = {}
        self.assertEqual(n, engine.prepare(turn, count=True, stats=repeated))
        old = preview_budget(turn, n, engine.policy, engine.spec, stats=repeated)["tool_window"]
        self.assertEqual(old["excerpts"], window["excerpts"])
        self.assertFalse(old["advances"])
        self.assertEqual((old["changed_suffix"], old["saved_tokens"]), (0, 0))
        self.assertTrue(engine.windows.cuts)
        current = engine.windows.cuts.copy()
        engine.backend.reset.reset_mock()
        turn.messages[0]["content"] += "x" * 5000
        self.assertGreater(
            engine.prepare(replace(turn, preflight=True), count=True), engine.policy.context
        )
        with self.assertRaises(ContextFull):
            engine.prepare(turn, count=True)
        payload = dict(messages=trace(1), atelier_preflight=True)
        self.assertTrue(parse(COUNT, payload, TEXT, PLAN).preflight)
        with self.assertRaises(Invalid):
            parse(MESSAGE, payload, TEXT, PLAN)
        with self.assertRaises(ContextFull):
            engine.prepare(turn)
        engine.backend.reset.assert_not_called()
        self.assertEqual(engine.windows.cuts, current)
