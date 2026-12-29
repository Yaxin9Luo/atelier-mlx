import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from atelier_mlx.engine import Completion, Engine
from atelier_mlx.modes import InvalidMode, mode_for
from atelier_mlx.protocol import (
    CHAT,
    COUNT,
    IMAGE,
    MESSAGE,
    RESPONSES,
    Invalid,
    Visible,
    parse,
    qwen_tokens,
    standard_messages,
    strict_json,
    tool_repeats,
)
from atelier_mlx.wire import Wire

from .support import BODY, HYBRID, PLAN, TEXT, request

TOOL = {"name": "measure", "description": "read width", "input_schema": {"type": "object"}}
CALL = '<tool_call>{"name":"measure","arguments":{"size":7}}</tool_call>'
ARGS = {"type": "tool_use", "id": "call_demo", "name": "measure", "input": {"size": 7}}
MESSAGE_TEXT = dict(type="text", text="ready")
PNG = "data:image/png;base64,dGVzdA=="


class RequestTests(unittest.TestCase):
    def test_failed_rounds_require_an_unbroken_run_of_explicit_errors(self):
        user = dict(role="user", content="First instruction")

        def batch(i, flags):
            calls = [dict(ARGS, id=f"{i}-{j}", input={"part": i + j}) for j in range(len(flags))]
            results = [
                dict(
                    type="tool_result",
                    tool_use_id=call["id"],
                    is_error=flag,
                    content="[tool_result is_error=true]\nchanging " + str(i),
                )
                for call, flag in zip(calls, flags, strict=True)
            ]
            return [dict(role="assistant", content=calls), dict(role="user", content=results[::-1])]

        def adverse(*tail):
            body = dict(messages=[user, *tail], tools=[TOOL])
            return parse(MESSAGE, body, TEXT, PLAN)

        e1, e2 = batch(1, [True]), batch(2, [True, True])
        bad = adverse(*e1, *e2)
        self.assertEqual((bad.failed_rounds, bad.tool_errors, bad.repeated_batches), (2, 3, 0))
        self.assertEqual(adverse(*e1, *batch(3, [True, False])).failed_rounds, 0)
        self.assertEqual(adverse(*e1, *batch(3, [False, True]), *e2).failed_rounds, 1)
        self.assertEqual(adverse(*e1, *e2, user).failed_rounds, 0)
        self.assertEqual(adverse(*e1, user, *e2).failed_rounds, 1)
        body = dict(messages=[user, *e1, *e2], tools=[TOOL])
        count = parse(COUNT, body, TEXT, PLAN)
        self.assertEqual(count.failed_rounds, 0)
        self.assertEqual(count.messages, bad.messages)
        long = [m for i in range(70) for m in batch(i, [True])]
        self.assertEqual(adverse(*long).failed_rounds, 64)

    def test_identical_rounds_pair_results_by_id_and_stop_at_new_input(self):
        def exchange(index, text="unchanged"):
            keys = [f"{index}-{j}" for j in (0, 1)]
            return [
                dict(
                    role="assistant",
                    content=[dict(ARGS, id=k, input={"part": j}) for j, k in enumerate(keys)],
                ),
                dict(
                    role="user",
                    content=list(
                        reversed(
                            [
                                dict(type="tool_result", tool_use_id=k, content=text + str(j))
                                for j, k in enumerate(keys)
                            ]
                        )
                    ),
                ),
            ]

        user = dict(role="user", content="First instruction")
        history = [user, *exchange(1, "original"), *exchange(2), *exchange(3)]
        body = dict(messages=history, tools=[TOOL])
        turn = parse(MESSAGE, body, TEXT, PLAN)
        self.assertEqual((turn.repeated_batches, turn.identical_rounds), (3, 2))
        self.assertEqual(turn.messages, parse(COUNT, body, TEXT, PLAN).messages)
        self.assertEqual(parse(COUNT, body, TEXT, PLAN).repeated_batches, 0)
        for tail in ([user], [user, *exchange(4)]):
            new = parse(MESSAGE, dict(body, messages=history + tail), TEXT, PLAN)
            self.assertEqual((new.repeated_batches, new.identical_rounds), (0, 0))
        follow = exchange(4)
        follow[0]["content"].insert(0, dict(type="text", text="Different reply"))
        t = parse(MESSAGE, dict(body, messages=history + follow), TEXT, PLAN)
        self.assertEqual((t.repeated_batches, t.identical_rounds), (4, 0))
        follow[0]["content"][1]["input"]["part"] = False
        self.assertEqual(
            parse(MESSAGE, dict(body, messages=history + follow), TEXT, PLAN).repeated_batches, 0
        )
        history[-1]["content"][0]["is_error"] = True
        self.assertEqual(parse(MESSAGE, body, TEXT, PLAN).identical_rounds, 0)

    def test_tool_repetition_requires_complete_exchanges_and_is_bounded(self):
        a = dict(role="assistant", content="", tool_calls=[ARGS])
        t = dict(role="tool", content="ok")
        self.assertEqual(tool_repeats([a, t] * 80), (64, 64))
        for msgs in ([a, t, a], [a, t, a, t, t], [a, t, t, a, t], [t, t], []):
            self.assertEqual(tool_repeats(msgs), (0, 0))

    def test_repeats_across_transports_ignore_ids_but_never_images_or_status_changes(self):
        user = dict(role="user", content="start")
        chat, responses, messages = [user], [user], [user]
        for i in ("a", "b"):
            fn = dict(name="measure", arguments="{}")
            chat += [
                dict(role="assistant", content="", tool_calls=[dict(id=i, function=fn)]),
                dict(role="tool", tool_call_id=i, content="result"),
            ]
            responses += [
                dict(type="function_call", call_id=i, **fn),
                dict(type="function_call_output", call_id=i, output="result"),
            ]
            messages += [
                dict(role="assistant", content=[dict(ARGS, id=i)]),
                dict(role="user", content=[dict(type="tool_result", tool_use_id=i, content="result")]),
            ]
        for route, body in ((CHAT, dict(messages=chat)), (RESPONSES, dict(input=responses))):
            turn = parse(route, body, TEXT, PLAN)
            self.assertEqual((turn.repeated_batches, turn.identical_rounds), (2, 2))
        messages[-1]["content"][0]["is_error"] = True
        messages[-3]["content"][0]["content"] = "[tool_result is_error=true]\nresult"
        t = parse(MESSAGE, dict(messages=messages), TEXT, PLAN)
        self.assertEqual(t.messages[-1], t.messages[-3])
        self.assertEqual((t.repeated_batches, t.identical_rounds, t.tool_errors), (2, 0, 1))
        chat[0] = dict(role="user", content=[dict(type="image_url", image_url=dict(url=PNG))])
        t = parse(CHAT, dict(messages=chat), HYBRID, PLAN)
        self.assertEqual((t.repeated_batches, t.identical_rounds), (0, 0))

    def test_error_bit_stays_on_the_failed_parallel_result(self):
        user = {"role": "user", "content": "Edit the files."}
        calls = dict(role="assistant", content=[dict(ARGS, id=i) for i in ("a", "b")])
        results = [
            dict(type="tool_result", tool_use_id="b", content="no change", is_error=True),
            dict(type="tool_result", tool_use_id="a", content="ok", is_error=False),
        ]
        body = dict(messages=[user, calls, dict(role="user", content=results)], tools=[TOOL])
        for route in (MESSAGE, COUNT):
            turn = parse(route, body, TEXT, PLAN)
            self.assertEqual(turn.tool_errors, 1)
            m = turn.messages
            self.assertEqual(m[-2], dict(role="tool", content="ok"))
            self.assertEqual(m[-1], dict(role="tool", content="[tool_result is_error=true]\nno change"))
        results[1]["content"] = "[tool_result is_error=true]\nfrom a file"
        self.assertEqual(parse(MESSAGE, body, TEXT, PLAN).tool_errors, 1)
        self.assertIsNone(parse(CHAT, BODY, TEXT, PLAN).tool_errors)
        for bad in ("false", 1, [], None):
            results[0]["is_error"] = bad
            with self.assertRaises(Invalid):
                parse(MESSAGE, body, TEXT, PLAN)

    def test_parallel_results_keep_identity_across_all_transports(self):
        expected = None
        for seq in (("a", "b"), ("b", "a")):
            calls = [dict(ARGS, id=k, input={"file": k}) for k in ("a", "b")]
            results = [dict(type="tool_result", tool_use_id=k, content=f"file {k}") for k in seq]
            msg = dict(
                messages=[
                    *BODY["messages"],
                    dict(role="assistant", content=calls),
                    dict(role="user", content=results),
                ]
            )
            chat = dict(
                messages=[
                    *BODY["messages"],
                    dict(
                        role="assistant",
                        content=None,
                        tool_calls=[
                            dict(id=k, function=dict(name="measure", arguments={"file": k}))
                            for k in ("a", "b")
                        ],
                    ),
                    *[dict(role="tool", tool_call_id=k, content=f"file {k}") for k in seq],
                ]
            )
            resp = dict(
                input=[
                    *BODY["messages"],
                    *[
                        dict(type="function_call", name="measure", arguments={"file": k}, call_id=k)
                        for k in ("a", "b")
                    ],
                    *[dict(type="function_call_output", call_id=k, output=f"file {k}") for k in seq],
                ]
            )
            for route, payload in ((MESSAGE, msg), (CHAT, chat), (RESPONSES, resp)):
                actual = parse(route, payload, TEXT, PLAN)
                self.assertEqual([m["content"] for m in actual.messages[-2:]], ["file a", "file b"])
                if expected is None:
                    expected = actual
                self.assertEqual(expected, actual)
                for item in actual.messages:
                    self.assertFalse(any(k.startswith("_") for k in item))

    def test_reordered_media_moves_with_its_result_and_preserves_siblings(self):
        def image(value):
            return dict(type="image", source=dict(type="base64", media_type="image/png", data=value))

        before, first, second, third, after = "YQ==", "Yg==", "Yw==", "ZA==", "ZQ=="
        msg = dict(
            messages=[
                dict(role="user", content=[image(before)]),
                dict(role="assistant", content=[dict(ARGS, id=k) for k in ("a", "b", "c")]),
                dict(
                    role="user",
                    content=[
                        dict(type="tool_result", tool_use_id="b", content=[image(third)]),
                        dict(type="tool_result", tool_use_id="c", content="done"),
                        dict(type="tool_result", tool_use_id="a", content=[image(first), image(second)]),
                        image(after),
                    ],
                ),
            ]
        )
        turn = parse(MESSAGE, msg, HYBRID, PLAN)
        self.assertEqual([m["data"] for m in turn.images], [before, first, second, third, after])
        self.assertEqual(
            [m["content"] for m in turn.messages[-4:]], [IMAGE + "\n" + IMAGE, IMAGE, "done", IMAGE]
        )

    def test_ambiguous_or_invalid_parallel_joins_fail_closed(self):
        for ids, replies in (
            (["a"], ["b"]),
            (["a", "a"], ["a", "b"]),
            (["a", "b"], ["a", "a"]),
            (["a", "b"], ["b"]),
            (["a", "b"], ["b", None]),
            (["a", "b"], ["b", {}]),
            ([None, None], [None]),
            ([None], [None, None]),
        ):
            data = dict(
                messages=[
                    *BODY["messages"],
                    dict(role="assistant", content=[dict(ARGS, id=k) for k in ids]),
                    dict(
                        role="user",
                        content=[dict(type="tool_result", tool_use_id=k, content="r") for k in replies],
                    ),
                ]
            )
            with self.assertRaises(Invalid):
                parse(MESSAGE, data, TEXT, PLAN)

    def test_compatible_requests_normalize_to_one_conversation(self):
        msg = dict(
            messages=[
                *BODY["messages"],
                dict(role="assistant", content=[ARGS]),
                dict(
                    role="user",
                    content=[dict(type="tool_result", tool_use_id="call_demo", content="blue")],
                ),
            ],
            tools=[TOOL],
        )
        chat = dict(
            messages=[
                *BODY["messages"],
                dict(
                    role="assistant",
                    content=None,
                    tool_calls=[
                        dict(type="function", function=dict(name="measure", arguments='{"size":7}'))
                    ],
                ),
                dict(role="tool", content="blue"),
            ],
            tools=[
                dict(
                    type="function",
                    function=dict(
                        name="measure", parameters={"type": "object"}, description="read width"
                    ),
                )
            ],
        )
        responses = dict(
            input=[
                *BODY["messages"],
                dict(type="function_call", name="measure", arguments='{"size":7}'),
                dict(type="function_call_output", output="blue"),
            ],
            tools=[TOOL],
        )
        a, b, c = [
            parse(route, body, TEXT, PLAN)
            for route, body in [(MESSAGE, msg), (CHAT, chat), (RESPONSES, responses)]
        ]
        self.assertEqual(a, b)
        self.assertEqual(a, c)
        self.assertEqual([m["role"] for m in a.messages], ["user", "assistant", "tool"])

    def test_namespaces_flatten_and_restore_without_aliasing(self):
        group = dict(
            type="namespace", name="paint", tools=[dict(type="function", name="measure", parameters={})]
        )
        turn = parse(RESPONSES, dict(input="ok", tools=[group]), TEXT, PLAN)
        self.assertEqual(turn.tools[0]["function"]["name"], "paint__measure")
        model = Visible("off", turn.tools, lambda s: None)
        model.add(CALL.replace("measure", "paint__measure"))
        result = Completion(model.finish(), dict(input=5, output=6), "stop")
        response = Wire(RESPONSES, "spec").response(result)
        fn = response["output"][0]
        self.assertEqual(
            (fn["type"], fn["namespace"], fn["name"]), ("function_call", "paint", "measure")
        )
        history = [*BODY["messages"], fn, dict(type="function_call_output", output="7")]
        other = parse(RESPONSES, dict(input=history, tools=[group]), TEXT, PLAN)
        self.assertEqual(other.messages[1]["tool_calls"][0]["function"]["name"], "paint__measure")
        with self.assertRaises(Invalid):
            parse(
                RESPONSES,
                dict(input="ok", tools=[group, dict(type="function", name="paint__measure")]),
                TEXT,
                PLAN,
            )

    def test_session_modes_are_explicit(self):
        self.assertEqual(mode_for({"enable_thinking": True}, "off"), "medium")
        self.assertEqual(mode_for({"chat_template_kwargs": {"reasoning_effort": "low"}}, "off"), "low")
        self.assertEqual(mode_for({"enable_thinking": False}, "xhigh"), "off")
        self.assertEqual(mode_for({}, "xhigh"), "xhigh")
        for body in (
            {"enable_thinking": 1},
            {"reasoning_effort": "high"},
            {"enable_thinking": False, "reasoning_effort": "low"},
            {"enable_thinking": True, "chat_template_kwargs": {"enable_thinking": False}},
        ):
            with self.assertRaises(InvalidMode):
                mode_for(body, "off")
        with self.assertRaises(Invalid):
            request(enable_thinking=True)

    def test_schema_and_limits(self):
        bad = (
            dict(n=True),
            dict(model="remote"),
            dict(n=2),
            dict(max_tokens=True),
            dict(messages=[]),
            dict(messages=[None]),
            dict(temperature=float("nan")),
            dict(tools=[TOOL, TOOL]),
            dict(tool_choice="required"),
            dict(stream="true"),
            dict(seed=-1),
            dict(previous_response_id="foo"),
            dict(store=True),
            dict(messages=[dict(role="user", content="<|image_pad|>")]),
            dict(max_tokens=129),
            dict(stop=["!"]),
        )
        for args in bad:
            with self.subTest(field=list(args)), self.assertRaises(Invalid):
                request(**args)
        for json in ('{"v":-Infinity}', '{"v":NaN}', r'{"v":"\ud800"}'):
            with self.assertRaises(ValueError):
                strict_json(json)
        self.assertEqual(parse(COUNT, BODY, TEXT, PLAN).cap, 1)

    def test_remote_images_never_resolved(self):
        def inp(value):
            return dict(input=[dict(role="user", content=[dict(type="input_image", image_url=value)])])

        for url in ("https://example.invalid/image.png", "file:///no", "data:image/png;base64,bad"):
            with self.assertRaises(Invalid):
                parse(RESPONSES, inp(url), HYBRID, PLAN)
        with self.assertRaises(Invalid):
            parse(RESPONSES, inp(PNG), TEXT, PLAN)
        turn = parse(RESPONSES, inp(PNG), HYBRID, PLAN)
        self.assertEqual(turn.messages[0]["content"], IMAGE)
        self.assertEqual(turn.images[0]["media_type"], "image/png")

    def test_only_initial_system_roles_coalesced(self):
        def system(x):
            return dict(role="system", content=x)

        raw = [system("a"), system("b"), *BODY["messages"], system("c"), *BODY["messages"]]
        clean = standard_messages(raw)
        self.assertEqual(clean, [system("a\nb"), *raw[2:]])
        tok = SimpleNamespace(chat_template="unrecognized")
        with self.assertRaises(ValueError):
            qwen_tokens(tok, clean, [], "off")

    def test_token_counts_do_not_touch_hot_state_or_encode_images(self):
        engine = Engine.__new__(Engine)
        engine.scope = "warm"
        engine.spec = HYBRID
        engine.policy = PLAN
        engine.backend = Mock()
        engine.backend.tok.apply_chat_template.return_value = [5, 6, 7]
        engine.backend.estimate.return_value = 18
        turn = request()
        self.assertEqual(engine.prepare(turn, count=True), 18)
        engine.backend.expand.assert_not_called()
        engine.backend.reset.assert_not_called()
        self.assertEqual(engine.scope, "warm")
        engine.backend.estimate.return_value = 100000
        with self.assertRaises(Invalid):
            engine.prepare(turn, count=True)
        self.assertEqual(engine.scope, "warm")


class OutputTests(unittest.TestCase):
    def feed(self, text, width=1, mode="off"):
        emitted = []
        v = Visible(mode, request(tools=[TOOL]).tools, emitted.append)
        for i in range(0, len(text), width):
            v.add(text[i : i + width])
        return v.finish(), "".join(emitted)

    def test_hide_markers_even_when_split_and_after_a_tool(self):
        raw = "start<think>discard</think>ing" + CALL + "<think>discard too</think>end"
        for step in (1, 2, 7, len(raw)):
            blocks, stream = self.feed(raw, step)
            self.assertEqual(stream, "starting")
            self.assertNotIn("discard", str(blocks))
            self.assertEqual(blocks[1]["input"], ARGS["input"])
            self.assertEqual(blocks[2]["text"], "end")
        self.assertEqual(self.feed("unclosed", mode="low"), ([], ""))
        self.assertEqual(self.feed("private</think>answer", mode="xhigh")[1], "answer")
        self.assertEqual(self.feed("1 < 2. <t")[1], "1 < 2. <t")

    def test_partial_or_undeclared_calls_are_never_actions(self):
        for raw in (CALL[:-2], CALL.replace("measure", "unregistered"), CALL.replace("7", "NaN")):
            parts, _ = self.feed(raw)
            self.assertTrue(all(p["type"] == "text" for p in parts))
            self.assertEqual("".join(p["text"] for p in parts), raw)

    def test_tool_batch_is_atomic_on_bad_or_truncated_completion(self):
        for tail in (CALL[:-3], CALL.replace("measure", "unknown"), CALL.replace("7", "NaN")):
            parts, _ = self.feed(CALL + tail)
            self.assertTrue(all(p["type"] == "text" for p in parts))
        parts, _ = self.feed(CALL + CALL)
        self.assertEqual([p["type"] for p in parts], ["tool_use", "tool_use"])
        v = Visible("off", request(tools=[TOOL]).tools, lambda s: None)
        v.add(CALL)
        self.assertEqual(v.finish(limited=True), [dict(type="text", text=CALL)])

    def test_streams_emit_one_message_and_distinct_call_indexes(self):
        rows = dict(input=20, output=12, reused=14)
        result = Completion([MESSAGE_TEXT, ARGS, dict(ARGS, id="call_two")], rows, "stop")
        for route in (CHAT, MESSAGE, RESPONSES):
            instance = Wire(route, "local", include_usage=True)
            output = instance.response(result)
            events = [
                e for _, e in [*instance.start(20), *instance.text("ready"), *instance.end(result)]
            ]
            if route == MESSAGE:
                self.assertEqual(
                    [e["index"] for e in events if e["type"] == "content_block_start"], [0, 1, 2]
                )
                self.assertEqual(output["stop_reason"], "tool_use")
            elif route == CHAT:
                self.assertEqual(output["choices"][0]["finish_reason"], "tool_calls")
                self.assertEqual(events[-1], "[DONE]")
                self.assertEqual(events[-2]["usage"]["prompt_tokens_details"]["cached_tokens"], 14)
            else:
                self.assertEqual([e["sequence_number"] for e in events], list(range(len(events))))
                self.assertEqual(events[-1]["response"], output)
                self.assertEqual(
                    [p["type"] for p in output["output"]], ["message", "function_call", "function_call"]
                )

    def test_length_finish_is_not_success(self):
        result = Completion([MESSAGE_TEXT], dict(input=1, output=1), "length")
        self.assertEqual(Wire(MESSAGE, "local").response(result)["stop_reason"], "max_tokens")
        self.assertEqual(Wire(CHAT, "local").reason(result), "length")
        self.assertEqual(Wire(RESPONSES, "local").response(result)["status"], "incomplete")
