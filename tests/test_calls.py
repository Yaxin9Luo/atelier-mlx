import json
from unittest import TestCase

from atelier_mlx.protocol import Invalid, Visible, strict_json

from .support import request

TOOL = {
    "name": "patch",
    "input_schema": {
        "type": "object",
        "properties": {
            "path": {"type": "string"},
            "body": {"type": "string"},
            "offset": {"type": "integer"},
            "allow": {"type": "boolean"},
            "names": {"type": "array"},
            "options": {"type": "object"},
            "ratio": {"type": "number"},
            "label": {"type": ["integer", "null"]},
        },
        "required": ["path", "body"],
        "additionalProperties": False,
    },
}


def tags(fields):
    items = "".join(f"<parameter={key}>\n{value}\n</parameter>\n" for key, value in fields)
    return f"<tool_call>\n<function=patch>\n{items}</function>\n</tool_call>"


def text(obj):
    return "<tool_call>" + json.dumps(obj) + "</tool_call>"


def read(raw, chunk=1):
    seen = []
    v = Visible("off", request(tools=[TOOL]).tools, seen.append)
    for start in range(0, len(raw), chunk):
        v.add(raw[start : start + chunk])
    parts = v.finish()
    return parts, "".join(seen)


class ArgumentTests(TestCase):
    def test_code_is_not_stripped_or_decoded_as_markup(self):
        values = [
            "",
            "  ",
            "null",
            '{"text":"true"}',
            "\n  if a < b:\n      return '<div>&quot;</div>'\n\n",
            "  你好 🌿\r\n\tend\r\n",
        ]
        for value in values:
            raw = tags([("path", "a.py"), ("body", value)])
            for size in (1, 7, len(raw)):
                result, emitted = read(raw, size)
                self.assertEqual(emitted, "")
                self.assertEqual(result[0]["input"], {"path": "a.py", "body": value})
                self.assertEqual(len(result), 1)

    def test_exact_declared_types_and_no_float_round_trip(self):
        fields = [
            ("path", "x"),
            ("body", "null"),
            ("offset", "9007199254740993"),
            ("allow", "False"),
            ("names", '["a", "b"]'),
            ("options", '{"a": 123}'),
            ("ratio", "0.75"),
            ("label", "null"),
        ]
        expected = dict(
            path="x",
            body="null",
            offset=9007199254740993,
            allow=False,
            names=["a", "b"],
            options={"a": 123},
            ratio=0.75,
            label=None,
        )
        for raw in (tags(fields), text({"name": "patch", "arguments": expected})):
            self.assertEqual(read(raw)[0][0]["input"], expected)

    def test_malformed_second_call_never_dispatches_the_first(self):
        args = [("path", "a.py"), ("body", "hello")]
        good = tags(args)
        for bad in (
            good.replace("hello\n</parameter>", "partial"),
            good.replace("</function>", "extra</function>"),
            good.replace("</function>", ""),
            good.replace("<function=patch>", "<function=patch"),
            tags(args[:1]),
            tags(args + [("offset", "true")]),
            tags(args + [("offset", "1.25")]),
            tags(args + [("allow", "yes")]),
            tags(args + [("path", "b.py")]),
            tags(args + [("other", "oops")]),
            tags(args + [("names", "[1,]")]),
            tags(args + [("options", '{"a":1,"a":2}')]),
            tags(args + [("ratio", "1e999")]),
            tags(args + [("body", "<parameter=next>")]),
            '<tool_call>{"name":"patch","arguments":{"path":"a","path":"b","body":"w"}}</tool_call>',
            text({"name": "patch", "arguments": {"path": "a"}}),
            text({"name": "patch", "arguments": {"path": "a", "body": "b", "offset": True}}),
            text({"name": "patch", "arguments": dict(args), "input": dict(args)}),
        ):
            result, _ = read(good + bad)
            self.assertTrue(all(p["type"] == "text" for p in result), bad)
            self.assertEqual("".join(p["text"] for p in result), good + bad)

    def test_no_dispatch_when_text_was_removed_from_a_parameter(self):
        damaged = tags([("path", "test.py"), ("body", "one<think>private</think>two")])
        for width in (1, 8, len(damaged)):
            result, shown = read(damaged, width)
            self.assertTrue(all(p["type"] == "text" for p in result))
            self.assertNotIn("private", str(result) + shown)

    def test_duplicate_json_keys_fail_closed_even_in_nested_objects(self):
        with self.assertRaises(Invalid):
            strict_json('{"outer":{"a":"first","\\u0061":"second"}}')
