"""Use actual local tokenizer templates without generation or model weights.

Render parallel historical tool calls, then replay that framing byte by byte as
if a model emitted it. Compare visible arguments to the originals. Only
synthetic source is used and no host-side action is executed.
"""

from __future__ import annotations

import argparse

from atelier_mlx.config import resolve
from atelier_mlx.protocol import MESSAGE, Visible, normalized

PATCH = {
    "name": "patch",
    "input_schema": {
        "type": "object",
        "required": ["path", "body"],
        "properties": {
            "path": {"type": "string"},
            "body": {"type": "string"},
            "line": {"type": "integer"},
            "atomic": {"type": "boolean"},
            "options": {"type": "object"},
            "labels": {"type": "array"},
        },
    },
}


def audit(name):
    from mlx_lm.utils import load_tokenizer

    tok = load_tokenizer(resolve(name).path)
    total = 0
    for code in (
        "",
        "  ",
        "\n",
        "null",
        "true",
        "[1, 2]",
        "\n  x < y\n  pass\n",
        "你好\r\n\r\n",
        "if (x >= 2) {\n  return '<button>go</button>';\n}",
    ):
        args = [
            dict(
                path="src/新建.py",
                body=code,
                line=9007199254740993,
                atomic=False,
                options={"test": True},
                labels=["a", "b"],
            ),
            dict(path="tests/test_script.py", body="pass\n", line=1, atomic=True),
        ]
        raw = [
            dict(role="user", content="Make the two edits."),
            dict(
                role="assistant",
                content=[
                    dict(type="tool_use", id=str(i), name="patch", input=v) for i, v in enumerate(args)
                ],
            ),
        ]
        msgs, tools, _ = normalized(MESSAGE, dict(messages=raw, tools=[PATCH]))
        text = tok.apply_chat_template(
            msgs, tools=tools, tokenize=False, add_generation_prompt=False, enable_thinking=False
        )
        reply = text.rsplit("<|im_start|>assistant", 1)[1].split("<|im_end|>", 1)[0]
        reply = reply[reply.index("<tool_call>") :]
        for width in (1, 8, len(reply)):
            visible = Visible("off", tools, lambda _: None)
            for start in range(0, len(reply), width):
                visible.add(reply[start : start + width])
            result = [p["input"] for p in visible.finish() if p["type"] == "tool_use"]
            if result != args:
                raise ValueError(f"Template round-trip failed at case {total} ({name})")
            total += 1
    print(name, total, "parallel tool template replays passed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", nargs="+")
    args = p.parse_args()
    for name in args.models:
        audit(name)
