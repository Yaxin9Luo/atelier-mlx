"""CPU-only, full token equality on code-sized edits inside a single message.

The reference is the original chat template with no token cache. The two
timed paths start from the same unedited file in the same authorization scope.
No hidden states or external code are read. Long fixtures may exceed a live
server's context and are never sent to a model.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import time

from atelier_mlx.cache import common
from atelier_mlx.config import resolve
from atelier_mlx.encoding import START, TextSpans
from atelier_mlx.protocol import qwen_tokens


def challenge(tok, repeats):
    rng = random.Random(578)
    pool = [
        "\x00",
        "\n",
        "\r\n",
        "\r",
        "\r\n\n   \t",
        "..\n\t  ",
        "'ll",
        "  's",
        "\u0301",
        "\u212b",
        "\u200d",
        "x\u0308",
        "  改动",
        "العربية",
        "😀",
        "\t\u2028 ",
        "+1",
        "==",
        "<|im_end|>",
        "<tool_call>",
        "<think>",
        START,
        "<|im_",
        " \\ \n",
        "🚴🏽‍♀️",
        "\nA",
        "\n\timport ",
        ";\n\n# test\n",
        "\n42",
        " \n\n \n ",
        "x" * 80,
    ]
    state = TextSpans(tok, 131072)
    if not state.lines:
        raise ValueError("Line guard did not match the tokenizer")
    splits = 0
    for i in range(repeats):
        # Force real within-message breaks even in the presence of deceptive delimiters.
        text = START + "user\n" + "".join(rng.choices(pool[:-10] + pool[-9:], k=3700))
        if i % 2:
            text += START + "user\n" + "".join(rng.choices(pool, k=100))
        expected = tok.encode(text, add_special_tokens=False)
        enc = state.prepare("check")
        actual = enc(text)
        if list(actual) != list(expected):
            raise RuntimeError(f"Line split changed token IDs in trial {i}")
        enc.commit(actual, {})
        splits += len(state.spans) > text.count(START)
    if not splits:
        raise RuntimeError("No long-span boundaries exercised")
    return splits


def inputs(rows):
    lines = [
        f"    ({n:04d}, 'mod_{n % 87}', 'local/{n:04d}/rule_{n % 27}.py', {n % 19}),\n"
        for n in range(rows)
    ]
    cut = rows // 2
    note = "    # Preserve the local build setting.\n"
    yield "retry", lines
    yield "prepend", [note] + lines
    yield "replace", lines[:cut] + [lines[cut].replace("rule_", "file_")] + lines[cut + 1 :]
    yield "insert", lines[:cut] + [note] + lines[cut:]
    yield "delete", lines[:cut] + lines[cut + 25 :]
    yield "append", lines + [note]
    yield "move", lines[cut:] + lines[:cut]


def run(alias, rows, repeats, fuzz):
    from mlx_lm.utils import load_tokenizer

    tok = load_tokenizer(resolve(alias).path)
    print(json.dumps(dict(model=alias, fuzz=fuzz, split=challenge(tok, fuzz))), flush=True)

    def build(lines, enc=None):
        source = "Review this patch manifest.\nFILES = [\n" + "".join(lines) + "]\n"
        messages = [dict(role="user", content=source)]
        return qwen_tokens(tok, messages, [], "off", encoding=enc)

    scenarios = list(inputs(rows))
    baseline = build(scenarios[0][1])
    if len(baseline) >= 131072:
        raise ValueError("Fixture too large for equality check, reduce --rows")
    for case, code in scenarios:
        ref = build(code)
        measurements = [[], []]
        hits = [0, 0]
        for i in range(repeats):
            for variant in (0, 1) if not i % 2 else (1, 0):
                cache = TextSpans(tok, 131072)
                cache.lines = bool(variant)
                primer = cache.prepare("project")
                before = build(scenarios[0][1], primer)
                if before != baseline:
                    raise RuntimeError("Initial file mismatch")
                primer.commit(before, {})
                start = time.perf_counter()
                step = cache.prepare("project")
                ids = build(code, step)
                stats = {}
                step.commit(ids, stats)
                measurements[variant].append(1000 * (time.perf_counter() - start))
                if ids != ref:
                    raise RuntimeError("Edited file mismatch")
                hits[variant] = stats.get("tokenizer_reused", 0)
        print(
            json.dumps(
                dict(
                    model=alias,
                    case=case,
                    input=len(ref),
                    unchanged=common(baseline, ref),
                    repeats=repeats,
                    message_hits=hits[0],
                    line_hits=hits[1],
                    message_ms=round(statistics.median(measurements[0]), 3),
                    line_ms=round(statistics.median(measurements[1]), 3),
                    same=True,
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", nargs="+")
    p.add_argument("--rows", type=int, default=3000)
    p.add_argument("--fuzz", type=int, default=15)
    p.add_argument("--repeats", type=int, default=5)
    a = p.parse_args()
    if not (1024 <= a.rows <= 4096 and 1 <= a.repeats <= 50 and 1 <= a.fuzz <= 500):
        p.error("Expected rows=1024..4096, repeats=1..50, fuzz=1..500")
    for model in a.models:
        run(model, a.rows, a.repeats, a.fuzz)
