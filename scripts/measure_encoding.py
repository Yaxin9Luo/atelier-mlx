"""Compare local Qwen template+tokenization cost without loading any weights.

Every timed answer is compared to the unmodified tokenizer's full token IDs.
The long case can exceed the serving window. No model prefill is involved.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time

from atelier_mlx.config import resolve
from atelier_mlx.encoding import START, TextSpans, supports
from atelier_mlx.protocol import MESSAGE, normalized, qwen_tokens

if __package__:
    from .check_context import INSPECT, trace
else:
    from check_context import INSPECT, trace


def audit(tok, vision):
    """Exercise context boundaries that a whitespace-based split would break."""
    bank = TextSpans(tok, 131072)
    checked = 0
    modes = ["off", "low", "xhigh"] if vision else ["off"]
    base, tools, _ = normalized(MESSAGE, dict(messages=trace(3, 75), tools=[INSPECT]))
    fragments = (
        " ",
        "\n\n",
        "\r\n",
        "\u0301",
        "e\u0301",
        "👩‍🔬",
        " 汉字 ",
        "<|im_end|>",
        START,
        "\u0000",
    )
    for idx, text in enumerate(fragments):
        m = [dict(role="system", content="Local project."), *base]
        m = [dict(b, content=text + b["content"] + text) if b["role"] == "tool" else b for b in m]
        if idx % 2:
            m.insert(-1, dict(role="system", content="Re-read the source."))
        for mode in modes:
            ref = qwen_tokens(tok, m, tools, mode)
            for scope in ("left", "left", "right"):
                enc = bank.prepare(scope)
                ids = qwen_tokens(tok, m, tools, mode, encoding=enc)
                if ids != ref:
                    raise ValueError("Boundary normalization changed token IDs")
                old = bank.scope
                stats = {}
                enc.commit(ids, stats)
                if scope != old and stats.get("tokenizer_reused", 0):
                    raise RuntimeError("Cross-session tokenizer hit")
                checked += 1
    return checked


def benchmark(name, repeats):
    from mlx_lm.utils import load_tokenizer

    spec = resolve(name)
    tok = load_tokenizer(spec.path)
    if not supports(tok):
        raise ValueError("Tokenizer outside the certified split conditions")
    print(json.dumps(dict(name=name, boundary_checks=audit(tok, spec.vision))), flush=True)
    for n in (3, 12, 40):
        msgs, tools, _ = normalized(MESSAGE, dict(messages=trace(n, 125), tools=[INSPECT]))
        bank = TextSpans(tok, 131072)
        prime = bank.prepare("test")
        ids = qwen_tokens(tok, msgs[:-1], tools, "off", encoding=prime)
        prime.commit(ids, {})
        tests = [
            ("append", msgs),
            ("edit", [dict(role="user", content="Different task signature"), *msgs[1:]]),
            ("retry", msgs),
        ]
        for task, case in tests:
            if task == "retry":
                enc = bank.prepare("test")
                enc.commit(qwen_tokens(tok, case, tools, "off", encoding=enc), {})
            ref = qwen_tokens(tok, case, tools, "off")
            times = [[], []]
            stats = {}
            for i in range(repeats):
                for cached in (0, 1) if i % 2 == 0 else (1, 0):
                    t = time.perf_counter()
                    enc = bank.prepare("test") if cached else None
                    out = qwen_tokens(tok, case, tools, "off", encoding=enc)
                    if cached:
                        # Keep the same previous turn for every timed comparison.
                        old = bank.spans, bank.files
                        enc.commit(out, stats)
                        bank.spans, bank.files = old
                    times[cached].append((time.perf_counter() - t) * 1000)
                    if out != ref:
                        raise RuntimeError("Full and incremental IDs disagree")
            print(
                json.dumps(
                    dict(
                        model=name,
                        case=task,
                        input=len(ref),
                        repeats=repeats,
                        full_ms=round(statistics.median(times[0]), 3),
                        reuse_ms=round(statistics.median(times[1]), 3),
                        **stats,
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", nargs="+")
    p.add_argument("--repeats", type=int, choices=range(1, 21), default=4)
    args = p.parse_args()
    for name in args.models:
        benchmark(name, args.repeats)
