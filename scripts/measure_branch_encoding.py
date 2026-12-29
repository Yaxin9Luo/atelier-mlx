"""Time same-project tokenizer reuse across a detour. No weights or forwards.

Use actual local chat templates and real branch eviction with placeholder KV
charges. The synthetic 4K and 19K prompts are a CPU test, not a throughput or
hardware memory measurement. Also check cache expiry and a different scope.
"""

from __future__ import annotations

import argparse
import json
import time
from statistics import median

from atelier_mlx.config import MIB, resolve
from atelier_mlx.encoding import TextSpans, supports
from atelier_mlx.engine import offline
from atelier_mlx.protocol import qwen_tokens
from atelier_mlx.resident import Branches, Prompt

if __package__:
    from .measure_file_edits import inputs
else:
    from measure_file_edits import inputs


def trial(name, repeats, sizes):
    offline()
    from mlx_lm.utils import load_tokenizer

    spec = resolve(name)
    tok = load_tokenizer(spec.path)
    if not supports(tok):
        raise ValueError("Expected a certified text tokenizer")

    def render(lines, encoding=None):
        source = "Review this patch manifest.\nFILES = [\n" + "".join(lines) + "]\n"
        return qwen_tokens(tok, [dict(role="user", content=source)], [], "off", encoding=encoding)

    for n in sizes:
        bank = TextSpans(tok, 32768)
        cases = dict(inputs(n))
        original = cases["retry"]
        enc = bank.prepare("project")
        ids = render(original, enc)
        enc.commit(ids, {})
        if len(ids) > 32768:
            raise ValueError("Reduce the number of rows")
        # Charge nominal native attention plus a placeholder for hybrid state.
        entry = Prompt(ids, None, spec.kv_bytes * len(ids) + (320 * MIB if spec.vision else 0))
        pool = Branches(4096)
        pool.park("project", entry, spans=bank)
        if not entry.tokens:
            raise ValueError("Synthetic fixture exceeds parking budget")
        other = bank.prepare("detour")
        other.commit(render([f"detour_{n} = 1\n" for n in range(256)], other), {})
        assert bank.scope == "detour"
        for case in ("retry", "prepend", "replace", "move"):
            expected = render(cases[case])
            stats = {}
            cost = [[], []]
            for lap in range(repeats):
                for kind in (0, 1) if lap % 2 == 0 else (1, 0):
                    # Count-only probe must not replace 'detour' or refresh the TTL.
                    t0 = time.perf_counter()
                    enc = bank.prepare("project", parked=pool.indexes("project") if kind else ())
                    actual = render(cases[case], enc)
                    cost[kind].append((time.perf_counter() - t0) * 1000)
                    assert actual == expected, "Token mismatch"
                    assert bank.scope == "detour", "A count mutated the active index"
                    if kind:
                        restored = bank.scope, bank.spans, bank.files
                        enc.commit(actual, stats)
                        bank.scope, bank.spans, bank.files = restored
            assert stats["tokenizer_parked"] == stats["tokenizer_reused"] > 0
            print(
                json.dumps(
                    dict(
                        model=name,
                        rows=n,
                        case=case,
                        input=len(expected),
                        repeats=repeats,
                        skipped=stats["tokenizer_parked"],
                        charged=entry.tokens.charge,
                        original_ms=round(median(cost[0]), 3),
                        parked_ms=round(median(cost[1]), 3),
                        exact=True,
                    )
                ),
                flush=True,
            )
        # Identical bytes under an unrelated project and an expired page are misses.
        for scope in ("private", "project"):
            if scope == "project":
                pool.expire(10, now=entry.parked_at + 20)
                assert not pool.used
            enc = bank.prepare(scope, parked=pool.indexes(scope))
            actual = render(original, enc)
            stats = {}
            enc.commit(actual, stats)
            assert actual == ids and not stats.get("tokenizer_reused")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", nargs="+")
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument("--rows", type=int, nargs="+", default=[144, 620])
    args = p.parse_args()
    if args.repeats < 2 or args.repeats % 2:
        p.error("Use a positive even repeat count")
    for model in args.models:
        trial(model, args.repeats, args.rows)
