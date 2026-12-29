"""Reproduce a stop inside a fully accepted draft on a tiny hybrid model.

A fault-injection drafter proposes previously generated tokens so the verifier
really accepts a block containing the designated end token. No user weights.
Check the *next* answer against a fresh forward as well as the cache cursor.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from atelier_mlx.cache import state_position
from atelier_mlx.config import Policy, pressure
from atelier_mlx.telemetry import device_lock

if __package__:
    from .check_hybrid import construct
else:
    from check_hybrid import construct


def trial(backend, bits, temp, *, control_only=False):
    import mlx.core as mx

    ids = [(i % 127) + 10 for i in range(153)]
    turn = SimpleNamespace(
        images=[], temp=temp, seed=77, top_p=0.92 if temp else 1.0, cap=32, scope="test"
    )

    def call(prompt, enabled, cap=32):
        turn.cap = cap
        plan = Policy(2048, cap, 128, 3, 3, cache_edits=enabled, kv_bits=bits)
        metrics = {}
        got = [t for t, _, _ in backend.generate(prompt, [], turn, plan, metrics, lambda **kw: None)]
        return got, metrics

    backend.reset()
    base, _ = call(ids, False)
    # The bonus is token 0. Proposals occupy 1,2 then 4,5 and so on.
    # Choose an EOS not present before the intended round.
    start = next(
        i
        for i in range(7, len(base) - 3, 3)
        if len(set(base[i : i + 3])) == 3 and not set(base[i : i + 3]).intersection(base[:i])
    )
    original = backend.draft.draft_block
    for index in (start, start + 1, start + 2):
        stop = base[index]
        follow = ids + base[: index + 1] + [11, 12, 13, 14, 15]
        backend.reset()
        expected, _ = call(follow, False, 12)
        for enabled in (False,) if control_only else (False, True):
            backend.reset()
            cursor = 1

            def force(*args, **kw):
                nonlocal cursor
                native = original(*args, **kw)
                count = native.shape[1]
                prediction = mx.array([base[cursor : cursor + count]], dtype=native.dtype)
                cursor += count + 1
                return prediction

            with (
                patch.object(backend.tok, "eos_token_ids", {stop}),
                patch.object(backend.draft, "draft_block", force),
            ):
                actual, stats = call(ids, enabled)
            assert actual == base[: index + 1], (bits, temp, index, len(actual))
            position = state_position(backend.bank.state)
            assert position == len(backend.bank.ids) and position <= len(ids) + len(actual)
            assert backend.bank.ids == follow[:position]
            subsequent, info = call(follow, enabled, 12)
            assert subsequent == expected, (bits, temp, index, enabled)
            assert info["reused"] == position
            row = dict(
                bits=bits,
                temperature=temp,
                slot=index - start,
                enabled=enabled,
                prompt=len(ids),
                answer=len(actual),
                resumed=position,
                discarded=stats.get("stop_trim", 0),
                same=True,
                next_same=True,
            )
            print(json.dumps(row), flush=True)
            if index == start:
                if enabled:
                    assert position == len(ids) + index and row["discarded"] > 0
                else:
                    assert position == len(ids) - 1
            else:
                assert position >= len(ids) + index and not row["discarded"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--control-only", action="store_true")
    args = p.parse_args()
    if pressure() != 1:
        raise SystemExit("Requires normal memory pressure")
    with (
        device_lock(),
        tempfile.TemporaryDirectory() as t,
        patch.dict(os.environ, ATELIER_HOME=t, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1"),
    ):
        backend = construct(Path(t))
        try:
            for bits in (16, 8, 4):
                for temp in (0, 0.65):
                    trial(backend, bits, temp, control_only=args.control_only)
        finally:
            backend.close()


if __name__ == "__main__":
    main()
