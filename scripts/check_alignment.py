"""Reproduce a shape-sensitive text edit with the local Qwen3-4B fixture.

No source or generated text is saved. Compare the exact input arrays, layer
states, generated tokens and separately the validity of the proposed patch.
The default path includes a manual fresh-state reconstruction. Aligned mode
checks one-step, warm, and completely cold second requests at the same step.
Add --sweep to compare every prompt KV position to a cold reference after
edits, scope switches, disconnects and disk restores with one KV precision.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from atelier_mlx.cache import common, state_position
from atelier_mlx.config import Hardware, policy, require_runtime, resolve
from atelier_mlx.engine import Engine
from atelier_mlx.protocol import CHAT, MESSAGE, parse, qwen_tokens
from atelier_mlx.snapshots import Snapshots
from atelier_mlx.startup import loaded_engine
from atelier_mlx.telemetry import device_lock, sample, timing_window

if __package__:
    from .check_long_agent import GOAL, SYSTEM, TOOLS, Release
else:
    from check_long_agent import GOAL, SYSTEM, TOOLS, Release


def status(reply):
    """Only the known API and structurally whitelisted checks are eligible."""
    if reply.finish == "length":
        return "limit"
    calls = [p for p in reply.parts if p["type"] == "tool_use"]
    if len(calls) != 1 or calls[0]["name"] != "edit_file":
        return "nonedit"
    with tempfile.TemporaryDirectory() as directory:
        job = Release(Path(directory))
        job.start("booking.py")
        if job.perform("edit_file", calls[0]["input"]) != "File updated.":
            return "invalid"
        result = job.test("booking.py", final=True)
        if result == "PASS":
            return "pass"
        return "shape" if result.startswith("Only") else "fail"


def values(state, positions):
    import mlx.core as mx

    if state_position(state) < positions:
        raise ValueError("Short prefill")
    return [
        mx.array(t[:, :, :positions])
        for layer in state
        for field in (layer.keys, layer.values)
        for t in (field if isinstance(field, (tuple, list)) else (field,))
    ]


def differences(a, b, start, stop):
    import mlx.core as mx

    same = [mx.array_equal(x[:, :, start:stop], y[:, :, start:stop]) for x, y in zip(a, b, strict=True)]
    mx.eval(same)
    return sum(not x.item() for x in same)


def seed(engine, ids, stop, scope):
    """One fresh prefill, without splicing or taking any prior state."""
    import mlx.core as mx
    from mlx_lm.generate import generation_stream
    from mlx_lm.models.cache import make_prompt_cache

    if engine.policy.aligned_prefill or engine.policy.kv_bits != 16:
        raise ValueError("Manual control requires standard native KV")
    backend = engine.backend
    backend.state = make_prompt_cache(backend.model)
    with mx.stream(generation_stream):
        backend.model(mx.array([ids[:stop]]), cache=backend.state)
        mx.eval([layer.state for layer in backend.state])
    mx.synchronize()
    backend.history = ids[:stop]
    engine.scope = scope


def qkv(engine, ids, split):
    """Check the QKV projections before attention and before any KV reads."""
    import mlx.core as mx

    core = engine.backend.model.model
    layer = core.layers[0]
    proj = layer.self_attn

    def calculate(seq):
        h = core.embed_tokens(mx.array([seq]))
        z = layer.input_layernorm(h)
        out = (h, z, proj.q_proj(z), proj.k_proj(z), proj.v_proj(z))
        mx.eval(out)
        return out

    first = calculate(ids)
    last = calculate(ids[split:])
    return {
        k: bool(mx.array_equal(x[:, split:], y).item())
        for k, x, y in zip(("embedding", "norm", "q", "k", "v"), first, last, strict=True)
    }


def exercise(engine, project, guard):
    import mlx.core as mx

    backend = engine.backend
    spec, plan = engine.spec, engine.policy

    def prepare(history, cap=768):
        return parse(
            MESSAGE,
            dict(
                model=spec.alias,
                system=SYSTEM,
                tools=TOOLS,
                messages=history,
                max_tokens=cap,
                temperature=0,
                top_p=1,
                seed=919,
            ),
            spec,
            plan,
            scope="release-0",
        )

    def inputs(turn):
        return qwen_tokens(backend.tok, turn.messages, turn.tools, turn.mode)

    def request(path):
        return [dict(role="user", content=s) for s in (GOAL, project.start(path, verify_reads=True))]

    prior = prepare(request("shipping.py"), 1)
    history = request("booking.py")
    turn = prepare(history)
    a, w = inputs(turn), inputs(prior)
    split = common(a, w)
    if not 0 < split < len(a) - 1:
        raise ValueError("Expected a shared prefix with a different tail")
    print(json.dumps(dict(split=split, projection_equal=qkv(engine, a[:-1], split))), flush=True)
    variants = ["first", "after_other"]
    if not plan.aligned_prefill:
        variants += ["fresh_split", "fresh_whole"]
    variants.append("cold_second")
    first_kv = warm_kv = first_reads = reference_ids = reference_reply = warm_reply = None
    for mode in variants:
        guard()
        engine.reset()
        if mode == "after_other":
            engine.run(prior)
        elif mode == "fresh_split":
            seed(engine, a, split, turn.scope)
        reply = engine.run(turn, keep_tokens=True)
        states = values(backend.state, len(a) - 1)
        mx.eval(states)
        calls = [p for p in reply.parts if p["type"] == "tool_use"]
        if (
            len(calls) != 2
            or {x["input"].get("path") for x in calls} != {"release.txt", "booking.py"}
            or any(x["name"] != "read_file" for x in calls)
        ):
            raise RuntimeError("Initial tool calls differ from the two-read fixture")
        pair = [
            dict(role="assistant", content=reply.parts),
            dict(role="user", content=[project.result(c) for c in calls]),
        ]
        second = prepare(history + pair)
        b = inputs(second)
        if mode == "first":
            first_kv, first_reads, reference_ids = states, reply.token_ids, b
        if mode == "after_other":
            warm_kv = states
        if first_reads != reply.token_ids or b != reference_ids:
            raise RuntimeError("The second input is not controlled")
        prefix_diff = differences(first_kv, states, 0, split)
        suffix_diff = differences(first_kv, states, split, len(a) - 1)
        if mode == "fresh_split" and differences(warm_kv, states, 0, len(a) - 1):
            raise RuntimeError("Manually recomputed prefix path diverged")
        if mode in ("fresh_whole", "cold_second"):
            engine.reset()
            if mode == "fresh_whole":
                seed(engine, b, len(a) - 1, turn.scope)
        guard()
        answer = engine.run(second, keep_tokens=True)
        if mode == "first":
            reference_reply = answer.token_ids
        if mode == "after_other":
            warm_reply = answer.token_ids
        same = answer.token_ids == reference_reply
        row = dict(
            aligned=plan.aligned_prefill,
            step=plan.prefill,
            mode=mode,
            first_input=len(a),
            first_used=reply.stats["reused"],
            first_out=len(first_reads),
            input=len(b),
            reused=answer.stats["reused"],
            output=answer.stats["output"],
            tensors=len(states),
            prefix_diffs=prefix_diff,
            suffix_diffs=suffix_diff,
            same_prompt=True,
            common_output=common(reference_reply, answer.token_ids),
            same_tokens=same,
            action=status(answer),
        )
        print(json.dumps(row), flush=True)
        if plan.aligned_prefill and (prefix_diff or suffix_diff or not same):
            raise RuntimeError("Aligned run failed to reproduce this prompt")
        if mode == "fresh_whole" and not same:
            raise RuntimeError("First prefill reconstruction mismatch")
        if mode == "fresh_split" and answer.token_ids != warm_reply:
            raise RuntimeError("Split reconstruction mismatch")


def sweep(engine, directory, guard):
    """Use the same device, weights, step and precision for each comparison."""
    import mlx.core as mx

    spec, plan, backend = engine.spec, engine.policy, engine.backend
    step = plan.prefill

    def task(count, change=None, scope="release"):
        log = "\n".join(f"package_{i}: {'failed' if i == change else 'built'}" for i in range(count))
        return parse(
            CHAT,
            dict(
                messages=[dict(role="user", content=f"Reply with OK only.\n{log}")],
                temperature=0,
                seed=919,
                max_tokens=12,
            ),
            spec,
            plan,
            scope=scope,
        )

    def run(turn, update=lambda **_: None):
        guard()
        return engine.run(turn, update, keep_tokens=True)

    target = task(315)
    parent, edit = task(148), task(315, 270)
    engine.reset()
    cold = run(target)
    n = cold.stats["input"] - 1
    assert n > 2048 and n % step and cold.token_ids and cold.stats["reused"] == 0
    ref = values(backend.state, n)
    mx.eval(ref)

    def compare(label, turn=target, *, exact=False, isolated=False):
        result = run(turn)
        stats = result.stats
        reused = stats["reused"]
        assert stats["input"] == n + 1
        if isolated:
            assert reused == 0 and not stats.get("disk_hits")
        elif exact:
            assert reused == n
        else:
            assert 0 < reused < n and reused % step == 0
        diffs = differences(ref, values(backend.state, n), 0, n)
        same = result.token_ids == cold.token_ids
        row = dict(
            mode=label,
            bits=plan.kv_bits,
            step=step,
            positions=n,
            reused=reused,
            tensors=len(ref),
            diffs=diffs,
            same_tokens=same,
            output=len(result.token_ids),
            replay=stats["aligned_replay"],
            hot=stats.get("hot_hit", 0),
            disk=stats.get("disk_hits", 0),
            parts=stats.get("disk_parts", 0),
        )
        print(json.dumps(row), flush=True)
        assert same and not diffs, label
        return row

    compare("retry", exact=True)
    run(task(12))
    assert compare("branch", exact=True)["hot"]
    compare("different_scope", task(315, scope="separate"), isolated=True)
    engine.reset()
    run(parent)
    compare("extend")
    engine.reset()
    run(edit)
    compare("edited")
    engine.reset()
    run(task(318))
    compare("shorten")

    for phase in ("prefill", "decode"):
        engine.reset()

        def abort(*, where=phase, **event):
            if event.get("phase") == where and event.get("prefill_done", event.get("output", 0)):
                raise ConnectionAbortedError

        try:
            run(target, abort)
        except ConnectionAbortedError:
            held = engine.retained_input
        else:
            raise AssertionError("Missed cancellation")
        assert 0 < held <= n
        assert compare("resume_" + phase, exact=phase == "decode")["reused"] == held

    identity = f"aligned-{plan.kv_bits}-{step}"
    with patch.dict(os.environ, ATELIER_HOME=directory):
        engine.reset()
        backend.disk = Snapshots(identity, 768, interval=512)
        run(parent)
        assert compare("write_child")["disk"] == 0
        engine.reset()
        backend.disk = Snapshots(identity, 768, interval=512)
        disk = compare("restore")
        assert disk["disk"] == n // step * step and disk["parts"] == 2
        engine.reset()
        compare("disk_isolation", task(315, scope="other"), isolated=True)
        backend.disk = None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", nargs="?", default="qwen4")
    parser.add_argument(
        "--aligned",
        type=int,
        choices=(128, 256, 512),
        help="Use chunk-aligned replay with this prefill step",
    )
    parser.add_argument("--sweep", action="store_true", help="Check cold equivalence across cache paths")
    parser.add_argument("--kv-bits", choices=(4, 8, 16), type=int, default=16)
    args = parser.parse_args()
    if args.sweep and not args.aligned:
        parser.error("--sweep requires --aligned")
    if not args.sweep and args.kv_bits != 16:
        parser.error("--kv-bits requires --sweep")
    spec, hw = resolve(args.model), Hardware.detect()
    require_runtime(spec, hw)
    if spec.vision or spec.bits != 4:
        raise ValueError("Use local 4-bit Qwen3 text weights")
    plan = replace(
        policy(spec, hw, 4096, 768, prefill=args.aligned or 512, hot_mib=512 if args.sweep else 0),
        compact_tools=True,
        aligned_prefill=bool(args.aligned),
        kv_bits=args.kv_bits,
        resume_input=args.sweep,
    )
    base = sample()

    def guard():
        now = sample()
        if now.get("pressure") != 1 or now.get("swap_mib") != base.get("swap_mib"):
            raise RuntimeError("Unstable memory during control")

    with (
        device_lock(),
        loaded_engine(spec, plan, Engine) as engine,
        timing_window() as system,
        tempfile.TemporaryDirectory() as d,
    ):
        if args.sweep:
            sweep(engine, d, guard)
        else:
            exercise(engine, Release(Path(d)), guard)
        guard()
    print(json.dumps(system))


if __name__ == "__main__":
    main()
