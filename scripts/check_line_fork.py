"""Verify 27B source-line reuse in four-layer slices, never as a speed test.

Run the ordinary cold citation, a source view followed by a real KV + GDN
rollback and a fresh recomputation with that rollback's chunk boundaries.
Teacher-force short candidates including EOS. An entire matching greedy
prefix verifies the greedy answer. Disagreement ends that guarantee.
No user files, requests, external services or saved tensor state.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace

from atelier_mlx.cache import Checkpoints, common
from atelier_mlx.config import MIB, Hardware, policy, require_runtime, resolve
from atelier_mlx.context import ToolWindows
from atelier_mlx.memory import read_vm
from atelier_mlx.protocol import MESSAGE, parse, qwen_tokens
from atelier_mlx.snapshots import pack
from atelier_mlx.telemetry import device_lock

if __package__:
    from .check_streamed import Trial, forward, probe, walk
    from .measure_follow import LOCATIONS, history
else:
    from check_streamed import Trial, forward, probe, walk
    from measure_follow import LOCATIONS, history


def prepare(spec, hw, case, logs):
    from mlx_lm.utils import load_tokenizer

    tok = load_tokenizer(spec.path)
    plan = replace(
        policy(spec, hw, 4096, 512, block=1),
        compact_tools=True,
        keep_symbols=True,
        cache_edits=True,
        follow_lines=True,
    )
    windows = ToolWindows()
    trials = []
    for ask in (False, True):
        turn = parse(MESSAGE, history(case, ask, logs), spec, plan, scope="line")

        def encode(messages, t=turn):
            return qwen_tokens(tok, messages, t.tools, t.mode)

        ids, info, cut = windows.plan(turn, replace(plan, warm_lines=True), encode, anchor=True)
        if not cut or info.get("recalled_lines" if ask else "warmed_lines") != 1:
            raise ValueError("Expected one sparse middle line")
        if ask and windows.plan(turn, plan, encode)[0] != ids:
            raise ValueError("Warming changed the later question")
        windows.commit(turn.scope, cut)
        tool = info["tool_anchor"]
        first = next(i for i, m in enumerate(turn.messages) if m["role"] != "system")
        root = common(ids, encode(turn.messages[:first] + [dict(role="user", content="")]))
        if root >= 512 or not root < tool < len(ids) - 128:
            raise ValueError("Fixture needs just one tool anchor before the tail")
        target = tok.encode(case.exact if ask else "OK", add_special_tokens=False) + [
            int(tok.eos_token_id)
        ]
        plan.check(len(ids), len(target))
        trials.append(
            Trial(
                "ask" if ask else "warm",
                ids,
                target,
                info["excerpts"],
                shape="tail",
                forks=(tool,),
                step=plan.prefill,
            )
        )
    warm, ask = trials
    leaf = len(warm.prompt) - 128
    shared = common(warm.prompt, ask.prompt)
    if not (
        warm.forks == ask.forks
        and leaf < shared < len(warm.prompt) - 1
        and len(ask.prompt) > len(warm.prompt)
    ):
        raise ValueError("Expected an edited final question with a common tool prefix")
    return warm, ask, replace(ask, case="resume", forks=(*warm.forks, leaf))


def audit(lm, end, inputs, hidden, trials, check, totals):
    import mlx.core as mx

    warm, ask, resume = trials
    tool, leaf = resume.forks
    bank = Checkpoints(lm)
    first = bank.begin(lm, warm.prompt, [], lm.make_cache)
    bank.protect(tool)

    def save(pos, _state):
        if pos in (tool, leaf, len(warm.prompt) - 1):
            bank._mark(pos)

    full = forward(
        lm, inputs[0], hidden[0], warm, check, sliced=True, state=first.cache, checkpoint=save
    )
    bank.boundary = leaf
    bank.ids.extend(warm.target[:-1])
    branch = bank.begin(lm, resume.prompt, [], lm.make_cache)
    if branch.n != leaf or branch.reason != "rewind":
        raise ValueError("Wrong hybrid checkpoint")
    suffix = forward(
        lm, inputs[2], hidden[2], resume, check, sliced=True, state=branch.cache, resume=leaf
    )
    joined = mx.concatenate([full[:, :leaf], suffix], axis=1)
    reference = lm.make_cache()
    expected = forward(lm, inputs[2], hidden[2], resume, check, sliced=True, state=reference)

    def equal(a, b):
        if a.shape != b.shape or a.dtype != b.dtype or not mx.array_equal(a, b).item():
            raise ValueError(f"Hidden or cache disagreement at group {end}")
        totals["tensors"] += 1

    equal(joined, expected)
    length = len(resume.prompt) + len(resume.target) - 1
    left, right = pack(reference, length), pack(branch.cache, length)
    if left.keys() != right.keys():
        raise ValueError("Cache layouts disagree")
    for key, value in left.items():
        equal(value, right[key])
    cold = forward(lm, inputs[1], hidden[1], ask, check, sliced=True)
    return [full, cold, joined]


def run(model, case, logs):
    import mlx.core as mx
    from mlx_vlm.utils import load_model

    spec, hw = resolve(model), Hardware.detect()
    require_runtime(spec, hw)
    if not spec.vision:
        raise ValueError("This diagnostic requires a hybrid model")
    with device_lock():
        trials = prepare(spec, hw, case, logs)
        before = read_vm()
        if not before or before.pressure != 1 or before.reclaimable < 8192:
            raise RuntimeError("Insufficient memory")
        mx.set_cache_limit(128 * MIB)
        mx.set_memory_limit(4608 * MIB)
        mx.reset_peak_memory()

        def check():
            vm = read_vm()
            if (
                not vm
                or vm.pressure != 1
                or vm.swapped > before.swapped
                or vm.reclaimable < 5120
                or mx.get_active_memory() > 4096 * MIB
            ):
                raise RuntimeError("Memory guard interrupted line diagnostic")

        totals = {"tensors": 0}
        lm = load_model(spec.path, lazy=True).language_model
        depth = len(lm.layers)

        def progress(n):
            if n % 16 == 0:
                print(
                    json.dumps(
                        dict(layer=n, checked=totals["tensors"], peak_mib=mx.get_peak_memory() // MIB)
                    ),
                    flush=True,
                )

        outputs = walk(lm, trials, check, report=progress, audit=lambda *args: audit(*args, totals))
        checks = list(probe(lm, trials, outputs, check))
        check()
        warm, ask, resume = trials
        print(
            json.dumps(
                dict(
                    case=case.name,
                    logs=logs,
                    depth=depth,
                    step=warm.step,
                    tool=warm.forks[0],
                    leaf=resume.forks[1],
                    warm=len(warm.prompt),
                    ask=len(ask.prompt),
                    common=common(warm.prompt, ask.prompt),
                    tensors=totals["tensors"],
                    target=len(ask.target),
                    warm_target=len(warm.target),
                    warm_greedy=checks[0]["greedy_prefix"],
                    cold_greedy=checks[1]["greedy_prefix"],
                    resume_greedy=checks[2]["greedy_prefix"],
                    peak_mib=mx.get_peak_memory() // MIB,
                    swap_mib=read_vm().swapped - before.swapped,
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("--case", choices=[x.name for x in LOCATIONS], default=LOCATIONS[0].name)
    p.add_argument("--logs", type=int, choices=(4, 8), default=4)
    a = p.parse_args()
    run(a.model, next(x for x in LOCATIONS if x.name == a.case), a.logs)
