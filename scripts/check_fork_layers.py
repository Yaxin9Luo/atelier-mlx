"""Exercise three SSD restores at every layer of a real local hybrid.

Four layers at a time, with exactly matched prefill partitions. A growing
history first replaces a tool result, then shortens an earlier excerpt.
Replay the old leaf too. Compare every hidden position and all valid KV
and recurrent tensors. This checks correctness, not serving performance.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import replace
from tempfile import TemporaryDirectory
from unittest.mock import patch

from atelier_mlx.cache import Checkpoints, attention_format, common, state_position
from atelier_mlx.config import MIB, Hardware, policy, require_runtime, resolve
from atelier_mlx.context import ToolWindows
from atelier_mlx.memory import read_vm
from atelier_mlx.protocol import MESSAGE, parse, qwen_tokens
from atelier_mlx.snapshots import Snapshots, pack
from atelier_mlx.telemetry import device_lock

if __package__:
    from .check_standby import log_request
    from .check_streamed import Trial, forward, probe, walk
    from .symbol_cases import SETTINGS
else:
    from check_standby import log_request
    from check_streamed import Trial, forward, probe, walk
    from symbol_cases import SETTINGS


def prepare(spec, hw, bits):
    from mlx_lm.utils import load_tokenizer

    tok = load_tokenizer(spec.path)
    plan = replace(
        policy(spec, hw, 4096, 512, block=1),
        compact_tools=True,
        keep_symbols=True,
        trim_excerpts=True,
    )
    w = ToolWindows()
    setting = SETTINGS[0]
    target = tok.encode(setting.exact, add_special_tokens=False) + [int(tok.eos_token_id)]
    trials = []
    for k in (14, 15, 16):
        turn = parse(MESSAGE, log_request(spec.alias, k, setting), spec, plan, scope="project")
        ids, stats, cut = w.plan(
            turn, plan, lambda msgs, t=turn: qwen_tokens(tok, msgs, t.tools, t.mode), anchor=True
        )
        if not cut or not stats["trimmed_excerpts"]:
            raise ValueError("Expected second-stage compaction")
        w.commit(turn.scope, cut)
        plan.check(len(ids), len(target))
        if not trials:
            root, tool = stats["trim_anchor"], stats["tool_anchor"]
        trials.append(
            Trial(str(k), ids, target, stats["excerpts"], bits, shape="tail", forks=(root, tool))
        )
    a, b, c = (t.prompt for t in trials)
    if not (512 <= root < tool <= len(a) - 640 and common(a, b) == tool and common(a, c) == root):
        raise ValueError("Could not isolate the two planned forks")
    return trials


def audit(lm, end, inputs, hidden, trials, check):
    import mlx.core as mx

    source = trials[0]
    root, tool = source.forks
    leaf = len(source.prompt) - 128
    scope = "project"

    def empty():
        return attention_format(lm.make_cache(), source.bits, source.group)

    def reopen():
        return Snapshots(f"stage-{end}-{source.bits}", 128, interval=512)

    def equal(a, b):
        if a.shape != b.shape or a.dtype != b.dtype or not mx.array_equal(a, b).item():
            raise ValueError(f"Cold and restored tensors disagree at group ending in layer {end}")

    with TemporaryDirectory() as tmp, patch.dict(os.environ, ATELIER_HOME=tmp):
        write = reopen()
        stats = {}

        def checkpoint(pos, state):
            if pos in (root, tool):
                write.write_root(
                    scope, source.prompt, pos, leaf, state, stats, following=2 if pos == root else 1
                )
            elif pos == leaf:
                write.write(scope, source.prompt, [], pos, state, stats)

        state = empty()
        full = forward(
            lm, inputs[0], hidden[0], source, check, sliced=True, state=state, checkpoint=checkpoint
        )
        expected = dict(
            disk_trim_saved=root, disk_root_saved=tool, disk_base=tool, disk_rows=leaf - tool
        )
        if any(stats.get(k) != v for k, v in expected.items()):
            raise ValueError("Expected two forks and one continuation")
        result = []
        tensors = rollback = 0
        bank = Checkpoints(lm)
        for i, (trial, n) in enumerate(zip(trials, (leaf, tool, root), strict=True)):
            check()
            if i:
                state = empty()
                cold = forward(lm, inputs[i], hidden[i], trial, check, sliced=True, state=state)
            else:
                cold = full
            stats = {}
            loaded = reopen().load(
                scope,
                trial.prompt,
                [],
                empty,
                stats,
                root=root,
                tool=tool,
                retained=bank.marks if not i else None,
            )
            if not loaded or loaded[0] != n or stats["disk_parts"] != 3 - i:
                raise ValueError(f"Incorrect SSD boundary at layer {end}")
            if not i:
                if set(bank.marks) != {tool, root}:
                    raise ValueError("Exact retry lost a requested ancestor")
                bank.state = loaded[1]
            else:
                # The previous request ran to completion. Move that live
                # stack back, then check it against a fresh disk-only read
                # before computing any suffix on the restored RAM branch.
                bank.rewind(n)
                reference = pack(loaded[1], n)
                live = pack(bank.state, n)
                if live.keys() != reference.keys():
                    raise ValueError("Incompatible live cache at rollback")
                for name, value in live.items():
                    equal(value, reference[name])
                    rollback += 1
                del reference, live, value
            restored = bank.state
            suffix = forward(
                lm, inputs[i], hidden[i], trial, check, sliced=True, state=restored, resume=n
            )
            joined = mx.concatenate([full[:, :n], suffix], axis=1)
            equal(joined, cold)
            length = len(trial.prompt) + len(trial.target) - 1
            if any(state_position(s) != length for s in (state, restored)):
                raise ValueError("Wrong cursor after restoring a fork")
            left, right = pack(state, length), pack(restored, length)
            if left.keys() != right.keys():
                raise ValueError("Cache layouts disagree")
            for key, value in left.items():
                equal(value, right[key])
                tensors += 1
            result.append(joined)
            del left, right, value, loaded, restored
        print(
            json.dumps(
                dict(
                    layers=end, tensors=tensors, rollback=rollback, peak_mib=mx.get_peak_memory() // MIB
                )
            ),
            flush=True,
        )
        return result


def run(alias, bits):
    import mlx.core as mx
    from mlx_vlm.utils import load_model

    spec, hw = resolve(alias), Hardware.detect()
    require_runtime(spec, hw)
    if not spec.vision:
        raise ValueError("This test requires the hybrid model")
    with device_lock():
        trials = prepare(spec, hw, bits)
        before = read_vm()
        if not before or before.pressure != 1 or before.reclaimable < 8192:
            raise RuntimeError("Require normal pressure and 8 GiB of available memory")
        mx.set_cache_limit(128 * MIB)
        mx.set_memory_limit(4608 * MIB)
        mx.reset_peak_memory()

        def check():
            vm = read_vm()
            if (
                not vm
                or vm.pressure != 1
                or vm.reclaimable < 3072
                or vm.swapped - before.swapped > 64
                or mx.get_active_memory() > 4096 * MIB
            ):
                raise RuntimeError("Memory guard interrupted fork check")

        check()
        lm = load_model(spec.path, lazy=True).language_model
        depth = len(lm.layers)
        outputs = walk(lm, trials, check, audit=audit)
        answers = [r["verified"] for r in probe(lm, trials, outputs, check)]
        check()
        print(
            json.dumps(
                dict(
                    bits=bits,
                    depth=depth,
                    paths=len(trials),
                    input=[len(t.prompt) for t in trials],
                    restored=[len(trials[0].prompt) - 128, *reversed(trials[0].forks)],
                    target_matches=sum(answers),
                    peak_mib=mx.get_peak_memory() // MIB,
                    swap_mib=read_vm().swapped - before.swapped,
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("--bits", type=int, choices=(16, 8, 4), default=16)
    a = p.parse_args()
    run(a.model, a.bits)
