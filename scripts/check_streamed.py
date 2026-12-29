"""Low-memory diagnostic of fixed *candidate* paths through a full Qwen hybrid.

Process all positions of each probe in four-layer groups. The original
prefill token order, single-token suffix forwards, layer order and hidden
dtype stay fixed. No weights are edited, no draft model or service runs.
Only the teacher-forced next-token decisions through the first disagreement
test the greedy path. Never report task accuracy or serving throughput here.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, replace

from atelier_mlx.cache import attention_format, state_position
from atelier_mlx.config import MIB, Hardware, policy, require_runtime, resolve
from atelier_mlx.context import ToolWindows
from atelier_mlx.memory import read_vm
from atelier_mlx.protocol import MESSAGE, extract, parse, qwen_tokens
from atelier_mlx.telemetry import device_lock

if __package__:
    from .measure_precision import edits, retention
else:
    from measure_precision import edits, retention


@dataclass(frozen=True)
class Trial:
    case: str
    prompt: list
    target: list
    excerpts: int
    bits: int = 16
    group: int = 64


def candidate(q, indent=False):
    if not q.source:
        return q.expected
    # A single fixed valid XML action. Other valid replacements exist.
    edits = [
        (a, b) for a, b in zip(q.source.splitlines(), q.expected.splitlines(), strict=True) if a != b
    ]
    [(before, after)] = edits
    if not indent:
        before, after = before.strip(), after.strip()
    return (
        "<tool_call>\n<function=edit_file>\n<parameter=old>\n"
        + before
        + "\n</parameter>\n<parameter=new>\n"
        + after
        + "\n</parameter>\n</function>\n</tool_call>"
    )


def prepare(spec, hw, cases, formats, indent=False):
    from mlx_lm.utils import load_tokenizer

    tok = load_tokenizer(spec.path)
    plan = replace(policy(spec, hw, 4096, 512, block=1, prefill=512), compact_tools=True)
    trials = []
    windows = ToolWindows()
    for q in (*retention(), *edits()):
        if q.source and q.case not in cases:
            continue
        t = parse(
            MESSAGE,
            dict(model=spec.alias, **q.body, temperature=0, top_p=1),
            spec,
            plan,
            scope=q.case if q.source else "retention",
        )

        def encode(messages, turn=t):
            return qwen_tokens(tok, messages, turn.tools, turn.mode)

        ids, metrics, cut = windows.plan(t, plan, encode)
        if cut:
            windows.commit(t.scope, cut)
        if q.case not in cases:
            continue
        text = candidate(q, indent)
        if not q.score(extract(text, t.tools))["exact"]:
            raise ValueError("Candidate does not satisfy the original task")
        target = tok.encode(text, add_special_tokens=False) + [int(tok.eos_token_id)]
        plan.check(len(ids), len(target))
        for bits, group in formats:
            trials.append(Trial(q.case, ids, target, metrics.get("excerpts", 0), bits, group))
    if not trials or sum(len(x.prompt) + len(x.target) for x in trials) > 36000 or len(trials) > 20:
        raise ValueError("Select a smaller set of probes, at most 36,000 combined positions in 20 paths")
    return trials


def spans(trial):
    prefix = len(trial.prompt) - 1
    for i in range(0, prefix, 512):
        yield i, min(i + 512, prefix)
    for i in range(prefix, prefix + len(trial.target)):
        yield i, i + 1


def forward(lm, x, z, trial, check, *, sliced):
    import mlx.core as mx

    state = attention_format(lm.make_cache(), trial.bits, trial.group)
    xyz = mx.broadcast_to(mx.arange(x.shape[1], dtype=mx.int32)[None, None, :], (3, 1, x.shape[1]))
    outputs = []
    for start, end in spans(trial):
        check()
        captured = []
        hidden = lm.model(
            x[:, start:end],
            inputs_embeds=z[:, start:end] if sliced else None,
            position_ids=xyz[:, :, start:end],
            cache=state,
            capture_layer_ids=[len(lm.layers) - 1] if sliced else None,
            hidden_sink=captured if sliced else None,
        )
        value = captured[0] if sliced else hidden
        mx.eval(value, [layer.state for layer in state])
        if state_position(state) != end:
            raise ValueError("Unexpected cache offset in layer diagnostic")
        outputs.append(value)
    join = mx.concatenate(outputs, axis=1)
    mx.eval(join)
    return join


def walk(lm, trials, check, *, verify=8, report=None):
    """Consume this private lazy model and release each group on its last use."""
    import mlx.core as mx

    remaining = list(reversed(lm.layers))
    depth = len(remaining)
    if (
        depth % 4
        or verify not in range(0, depth + 1, 4)
        or any(layer.is_linear != bool((i + 1) % 4) for i, layer in enumerate(lm.layers))
    ):
        raise ValueError("Expected repeating Qwen3.5 groups of three GDN and one attention layer")
    inputs = [mx.array([q.prompt + q.target[:-1]]) for q in trials]
    hidden = [lm.model.embed_tokens(x) for x in inputs]
    mx.eval(hidden)
    references = {}
    if verify:
        lm.model.layers = lm.layers[:verify]
        for i, q in enumerate(trials):
            if (q.bits, q.group) not in references:
                references[q.bits, q.group] = (i, forward(lm, inputs[i], None, q, check, sliced=False))
    for end in range(4, depth + 1, 4):
        lm.model.layers = [remaining.pop() for _ in range(4)]
        for i, q in enumerate(trials):
            hidden[i] = forward(lm, inputs[i], hidden[i], q, check, sliced=True)
        if end == verify:
            for i, ref in references.values():
                if not mx.array_equal(lm.model.norm(hidden[i]), ref).item():
                    raise ValueError("Sliced and unsliced forward disagree")
            references.clear()
        # Drop references to already evaluated blocks before forcing the next group.
        lm.model.layers = []
        mx.clear_cache()
        if report:
            report(end)
    return [lm.model.norm(z[:, len(t.prompt) - 1 :]) for z, t in zip(hidden, trials, strict=True)]


def probe(lm, trials, outputs, check):
    import mlx.core as mx

    project = lm.model.embed_tokens.as_linear if lm.args.tie_word_embeddings else lm.lm_head
    for t, z in zip(trials, outputs, strict=True):
        logits = []
        exact = 0
        for i, token in enumerate(t.target):
            check()
            v = project(z[:, i : i + 1]).astype(mx.float32).reshape(-1)
            pick = mx.argmax(v)
            nll = mx.logsumexp(v) - v[token]
            mx.eval(pick, nll)
            if exact == i and pick.item() == token:
                exact += 1
            logits.append(nll.item())
        yield dict(
            case=t.case,
            bits=t.bits,
            group=t.group,
            input=len(t.prompt),
            excerpts=t.excerpts,
            candidate=len(t.target),
            greedy_prefix=exact,
            verified=exact == len(t.target),
            nll=round(sum(logits) / len(logits), 6),
        )


def run(model, cases, formats, indent=False):
    import mlx.core as mx
    from mlx_vlm.utils import load_model

    spec, hw = resolve(model), Hardware.detect()
    require_runtime(spec, hw)
    if not spec.vision:
        raise ValueError("Requires the local hybrid checkpoint")
    with device_lock():
        trials = prepare(spec, hw, cases, formats, indent)
        before = read_vm()
        if not before or before.pressure != 1 or before.reclaimable < 8192:
            raise RuntimeError("Require normal pressure and at least 8 GiB of free + file-backed memory")
        start = time.monotonic()
        mx.set_memory_limit(4608 * MIB)
        mx.set_cache_limit(128 * MIB)
        mx.reset_peak_memory()

        def check():
            v = read_vm()
            if (
                not v
                or v.pressure != 1
                or v.swapped - before.swapped > 64
                or v.reclaimable < 3072
                or mx.get_active_memory() > 4096 * MIB
            ):
                raise RuntimeError("Memory guard interrupted layer diagnostic")

        def report(depth):
            check()
            print(
                json.dumps(
                    dict(
                        layers=depth,
                        active_mib=mx.get_active_memory() // MIB,
                        peak_mib=mx.get_peak_memory() // MIB,
                        elapsed=round(time.monotonic() - start, 3),
                    )
                ),
                flush=True,
            )

        lm = load_model(spec.path, lazy=True).language_model
        depth = len(lm.layers)
        outputs = walk(lm, trials, check, report=report)
        for r in probe(lm, trials, outputs, check):
            print(json.dumps(dict(r, indent=indent), allow_nan=False), flush=True)
        check()
        print(
            json.dumps(
                dict(
                    depth=depth,
                    prefix_control=8,
                    paths=len(trials),
                    peak_mib=mx.get_peak_memory() // MIB,
                    elapsed=round(time.monotonic() - start, 3),
                    swap_mib=read_vm().swapped - before.swapped,
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("--indent", action="store_true", help="Test a replacement including leading spaces")
    p.add_argument(
        "--cases",
        nargs="+",
        choices=[q.case for q in (*retention(), *edits())],
        default=["retention-1", "edit-1"],
    )
    p.add_argument(
        "--formats",
        nargs="+",
        choices=("16g64", "8g64", "8g32", "4g64", "4g32"),
        default=("16g64", "8g64", "4g64", "4g32"),
    )
    a = p.parse_args()
    run(a.model, a.cases, [tuple(map(int, v.split("g"))) for v in a.formats], a.indent)
