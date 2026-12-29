"""Low-memory diagnostic of short paths through a full Qwen hybrid.

Process all positions of each probe in four-layer groups. The original
prefill token order, single-token suffix forwards, layer order and hidden
dtype stay fixed. No weights are edited, no draft model or service runs.
Only the teacher-forced next-token decisions through the first disagreement
test the greedy path. --free-log instead decodes two answers without a
candidate, reopening weights for each token. Never time this as serving.
Use --shapes for a matched comparison of alternative prefill partitions.
Each partition starts from an empty state with the same IDs and precision.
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
    from .measure_receipts import CASES, render
    from .symbol_cases import LOCATIONS, SETTINGS
else:
    from measure_precision import edits, retention
    from measure_receipts import CASES, render
    from symbol_cases import LOCATIONS, SETTINGS


@dataclass(frozen=True)
class Trial:
    case: str
    prompt: list
    target: list
    excerpts: int
    bits: int = 16
    group: int = 64
    shape: str = "plain"
    forks: tuple[int, ...] = ()
    step: int = 512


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


def receipts(spec, hw, batch, *, symbols=False, trim=False, locations=False):
    """Fixed candidates for two sets of four pairs, using native KV."""
    from mlx_lm.utils import load_tokenizer

    tok = load_tokenizer(spec.path)
    small = replace(policy(spec, hw, 4096, 512, block=1), compact_tools=True)
    full = policy(spec, hw, 16384, 512, block=1)
    trials = []
    cases = SETTINGS if symbols else CASES
    arms = ("base", "symbols") if symbols else ("first", "selected")
    if trim:
        cases, arms = SETTINGS, ("symbols", "trim")
    if locations:
        cases, arms = LOCATIONS, ("base", "symbols")
    for case in cases[batch * 4 : batch * 4 + 4]:
        target = tok.encode(case.exact, add_special_tokens=False) + [int(tok.eos_token_id)]
        for arm in arms:
            turn, row = render(case, spec, small, full, tok, arm, logs=14 if trim else 8)
            ids = qwen_tokens(tok, turn.messages, turn.tools, turn.mode)
            if len(ids) != row["input"] or row["cuts"] < 2:
                raise ValueError("Mismatched tool window")
            if trim and bool(row["trimmed"]) != (arm == "trim"):
                raise ValueError("Second-stage trim did not activate as expected")
            trials.append(Trial(f"{case.name}/{arm}", ids, target, row["excerpts"]))
    if len(trials) != 8 or sum(len(t.prompt) + len(t.target) for t in trials) > 36000:
        raise ValueError("Unexpected number of probes or combined positions")
    return trials


def spans(trial):
    prefix = len(trial.prompt) - 1
    if trial.shape not in ("plain", "tail", "fork", "small"):
        raise ValueError("Unexpected prefill shape")
    # The hybrid backend normally leaves 128 input tokens to the generator.
    # Capture the first 127 of those, independently of the final query token.
    # An optional edit checkpoint can split this section. No cache is shared
    # between these controls, so differences here cannot come from stale KV.
    end = prefix if trial.shape == "plain" else max(0, prefix - 127)
    step = 256 if trial.shape == "small" else trial.step
    pos = 0
    for limit in (*trial.forks, end):
        if limit < pos or (trial.forks and limit == pos):
            raise ValueError("Forks must be strictly inside the prefill, in order")
        for i in range(pos, limit, step):
            yield i, min(i + step, limit)
        pos = limit
    if trial.shape == "fork":
        if prefix - end < 75:
            raise ValueError("Short input for the last-chunk split")
        yield end, prefix - 11
        end = prefix - 11
    if end < prefix:
        yield end, prefix
    for i in range(prefix, prefix + len(trial.target)):
        yield i, i + 1


def forward(lm, x, z, trial, check, *, sliced, state=None, resume=0, checkpoint=None):
    import mlx.core as mx

    if state is None:
        state = attention_format(lm.make_cache(), trial.bits, trial.group)
    offset = state_position(state) - resume
    if resume and (offset or not 0 < resume < len(trial.prompt)):
        raise ValueError("Resume offset must match the restored state and leave a query")
    xyz = mx.broadcast_to(
        mx.arange(offset, offset + x.shape[1], dtype=mx.int32)[None, None, :], (3, 1, x.shape[1])
    )
    outputs = []
    for start, end in spans(trial):
        if end <= resume:
            continue
        if start < resume:
            raise ValueError("Restored prefix must end on a control partition")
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
        if state_position(state) != offset + end:
            raise ValueError("Unexpected cache offset in layer diagnostic")
        if checkpoint:
            checkpoint(end, state)
        outputs.append(value)
    join = mx.concatenate(outputs, axis=1)
    mx.eval(join)
    return join


def walk(lm, trials, check, *, verify=8, report=None, caches=None, audit=None):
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
    if caches is not None:
        if audit:
            raise ValueError("A layer audit manages its own caches")
        if len(caches) != len(trials) or any(len(c) != depth for c in caches):
            raise ValueError("Mismatched per-trial state")
        if verify and any(state_position(c) != 0 for c in caches):
            raise ValueError("Initial control requires an empty state")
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
        if audit:
            hidden = audit(lm, end, inputs, hidden, trials, check)
        else:
            for i, q in enumerate(trials):
                live = caches[i][end - 4 : end] if caches is not None else None
                hidden[i] = forward(lm, inputs[i], hidden[i], q, check, sliced=True, state=live)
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


def greedy(make, trials, check, *, stops, limit, report=None):
    """Independent low-memory cross-check. Reload the decoder per step.

    No candidate token reaches the forward pass. Keep all layers' evaluated
    KV and recurrent buffers. Reopen only immutable weights. I/O deliberately
    trades throughput for a small live allocation. Only for very short probes.
    """
    import mlx.core as mx

    tokens = [[] for _ in trials]
    caches = {}
    for step in range(limit):
        check()
        active = [i for i, seq in enumerate(tokens) if not seq or seq[-1] not in stops]
        if not active:
            break
        lm = make()
        items = []
        for i in active:
            q = trials[i]
            if not step:
                caches[i] = attention_format(lm.make_cache(), q.bits, q.group)
            elif state_position(caches[i]) != len(q.prompt) + step - 1:
                raise ValueError("Inconsistent greedy state")
            # The zero indicates one next-token prediction. walk uses only
            # target[:-1], so this sends exactly the prompt or one new token.
            items.append(replace(q, prompt=tokens[i][-1:] if step else q.prompt, target=[0]))
        outputs = walk(lm, items, check, verify=0 if step else 8, caches=[caches[i] for i in active])
        project = lm.model.embed_tokens.as_linear if lm.args.tie_word_embeddings else lm.lm_head
        for i, hidden in zip(active, outputs, strict=True):
            choice = mx.argmax(project(hidden).astype(mx.float32)).item()
            tokens[i].append(choice)
            if choice in stops:
                del caches[i]
        del project, lm, outputs, hidden
        mx.clear_cache()
        if report:
            report(step + 1)
    return tokens


def probe(lm, trials, outputs, check):
    import mlx.core as mx

    project = lm.model.embed_tokens.as_linear if lm.args.tie_word_embeddings else lm.lm_head
    references = {}
    for t, z in zip(trials, outputs, strict=True):
        logits = []
        choices = []
        exact = 0
        for i, token in enumerate(t.target):
            check()
            v = project(z[:, i : i + 1]).astype(mx.float32).reshape(-1)
            pick = mx.argmax(v)
            nll = mx.logsumexp(v) - v[token]
            mx.eval(pick, nll)
            choices.append(pick.item())
            if exact == i and choices[-1] == token:
                exact += 1
            logits.append(nll.item())
        comparison = {}
        if t.shape != "plain":
            key = (t.case, t.bits, t.group)
            if t.shape == "tail":
                references[key] = z, choices
            ref, base = references[key]
            same = mx.array_equal(z, ref)
            drift = mx.max(mx.abs(z.astype(mx.float32) - ref.astype(mx.float32)))
            mx.eval(same, drift)
            comparison = dict(
                partition=t.shape,
                prefill_chunks=sum(1 for _ in spans(t)) - len(t.target),
                same_hidden=bool(same.item()),
                max_hidden_delta=round(drift.item(), 6),
                pick_diffs=sum(a != b for a, b in zip(base, choices, strict=True)),
            )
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
            **comparison,
        )


def score_free(trial, tokens, tok):
    name, arm = trial.case.split("/")
    expected = next(c.exact for c in (*CASES, *LOCATIONS) if c.name == name)
    ended = bool(tokens) and tokens[-1] == int(tok.eos_token_id)
    reply = tok.decode(tokens[:-1] if ended else tokens)
    result = dict(
        case=name,
        arm=arm,
        input=len(trial.prompt),
        output=len(tokens),
        eos=ended,
        token_match=tokens == trial.target,
        exact=ended and reply.strip() == expected,
    )
    if name in {c.name for c in LOCATIONS}:
        return result
    target, status = expected.split("/")
    return dict(
        **result,
        folded=ended and reply.strip().casefold() == expected.casefold(),
        contains_target=target in reply.upper(),
        contains_status=status in reply.upper(),
    )


def run(
    model,
    cases,
    formats,
    indent=False,
    receipt_batch=None,
    free_log=None,
    shapes=False,
    symbol_batch=None,
    trim_batch=None,
    locations=False,
):
    import mlx.core as mx
    from mlx_vlm.utils import load_model

    spec, hw = resolve(model), Hardware.detect()
    require_runtime(spec, hw)
    if not spec.vision:
        raise ValueError("Requires the local hybrid checkpoint")
    with device_lock():
        if free_log is not None:
            from mlx_lm.utils import load_tokenizer

            tok = load_tokenizer(spec.path)
            numbered = free_log in {c.name for c in LOCATIONS}
            caseset = LOCATIONS if numbered else CASES
            batch = [c.name for c in caseset].index(free_log) // 4
            cohort = receipts(spec, hw, batch, locations=numbered)
            trials = [t for t in cohort if t.case.startswith(free_log + "/")]
            if len(trials) != 2:
                raise ValueError("Expected both log arms")
        elif receipt_batch is not None:
            trials = receipts(spec, hw, receipt_batch)
        elif symbol_batch is not None:
            trials = receipts(spec, hw, symbol_batch, symbols=True)
        elif trim_batch is not None:
            trials = receipts(spec, hw, trim_batch, trim=True)
        elif locations:
            trials = receipts(spec, hw, 0, locations=True)
        else:
            trials = prepare(spec, hw, cases, formats, indent)
            if shapes:
                trials = [replace(t, shape=s) for t in trials for s in ("tail", "fork", "small")]
                if len(trials) > 20 or sum(len(t.prompt) + len(t.target) for t in trials) > 36000:
                    raise ValueError("Reduce --cases or --formats for shape controls")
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

        def report(index):
            check()
            print(
                json.dumps(
                    dict(
                        **({"steps": index} if free_log else {"layers": index}),
                        active_mib=mx.get_active_memory() // MIB,
                        peak_mib=mx.get_peak_memory() // MIB,
                        elapsed=round(time.monotonic() - start, 3),
                    )
                ),
                flush=True,
            )

        def make():
            nonlocal depth
            lm = load_model(spec.path, lazy=True).language_model
            depth = len(lm.layers)
            return lm

        depth = 0
        if free_log is not None:
            tokens = greedy(make, trials, check, stops={int(tok.eos_token_id)}, limit=10, report=report)
            for trial, seq in zip(trials, tokens, strict=True):
                print(json.dumps(score_free(trial, seq, tok)), flush=True)
        else:
            lm = make()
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
    source = p.add_mutually_exclusive_group()
    source.add_argument(
        "--locations", action="store_true", help="Verify the four numbered-file controls"
    )
    source.add_argument(
        "--shapes",
        action="store_true",
        help="Compare fresh 512 + 127, a late edit split, and 256 + 127 partitions",
    )
    source.add_argument(
        "--receipt-batch", type=int, choices=(0, 1), help="Check one native-KV log cohort"
    )
    source.add_argument(
        "--symbol-batch", type=int, choices=(0, 1), help="Check one cohort of paired name probes"
    )
    source.add_argument(
        "--trim-batch", type=int, choices=(0, 1), help="Check one cohort after 14 build logs"
    )
    source.add_argument(
        "--free-log",
        choices=[c.name for c in (*CASES, *LOCATIONS)],
        help="Decode one log or file-line pair, max 10 tokens. Reads the checkpoint once per step.",
    )
    p.add_argument("--indent", action="store_true", help="Test a replacement including leading spaces")
    p.add_argument(
        "--cases",
        nargs="+",
        choices=[q.case for q in (*retention(), *edits())],
    )
    p.add_argument(
        "--formats",
        nargs="+",
        choices=("16g64", "8g64", "8g32", "4g64", "4g32"),
    )
    a = p.parse_args()
    if (
        any(v is not None for v in (a.receipt_batch, a.symbol_batch, a.trim_batch))
        or a.free_log
        or a.locations
    ) and (a.cases or a.formats or a.indent):
        p.error("Use batch or free-log checks on their own")
    run(
        a.model,
        a.cases or ["retention-1", "edit-1"],
        [
            tuple(map(int, v.split("g")))
            for v in a.formats or (("16g64",) if a.shapes else ("16g64", "8g64", "4g64", "4g32"))
        ],
        a.indent,
        a.receipt_batch,
        a.free_log,
        a.shapes,
        a.symbol_batch,
        a.trim_batch,
        a.locations,
    )
