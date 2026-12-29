"""Check the first real GDN/attention group without loading a whole 27B into Metal.

Compares raw recurrent tensors, all KV rows and a final hidden vector at
matched chunk boundaries. No lm_head, generation, or end-to-end speed claim.
The checkpoint is opened read-only. All test snapshots are temporary.
"""

from __future__ import annotations

import argparse
import json
import os
from tempfile import TemporaryDirectory
from unittest.mock import patch

from atelier_mlx.cache import Checkpoints, attention_format, common, state_position
from atelier_mlx.config import MIB, Hardware, require_runtime, resolve
from atelier_mlx.memory import read_vm
from atelier_mlx.snapshots import Snapshots, pack
from atelier_mlx.telemetry import device_lock

if __package__:
    from .measure_roots import layout
else:
    from measure_roots import layout


def exercise(lm, tasks, bits, check, grouped=False, group=64):
    import mlx.core as mx

    # A new transcript, a rewritten old log, then a handoff and exact retry.
    before, a = tasks[1]
    revised, b = tasks[2]
    after, c = tasks[3]
    root = a["root"]
    fork = a["tool"]
    assert 512 <= root < fork < len(before)
    assert common(before, revised) == fork and common(revised, after) == root
    assert not a["cut"] and b["cut"] and root == b["root"] == c["root"]

    def empty():
        return attention_format(lm.make_cache(), bits, group)

    def run(bank, ids, info, expected, *, disk=None, repeat=None, anchor=root, paired=False):
        use = bank.begin(lm, ids, [], empty)
        state, start = use.cache, use.n
        if start != expected:
            raise AssertionError((start, expected))
        bank.protect(info["tool"], root)
        end = len(ids) - 1
        bank.boundary = end - 127
        # Use the same prefill partition in both arms. Force the old fork
        # in the cold reference even if the future log moves to another slot.
        cuts = sorted({root, fork, info["tool"], bank.boundary, end, end + 1})
        stats = {}
        tail = None
        pos = start
        for limit in cuts:
            while pos < limit:
                check()
                right = min(limit, pos + 512)
                xyz = mx.broadcast_to(mx.arange(pos, right), (3, 1, right - pos))
                hidden = lm.model(mx.array([ids[pos:right]]), cache=state, position_ids=xyz)
                tail = hidden[:, -1:, :]
                mx.eval(tail, [layer.state for layer in state])
                pos = right
                assert state_position(state) == pos
                if pos in cuts:
                    bank._mark(pos)
                if disk and paired and pos == root:
                    disk.write_root("project", ids, pos, end, state, stats, following=2)
                elif disk and pos == anchor:
                    disk.write_root("project", ids, pos, end, state, stats)
                if disk and pos == end:
                    disk.write("project", ids, [], pos, state, stats)
        bank.close([])
        assert tail is not None and bool(mx.all(mx.isfinite(tail)).item())
        # Materialize a copy. Subsequent cache mutations must not change the reference.
        out = {**pack(state, len(ids)), "hidden": tail}
        if repeat is not None:
            if set(out) != set(repeat):
                raise AssertionError("Unexpected tensor names")
            for key in out:
                x, y = out[key], repeat[key]
                if x.dtype != y.dtype or x.shape != y.shape or not mx.array_equal(x, y).item():
                    raise AssertionError(f"Different {bits}-bit tensor at {key}")
            return len(out)
        copied = {k: mx.array(v) for k, v in out.items()}
        mx.eval(list(copied.values()))
        return copied, stats

    refs = [run(Checkpoints(lm), ids, info, 0)[0] for ids, info in tasks[1:4]]
    # Always compute the reference with stock attention. A numerically
    # different kernel can be self-consistent across save and restore.
    if grouped:
        from atelier_mlx.backends.packed import dispatch

        stats = {}
        with dispatch(True, bits, stats):
            replay(lm, bits, tasks, root, fork, refs, run, empty)
        if not stats.get("grouped_calls"):
            raise AssertionError("The hybrid attention hook did not run")
        print(json.dumps(dict(bits=bits, group=group, **stats)), flush=True)
    else:
        replay(lm, bits, tasks, root, fork, refs, run, empty)


def replay(lm, bits, tasks, root, fork, refs, run, empty):
    import mlx.core as mx

    (before, a), (revised, b), (after, c) = tasks[1:4]
    disk = Snapshots(f"layers-{bits}", 256, interval=512)
    bank = Checkpoints(lm)
    _, report = run(bank, before, a, 0, disk=disk)
    assert report["disk_root_saved"] == report["disk_base"] == root
    # A cold reopen restores the leaf and its exact root. Test the two
    # distinct rollbacks in RAM as well, without allowing disk fallback.
    mem = 0
    verified = 0
    for ids, info, expected, reference in (
        (before, a, len(before) - 1, refs[0]),
        (revised, b, fork, refs[1]),
        (after, c, root, refs[2]),
    ):
        verified += run(bank, ids, info, expected, repeat=reference)
        mem = max(mem, bank.bytes())
    bank.clear()
    pins = {}
    stats = {}
    n, bank.state = disk.load("project", before, [], empty, stats, root=root, retained=pins)
    assert n == len(before) - 1 and stats["disk_root_hit"] == root
    bank.ids, bank.prompt_end = before[:n], n
    bank._mark(n)
    bank.marks.update(pins)
    verified += run(bank, before, a, n, repeat=refs[0])
    verified += run(bank, after, c, root, repeat=refs[2])
    # Without a separate schema root, persist the boundary of the next
    # tool rewrite. Reopen with a fresh stack and verify each tensor.
    edit = Snapshots(f"edit-{bits}", 256, interval=512)
    bank.clear()
    _, saved = run(bank, before, a, 0, disk=edit, anchor=fork)
    assert saved["disk_root_saved"] == saved["disk_base"] == fork
    bank.clear()
    n_edit, bank.state = edit.load("project", revised, [], empty, {})
    assert n_edit == fork
    bank.ids, bank.prompt_end = revised[:n_edit], n_edit
    bank._mark(n_edit)
    edit_verified = run(bank, revised, b, n_edit, repeat=refs[1])
    # Exercise a close pair of boundaries inside a single segmented
    # prefill. The two forks are only 75 positions apart in this fixture.
    pair = Snapshots(f"pair-{bits}", 256, interval=512)
    bank.clear()
    _, saved = run(bank, before, a, 0, disk=pair, anchor=fork, paired=True)
    assert saved["disk_trim_saved"] == root and saved["disk_root_saved"] == fork
    pair_verified = 0
    for ids, info, expected, ref, parts in (
        (before, a, n, refs[0], 3),
        (revised, b, fork, refs[1], 2),
        (after, c, root, refs[2], 1),
    ):
        bank.clear()
        stats = {}
        end, bank.state = pair.load("project", ids, [], empty, stats)
        assert end == expected and stats["disk_parts"] == parts
        bank.ids, bank.prompt_end = ids[:end], end
        bank._mark(end)
        pair_verified += run(bank, ids, info, end, repeat=ref)
    print(
        json.dumps(
            dict(
                bits=bits,
                layers=len(lm.layers),
                schema=root,
                log_edit=fork,
                restored=n,
                comparisons=verified,
                tool_comparisons=edit_verified,
                split_comparisons=pair_verified,
                cache_mib=round(mem / MIB, 2),
                peak_mib=round(mx.get_peak_memory() / MIB, 1),
                exact=True,
            )
        ),
        flush=True,
    )


def main(alias, grouped=False, group=64):
    import mlx.core as mx
    from mlx_vlm.utils import load_model

    spec = resolve(alias)
    require_runtime(spec, Hardware.detect())
    if not spec.vision:
        raise ValueError("Expected registered Qwen hybrid weights")
    initial = read_vm()
    if not initial or initial.pressure != 1 or initial.reclaimable < 8192:
        raise RuntimeError("Require normal pressure and memory headroom for layer test")

    def check():
        vm = read_vm()
        if not vm or vm.pressure != 1 or vm.swapped - initial.swapped > 128 or vm.reclaimable < 2048:
            raise RuntimeError("Memory guard tripped")

    with (
        device_lock(),
        TemporaryDirectory() as home,
        patch.dict(os.environ, ATELIER_HOME=home, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1"),
    ):
        tasks = list(layout(spec))
        mx.set_cache_limit(128 * MIB)
        mx.set_memory_limit(3500 * MIB)
        lm = load_model(spec.path, lazy=True).language_model
        # Restrict the temporary in-process evaluation graph before materialization.
        lm.model.layers = lm.layers[:4]
        if [x.is_linear for x in lm.layers] != [True, True, True, False]:
            raise ValueError("Unexpected first block layout")
        mx.eval(lm.model.parameters())
        for bits in (8, 4) if grouped else (16, 8, 4):
            check()
            mx.reset_peak_memory()
            exercise(lm, tasks, bits, check, grouped, group)
            mx.clear_cache()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("--grouped", action="store_true")
    p.add_argument("--kv-group", type=int, choices=(32, 64), default=64)
    args = p.parse_args()
    main(args.model, args.grouped, args.kv_group)
