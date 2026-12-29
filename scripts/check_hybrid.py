"""Smoke real MLX kernels on a tiny, randomly initialized hybrid model.

No user weights, network, training or tokenizer download. The token stream
is synthetic. This is an implementation check, not a 27B measurement.
"""

from __future__ import annotations

import base64
import io
import json
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from atelier_mlx.backends.lookup import Lookup
from atelier_mlx.backends.vision import Vision
from atelier_mlx.cache import state_position
from atelier_mlx.config import MIB, Policy, pressure
from atelier_mlx.resident import Branches, parking_limit
from atelier_mlx.snapshots import Page, Snapshots, files, pack, prefix_key
from atelier_mlx.telemetry import device_lock


def pixel(color):
    from PIL import Image

    b = io.BytesIO()
    Image.new("RGB", (64, 64), color).save(b, "PNG")
    return dict(
        type="base64", media_type="image/png", data=base64.b64encode(b.getvalue()).decode("ascii")
    )


def construct(path):
    import mlx.core as mx
    from mlx_vlm.models.qwen3_5 import Model, ModelConfig
    from mlx_vlm.speculative.drafters.qwen3_5_mtp.config import Qwen3_5MTPConfig
    from mlx_vlm.speculative.drafters.qwen3_5_mtp.qwen3_5_mtp import Qwen3_5MTPDraftModel

    mx.random.seed(1729)
    text = dict(
        model_type="qwen3_5_text",
        hidden_size=128,
        num_hidden_layers=4,
        intermediate_size=256,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=64,
        full_attention_interval=4,
        linear_num_value_heads=2,
        linear_num_key_heads=1,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        vocab_size=1024,
        rms_norm_eps=1e-6,
        max_position_embeddings=4096,
        rope_parameters=dict(
            type="default", mrope_section=[3, 3, 2], rope_theta=100000, partial_rotary_factor=0.25
        ),
    )
    vision = dict(
        model_type="qwen3_5",
        depth=1,
        hidden_size=64,
        out_hidden_size=128,
        intermediate_size=128,
        num_heads=2,
        image_size=64,
        patch_size=16,
        spatial_patch_size=16,
        temporal_patch_size=2,
        spatial_merge_size=2,
        num_position_embeddings=16,
        fullatt_block_indexes=[0],
        deepstack_visual_indexes=[],
    )
    conf = dict(
        model_type="qwen3_5",
        text_config=text,
        vision_config=vision,
        vocab_size=1024,
        image_token_id=1000,
        vision_start_token_id=1001,
        vision_end_token_id=1002,
        video_token_id=1003,
        eos_token_id=[1023],
    )
    pre = dict(
        size=dict(shortest_edge=4096, longest_edge=16384),
        patch_size=16,
        temporal_patch_size=2,
        merge_size=2,
        image_mean=[0.5] * 3,
        image_std=[0.5] * 3,
    )
    (path / "preprocessor_config.json").write_text(json.dumps(pre))
    (path / "config.json").write_text(json.dumps(conf))
    model = Model(ModelConfig.from_dict(conf))
    draft = Qwen3_5MTPDraftModel(
        Qwen3_5MTPConfig.from_dict(dict(text_config=text, model_type="qwen3_5_mtp", block_size=3))
    )
    # Exercise the real loader on local random tensors. The only stub is detokenization.
    dummy = SimpleNamespace(
        detokenizer=SimpleNamespace(add_token=lambda *_: None, finalize=lambda: None, last_segment=""),
        eos_token_ids=set(),
    )
    spec = SimpleNamespace(path=path, draft=path / "draft")
    spec.draft.mkdir()
    (spec.draft / "config.json").write_text(
        json.dumps(dict(text_config=text, model_type="qwen3_5_mtp", block_size=3))
    )
    model.save_weights(str(path / "model.safetensors"))
    draft.save_weights(str(spec.draft / "model.safetensors"))
    with patch("mlx_lm.utils.load_tokenizer", return_value=dummy):
        checks = []
        backend = Vision(spec, load_check=lambda i, n: checks.append((i, n)))
        n = len(backend.model.language_model.layers)
        assert checks[0] == (0, n) and checks[-1] == (n, n)
        return backend


def exercise(path):
    import mlx.core as mx

    backend = construct(path)

    def window(
        ids,
        width,
        images=(),
        *,
        cap=8,
        step=128,
        edits=False,
        anchor=0,
        root=0,
        trim=0,
        bits=16,
        lookup=0,
        tiled=False,
        hot=0,
        temp=0,
        top_p=1.0,
        guarded=False,
        update=None,
    ):
        turn = SimpleNamespace(
            images=list(images), temp=temp, seed=77, top_p=top_p, cap=cap, scope="fixture"
        )
        policy = Policy(
            2048,
            cap,
            step,
            width,
            width,
            cache_edits=edits,
            kv_bits=bits,
            lookup=lookup,
            tiled_verify=tiled,
            hot_mib=hot,
        )
        estimated = backend.estimate(ids, turn.images)
        full, anchors = backend.expand(ids, turn.images)
        assert estimated == len(full)
        row = {"tool_anchor": anchor} if anchor else {}
        if root:
            row["root_anchor"] = root
        if trim:
            row["trim_anchor"] = trim
        tokens = [
            v[0]
            for v in backend.generate(
                full, anchors, turn, policy, row, update or (lambda **k: None), guarded=guarded
            )
        ]
        assert len(tokens) == turn.cap
        return tokens, row

    seq = [(i % 127) + 10 for i in range(720)]

    def draft_is_empty():
        head = backend.draft
        assert head._seed_hidden is None and head._seed_token is None
        assert not head.accept_lens and not head.draft_lens
        assert all(not c.offset and not c.nbytes for c in head._cache)

    _, multi = window(seq, 3, cap=20)
    assert multi["proposed"] > 0
    draft_is_empty()
    _, first_only = window(seq, 3, cap=1)
    assert first_only["proposed"] == first_only["accepted"] == 0
    draft_is_empty()
    turn = SimpleNamespace(images=[], temp=0, seed=77, top_p=1, cap=32, scope="fixture")
    partial = backend.generate(seq, [], turn, Policy(2048, 32, 128, 3, 3), {}, lambda **k: None)
    try:
        for _ in range(6):
            next(partial)
    finally:
        partial.close()
    draft_is_empty()
    assert backend.interrupt(seq) == len(seq) - 1
    assert backend.bank.ids == seq[:-1] and max(backend.bank.marks) == len(seq) - 1
    after, info = window(seq, 3)
    assert info["reused"] == len(seq) - 1
    backend.reset()
    cold, _ = window(seq, 3)
    assert after == cold
    for bits in (16, 8, 4):
        backend.reset()

        def cancel_prefill(**stats):
            if stats.get("prefill_done", 0) >= 256:
                raise ConnectionAbortedError()

        stopped = backend.generate(
            seq, [], turn, Policy(2048, 32, 128, 3, 3, kv_bits=bits), {}, cancel_prefill
        )
        try:
            next(stopped)
        except ConnectionAbortedError:
            pass
        else:
            raise AssertionError("Missing prefill cancellation")
        assert backend.interrupt(seq) == 256
        assert backend.bank.ids == seq[:256]
        assert state_position(backend.bank.state) == 256
        fork = seq[:-17] + [19] * 17
        answer, info = window(fork, 3, bits=bits)
        backend.reset()
        expected, _ = window(fork, 3, bits=bits)
        assert answer == expected and info["reused"] == 256
    print("cancelled prefill, retry, changed suffix and interrupted MTP decode restored only input")
    backend.reset()
    with patch.object(backend.draft, "accept_verified_tokens", side_effect=RuntimeError("fixture")):
        try:
            window(seq, 3)
        except RuntimeError as error:
            assert str(error) == "fixture"
        else:
            raise AssertionError("Missing injected rejection")
        draft_is_empty()
    backend.reset()
    print("end, one-token stop, cancellation and failed MTP verification retain no draft state")
    first, _ = window(seq, 1)
    for width in (1, 2, 3):
        backend.reset()
        agree, stats = window(seq, width)
        assert agree == first and stats["block"] == width
        for _ in range(2):
            replay, r = window(seq, width)
            assert replay == first and r["reused"] == len(seq) - 1, r
        edit, r = window(seq[:-5] + [6] * 5, width)
        assert r["reused"] == len(seq) - 128, r
        backend.reset()
        fresh, _ = window(seq[:-5] + [6] * 5, width)
        assert edit == fresh
    print("single, MTP 2, MTP 3: exact replays and suffix edits match cold tokens")
    for bits in (16, 8, 4):
        backend.reset()
        finish = backend.bank.close

        def mid_round_stop(tokens, *, lookahead, finish=finish):
            # Simulate a stop inside a committed target block using actual
            # recurrent tensors. Hide exactly one already-evaluated position.
            bank = backend.bank
            visible = state_position(bank.state) - len(seq) - 1
            assert 0 < visible < len(tokens)
            size = bank.bytes()
            marks = finish(tokens[:visible], lookahead=lookahead)
            assert state_position(bank.state) == len(bank.ids) == max(marks)
            assert bank.bytes() < size
            return marks

        with patch.object(backend.bank, "close", mid_round_stop):
            expected, _ = window(seq, 3, bits=bits)
        replayed, row = window(seq, 3, bits=bits)
        assert expected == replayed and row["reused"] == len(seq) - 1
    print("post-stop state released and exact retry preserved at all three precisions")
    # Deterministically exercise acceptance, rejection and resuming MTP.
    # Only this fault-injection fixture has access to reference tokens.
    for temp, top_p in ((0, 1.0), (0.65, 0.92)):
        backend.reset()
        baseline, _ = window(seq, 3, cap=48, temp=temp, top_p=top_p)
        for width in (8, 16):
            for keep in (0, 1, 5, width - 1):
                backend.reset()

                def propose(self, remaining, keep=keep, baseline=baseline):
                    count = len(self.output)
                    if count < 8 or remaining < 5 or count % 3 == 0:
                        return []
                    tokens = baseline[count : count + min(self.width, remaining) - 1]
                    return [t if j < keep else (t + 1) % 127 for j, t in enumerate(tokens)]

                with patch.object(Lookup, "propose", propose):
                    for tiled in (False, True):
                        replayed, row = window(
                            seq, 3, cap=len(baseline), lookup=width, temp=temp, top_p=top_p, tiled=tiled
                        )
                        assert replayed == baseline and row.get("lookup_rounds", 0) > 0
                        assert row["lookup_accepted"] <= row["lookup_proposed"]
    print("alternating lookup and MTP, including partial rejection and exact retries, passed")
    for length, step in ((76, 32), (128, 128), (129, 512), (254, 64), (255, 128), (256, 128), (257, 32)):
        backend.reset()
        sample = seq[:length]
        a, _ = window(sample, 3, step=step)
        b, r = window(sample, 3, step=step)
        assert a == b and r["reused"] == length - 1, r
        for c in backend.bank.state:
            if hasattr(c, "offset"):
                assert c.keys.shape[2] <= length + 8 + 3 + c.step, c.keys.shape
    print("short prompts and KV growth across page boundaries: passed")
    for width in (1, 3):
        backend.reset()
        long_ids = seq * 2
        window(long_ids, width, anchor=213)
        assert 213 in backend.bank.marks
        previous_capacity = sum(c.nbytes for c in backend.bank.state if hasattr(c, "offset"))
        short_ids = seq[:213] + [87] * 110
        after, stats = window(short_ids, width, anchor=260)
        assert stats["reused"] == 213 and "reclaimed_mib" in stats, stats
        assert sum(c.nbytes for c in backend.bank.state if hasattr(c, "offset")) < previous_capacity
        assert 260 in backend.bank.marks and len(backend.bank.marks) <= 4
        edited = short_ids[:260] + long_ids[260:]
        grown, stats = window(edited, width)
        assert stats["reused"] == 260
        backend.reset()
        assert after == window(short_ids, width)[0]
        backend.reset()
        assert grown == window(edited, width)[0]
    print("planned tool boundaries, physical KV shrink, GDN rewind and regrowth: exact tokens")
    for bits in (16, 8, 4):
        backend.reset()
        # One turn has both a future log edit and a reusable tool schema.
        # The final user question, retry and new client summary fork separately.
        marks = dict(root=523, anchor=678, bits=bits)
        first, _ = window(seq, 3, **marks)
        assert {523, 592, 678, 719}.issubset(backend.bank.marks)
        repeat, details = window(seq, 3, **marks)
        assert first == repeat and details["reused"] == 719
        after, details = window(seq[:678] + [33] * 96, 3, **marks)
        assert details["reused"] == 678
        revised = seq[:523] + [19] * 230
        resumed, details = window(revised, 3, **marks)
        assert details["reused"] == 523
        assert len(backend.bank.marks) <= 5
        backend.reset()
        assert window(revised, 3, **marks)[0] == resumed
        backend.reset()
        assert window(seq[:678] + [33] * 96, 3, **marks)[0] == after
    print("shared schema and tool roots survive a retry, log rewrite and client handoff")
    for bits in (16, 8, 4):
        marks = dict(root=523, anchor=678, bits=bits)
        backend.reset()
        reference, _ = window(seq, 3, **marks)
        assert len(backend.bank.marks) == 5
        freed = backend.bank.shed_spares()
        assert freed > 0 and len(backend.bank.marks) == 2
        same, info = window(seq, 3, **marks)
        assert same == reference and info["reused"] == 719 and not backend.bank.lean
        backend.reset()

        def warn(**event):
            if event.get("prefill_done", 0) >= 523 and not backend.bank.lean:
                backend.conserve = True
                backend.bank.shed_spares()

        conserved, _ = window(seq, 3, **marks, update=warn)
        assert conserved == reference and backend.bank.lean and len(backend.bank.marks) <= 2
        same, info = window(seq, 3, **marks)
        assert same == reference and info["reused"] == 719 and not backend.bank.lean
    print("transient memory warnings keep the exact input retry in all three formats")
    # The affine path need not agree with dense attention. Compare with
    # independently recomputed tokens at the same precision.
    for bits in (8, 4):
        backend.reset()
        long_ids = seq * 2
        full, _ = window(long_ids, 3, anchor=213, bits=bits)
        entry = backend.prompt()
        assert entry.layout()["kv_capacity"] >= len(long_ids)
        assert all(c.bits == bits for c in backend.bank.state if hasattr(c, "offset"))
        replay, stats = window(long_ids, 3, bits=bits)
        assert replay == full and stats["reused"] == len(long_ids) - 1
        changed = seq[:213] + [87] * 110
        short, stats = window(changed, 3, bits=bits)
        assert stats["reused"] == 213 and stats.get("reclaimed_mib", 0) > 0
        backend.reset()
        assert short == window(changed, 3, bits=bits)[0]
        backend.reset()
        backend.disk = Snapshots(f"q{bits}", 32)
        cold, stats = window(seq, 3, bits=bits)
        assert stats.get("disk_saved", 0) > 0
        backend.reset()
        warm, stats = window(seq, 3, bits=bits)
        assert warm == cold and stats.get("disk_hits") == len(seq) - 128
        backend.disk = None
    print("packed 8/4-bit attention, full recurrent state, physical rewind and storage recovery passed")
    # A short side task has the same system prefix but unrelated continuation.
    # Exercise both directions, including writes beyond the copied boundary.
    for bits in (16, 8, 4):
        pool = Branches(32)
        turn = SimpleNamespace(scope="same", images=[])
        backend.reset()
        main = seq * 2
        sibling = main[:213] + [99] * 112
        original, _ = window(main, 3, anchor=213, bits=bits)
        stats = {}
        pool.switch(backend, "same", turn, sibling, stats)
        assert stats["fork_prefix"] == 213 and stats["hot_hit"] == 0
        other, stats = window(sibling, 3, bits=bits)
        assert stats["reused"] == 213
        pool.switch(backend, "same", turn, main, stats)
        assert stats["hot_hit"]
        back, stats = window(main, 3, bits=bits)
        assert back == original and stats["reused"] == len(main) - 1
        backend.reset()
        assert window(sibling, 3, bits=bits)[0] == other
    print("short side branches preserve both histories and independent KV allocations")
    for bits in (16, 8, 4):
        # Two branches fit if each keeps just the final prefill state.
        # Use real MLX allocations to price both without a rounded MiB estimate.
        pool = Branches(32)
        entries = []
        for tag in (33, 34):
            backend.activate(None)
            request = [tag] + seq
            answer, _ = window(request, 3, anchor=213, bits=bits)
            entry = backend.prompt()
            assert entry.retry_charge() < entry.charge
            entries.append((entry, request, answer))
        backend.activate(None)
        tight = sum(entry.retry_charge() for entry, _, _ in entries)
        # Each untrimmed entry must be admitted alone to exercise pool
        # balancing instead of the individual oversized-entry path.
        pool.budget = max(tight, *(entry.charge for entry, _, _ in entries))
        stats = {}
        with patch("atelier_mlx.resident.time.monotonic", side_effect=(33, 34)):
            for i, (entry, _, _) in enumerate(entries):
                pool.park(str(i), entry, stats)
        assert stats["idle_trim_mib"] > 0
        assert (pool.used, len(pool.idle), pool.evictions) == (tight, 2, 0)
        assert [p.parked_at for _, p in pool.idle] == [33, 34]
        for (key, restored), (_, request, answer) in zip(pool.idle.copy(), entries, strict=True):
            assert restored.marks == (len(request) - 1,)
            pool.switch(backend, None, SimpleNamespace(scope=key, images=[]), request, {})
            repeated, info = window(request, 3, bits=bits)
            assert info["reused"] == len(request) - 1 and repeated == answer
            backend.activate(None)
        assert not pool.idle and pool.used == 0
    print("two budgeted GDN branches retain both exact retries after shedding extra marks")
    for bits in (16, 8, 4):
        backend.reset()
        backend.disk = Snapshots("chain-" + str(bits), 32, interval=512)
        _, first = window(seq, 3, bits=bits)
        bigger = seq * 2
        previous, second = window(bigger, 3, bits=bits)
        assert first["disk_rows"] == len(seq) - 128
        assert second["disk_rows"] == len(seq) and second["disk_base"] == len(seq) - 128, second
        backend.reset()
        restored, stats = window(bigger, 3, bits=bits)
        assert stats["disk_hits"] == len(bigger) - 128 and stats["disk_parts"] == 2
        assert restored == previous
        side = seq[:296] + [5] * 111
        window(side, 3, bits=bits, anchor=160)
        ram = backend.bank.usable(bigger, [])
        assert 0 < ram <= 296, ram
        recovered, stats = window(bigger, 3, bits=bits)
        assert stats["disk_delta"] == len(bigger) - 128 - ram and stats["disk_parts"] == 2
        assert recovered == previous and not any(n <= ram for n in backend.bank.marks)
        exact, stats = window(bigger, 3, bits=bits)
        assert exact == previous and "disk_hits" not in stats
        # Damage only this temporary fixture's newest checkpoint. A corrupt
        # descendant must not invalidate its independent, complete ancestor.
        owner = prefix_key(backend.disk.identity, "fixture", bigger, [], len(bigger) - 128)
        pages = [Page.read(p) for p in files(backend.disk.root)]
        (last,) = [p for p in pages if p.owner == owner and p.parent]
        (base,) = [p for p in pages if p.uid == last.parent]
        last.path.write_bytes(b"truncated")
        backend.reset()
        recovered, stats = window(bigger, 3, bits=bits)
        assert stats["disk_hits"] == len(seq) - 128 and stats["disk_errors"] == 1, stats
        assert recovered == previous
        # A correct leaf by itself is unusable. Losing an ancestor must
        # permit a new independent write for that exact same prefix.
        base.path.write_bytes(b"truncated")
        backend.reset()
        repaired, stats = window(bigger, 3, bits=bits)
        assert repaired == previous and not stats.get("disk_hits")
        assert stats["disk_base"] == 0 and stats["disk_saved"] > 0, stats
        backend.reset()
        reloaded, stats = window(bigger, 3, bits=bits)
        assert stats["disk_parts"] == 1 and reloaded == previous, stats
        backend.disk = None
    print(
        "incremental KV, complete GDN at each boundary, checked restore and corrupt-leaf fallback passed"
    )
    for bits in (16, 8, 4):
        backend.reset()
        large = seq * 2
        marks = dict(root=545, anchor=888, bits=bits)
        backend.disk = Snapshots("schema-" + str(bits), 32, interval=512)
        original, cold = window(large, 3, **marks)
        assert cold["disk_root_saved"] == cold["disk_base"] == 545
        assert cold["disk_rows"] == len(large) - 128 - 545
        backend.reset()
        replay, row = window(large, 3, **marks)
        assert row["disk_root_hit"] == 545 and row["disk_parts"] == 2 and replay == original
        assert 545 in backend.bank.marks
        short = large[:545] + [90] * 370
        probe, row = window(short, 3, **marks)
        assert row["reused"] == 545
        # KV for this ancestor still lives in the same stack. Its real GDN
        # mark must survive replacing the rest of the branch from disk.
        with patch("mlx.core.load", wraps=mx.load) as read:
            joined, row = window(large, 3, **marks)
        assert read.call_count == 1, row
        assert row["disk_live"] == row["disk_root_hit"] == 545 and row["disk_skipped_parts"] == 1
        assert 545 in backend.bank.marks and joined == original, row
        # With no disk left, the ancestor must still be an actual RAM mark.
        backend.disk = None
        resumed, row = window(short, 3, **marks)
        assert row["reused"] == 545 and resumed == probe
        backend.reset()
        assert resumed == window(short, 3, **marks)[0]
    print("segmented disk restore retains the exact text root for the next handoff")
    for bits in (16, 8, 4):
        backend.reset()
        backend.disk = Snapshots("tool-" + str(bits), 32, interval=512)
        original, cold = window(large, 3, anchor=545, bits=bits)
        assert cold["disk_root_saved"] == cold["disk_base"] == 545
        backend.reset()
        replay, row = window(large, 3, anchor=545, bits=bits)
        assert row["disk_root_hit"] == 545 and replay == original
        assert 545 in backend.bank.marks
        backend.reset()
        revised = large[:545] + [90] * 370
        resumed, row = window(revised, 3, anchor=730, bits=bits)
        assert row["disk_hits"] == row["reused"] == 545
        backend.disk = None
        backend.reset()
        # Force the identical partition at the edit in a cold computation.
        assert resumed == window(revised, 3, anchor=730, root=545, bits=bits)[0]
    print("tool edits after a cold restart recover simultaneous attention and recurrent state")
    for bits in (16, 8, 4):
        backend.reset()
        backend.disk = Snapshots("trim-" + str(bits), 32, interval=512)
        marks = dict(anchor=797, trim=545, bits=bits)
        original, cold = window(large, 3, **marks)
        assert cold["disk_trim_saved"] == 545 and cold["disk_root_saved"] == 797, cold
        assert {545, 797}.issubset(backend.bank.marks)
        backend.reset()
        replay, row = window(large, 3, **marks)
        assert row["disk_root_hit"] == 545 and row["disk_parts"] == 3 and original == replay
        assert row["disk_tool_hit"] == 797 and {545, 797}.issubset(backend.bank.marks)
        storage = backend.disk
        # After the exact retry both subsequent rewrites must be possible
        # from RAM, even when the gap is below the disk-gain threshold.
        backend.disk = None
        replies = {}
        for fork in (797, 545):
            revised = large[:fork] + [90] * 370
            replies[fork], row = window(revised, 3, **marks)
            assert row["reused"] == fork and not row.get("disk_hits")
        for fork in (545, 797):
            backend.disk = storage
            backend.reset()
            revised = large[:fork] + [90] * 370
            resumed, row = window(revised, 3, **marks)
            assert row["disk_hits"] == fork and row["reused"] == fork
            backend.disk = None
            backend.reset()
            assert resumed == replies[fork] == window(revised, 3, **marks)[0]
        # A template root has priority over the expendable trim mark.
        backend.reset()
        backend.disk = Snapshots("priority-" + str(bits), 32, interval=512)
        _, cold = window(large, 3, anchor=880, trim=760, root=600, bits=bits)
        assert not cold.get("disk_trim_saved") and cold["disk_root_saved"] == 600
        backend.disk = None
    print("two tool forks retain distinct KV and GDN state without replacing a template")
    backend.reset()
    raw, _ = window(seq, 3)
    entry = backend.prompt()
    old = entry.layout()
    assert old["checkpoints"] > 1
    reduced = entry.fit(entry.charge - 1)
    assert reduced and reduced.charge < entry.charge
    assert reduced.marks == (len(seq) - 1,) and len(reduced.ids) == len(seq) - 1
    backend.activate(reduced)
    again, stats = window(seq, 3)
    assert again == raw and stats["reused"] == len(seq) - 1
    print("shrunk idle branch retains the exact retry boundary")
    for bits in (16, 8, 4):
        # Choose a real byte budget holding 512 rows, independent of the
        # tiny model's head count. Test the same fit math used on the Mac.
        backend.reset()
        main = seq * 2
        fresh, _ = window(main, 3, bits=bits, anchor=128)
        state = backend.bank.state
        lo, hi = 0, 16 * MIB
        while lo + 1 < hi:
            middle = (lo + hi) // 2
            if parking_limit(state, middle) >= 512:
                hi = middle
            else:
                lo = middle
        assert parking_limit(state, hi) == 512
        backend.reset()
        with patch(
            "atelier_mlx.backends.vision.parking_limit",
            side_effect=lambda s, _, limit=hi: parking_limit(s, limit),
        ):
            raw, details = window(main, 3, bits=bits, anchor=128, hot=1)
        assert raw == fresh and details["park_anchor"] == 512
        assert len(backend.bank.marks) <= 4 and 128 in backend.bank.marks
        reduced = backend.prompt().fit(hi)
        assert reduced and reduced.charge <= hi and reduced.marks == (512,)
        backend.activate(reduced)
        resumed, details = window(main, 3, bits=bits, anchor=128)
        assert resumed == fresh and details["reused"] == 512
    print("oversized 16/8/4-bit branches resume with exact KV and GDN at a budgeted page")
    # A 300-token change misses the 128-token tail. Its next sibling can
    # resume from the natural 384-token boundary just before the edit.
    backend.reset()
    window(seq, 3)
    _, miss = window(seq[:420] + [42] * 300, 3)
    assert miss["reused"] == 0
    sibling = seq[:420] + [43] * 300
    hit, r = window(sibling, 3)
    assert r["reused"] == 384 and len(backend.bank.marks) <= 4, r
    backend.reset()
    assert hit == window(sibling, 3)[0]
    print("sibling edits: learned chunk matches cold tokens")
    for width in (1, 3):
        for enabled, shared in ((False, 700), (True, 700), (True, 655), (True, 656)):
            backend.reset()
            window(seq, width, edits=enabled)
            b = seq[:shared] + [301] * (len(seq) - shared)
            c = seq[:shared] + [302] * (len(seq) - shared)
            y, r = window(b, width, edits=enabled)
            assert r["reused"] == 592
            z, r = window(c, width, edits=enabled)
            assert r["reused"] == (shared if enabled and shared >= 656 else 592)
            assert len(backend.bank.marks) <= 4
            backend.reset()
            assert window(b, width)[0] == y
            backend.reset()
            assert window(c, width)[0] == z
    print("optional near-tail fork, threshold and one-step/MTP answers: passed")
    backend.reset()
    window(seq, 3)
    green, blue = pixel((10, 130, 50)), pixel((20, 100, 250))
    picture = seq + [1001, 1000, 1002, 33, 55]
    original_picture, r = window(picture, 3, [green])
    assert r["reused"] > 0 and r["image_runs"] == 1
    replay, r = window(picture, 3, [green])
    assert replay == original_picture and r["reused"] == r["input"] - 1 and r["image_hits"] == 1
    pair = picture + [1001, 1000, 1002, 45, 67]
    _, r = window(pair, 3, [green, blue])
    assert r["image_hits"] == 1 and r["image_runs"] == 1
    metrics = backend.picture_memory()
    assert metrics["visual_mib"] > 0 and metrics["kv_capacity"] >= r["input"]
    assert metrics["cache_mib"] == round(backend.bank.bytes() / MIB, 2)
    assert backend.prompt() is None
    changed, r = window(pair, 3, [blue, green])
    assert r["image_hits"] == 2 and r["image_runs"] == 0 and 0 < r["reused"] <= len(seq) + 1
    backend.reset()
    cold, _ = window(pair, 3, [blue, green])
    assert cold == changed
    print("image append/reorder: exact greedy answer after a hybrid rewind")
    backend.reset()
    backend.disk = Snapshots("fixture", 32)
    one, s = window(seq, 2)
    assert s.get("disk_saved", 0) > 0
    n = len(seq) - 128
    # MLX keeps the newest KV allocation, while recurrence needs a saved state.
    state = backend.model.language_model.make_cache()
    j = iter(backend.bank.marks[n])
    for c, previous in zip(state, backend.bank.state, strict=True):
        if hasattr(c, "offset"):
            c.keys, c.values, c.offset = previous.keys, previous.values, n
        else:
            c.cache = list(next(j)[1])
    original = pack(state, n)
    backend.reset()
    length, readback = backend.disk.load("fixture", seq, [], backend.model.language_model.make_cache, {})
    assert n == length
    restored = pack(readback, n)
    assert set(original) == set(restored) and all(
        mx.array_equal(original[k].view(mx.uint8), restored[k].view(mx.uint8)).item() for k in original
    )
    two, r = window(seq, 2)
    assert one == two and r["disk_hits"] == n and r["reused"] == n
    print("verified", len(original), "KV and GDN tensors byte-for-byte, restored output identical")
    # The layer-stream diagnostic consumes its private module. Validate it
    # against ordinary single-token greedy decoding on an eight-layer fixture.
    if __package__:
        from .check_streamed import Trial, greedy, probe, walk
    else:
        from check_streamed import Trial, greedy, probe, walk

    from atelier_mlx.cache import attention_format

    lm = backend.model.language_model
    original_layers = list(lm.layers)
    try:
        # Three layer groups expose two interrupt points in a single
        # prefill chunk. The zero-copy state views must agree on every byte.
        backend.reset()
        backend.disk = None
        lm.model.layers = original_layers * 6
        for bits in (16, 8, 4):
            before = None
            for guarded in (False, True):
                backend.reset()
                produced, row = window(seq[:384], 3, bits=bits, step=128, guarded=guarded)
                assert row.get("prefill_checks", 0) == (4 if guarded else 0)
                cache = backend.bank.state
                tensors = pack(cache, state_position(cache))
                if before is not None:
                    output, original = before
                    assert produced == output and original.keys() == tensors.keys()
                    assert all(
                        mx.array_equal(original[k].view(mx.uint8), tensors[k].view(mx.uint8)).item()
                        for k in original
                    )
                before = produced, tensors
            for abort_at in (1, 2, 3):
                backend.reset()

                def cancel_group(at=abort_at, **metrics):
                    if metrics.get("prefill_checks") == at:
                        raise ConnectionAbortedError()

                try:
                    window(seq[:384], 3, bits=bits, step=128, guarded=True, update=cancel_group)
                except ConnectionAbortedError:
                    assert not backend.bank.state and not backend.bank.marks
                    assert backend.interrupt(seq[:384]) == 0
                else:
                    raise AssertionError("Missed layer-group interruption")
            resumed, row = window(seq[:384], 3, bits=bits, step=128, guarded=True)
            assert resumed == produced and not row["reused"]
            backend.reset()
            standard, _ = window(seq[:640], 3, bits=bits, step=512)
            backend.reset()
            chunks, row = window(seq[:640], 3, bits=bits, step=512, guarded=True)
            assert chunks == standard and row["prefill_checks"] == 5
            assert row["prefill_interval_s"] >= 0
        print(
            "prefill reserve checks matched tokens and cache bytes at 16/8/4 bits, 9 mid-chunk aborts discarded"
        )
        backend.reset()
        lm.model.layers = original_layers * 2
        trials = []
        for bits, group in ((16, 64), (8, 64), (4, 64), (4, 32)):
            cache = attention_format(lm.make_cache(), bits, group)
            prompt = seq[:83]
            suffix = []
            for step in range(9):
                lo = 0 if not step else len(prompt) + step - 2
                batch = prompt[:-1] if not step else [prompt[-1] if step == 1 else suffix[-1]]
                xyz = mx.broadcast_to(mx.arange(lo, lo + len(batch)), (3, 1, len(batch)))
                hidden = lm.model(mx.array([batch]), cache=cache, position_ids=xyz)
                if step:
                    projection = (
                        lm.model.embed_tokens.as_linear if lm.args.tie_word_embeddings else lm.lm_head
                    )
                    suffix.append(mx.argmax(projection(hidden)).item())
                mx.eval([layer.state for layer in cache])
            trials.append(Trial("synthetic", prompt, suffix, 0, bits, group))
        outputs = walk(lm, trials, lambda: None)
        checked = list(probe(lm, trials, outputs, lambda: None))
        assert len(checked) == 4 and all(x["verified"] for x in checked)

        def reload_tiny():
            lm.model.layers = original_layers * 2
            return lm

        # Deliberately remove all target IDs before free generation.
        bare = [Trial(x.case, x.prompt, [], x.excerpts, x.bits, x.group) for x in trials]
        generated = greedy(reload_tiny, bare, lambda: None, stops=set(), limit=8)
        assert generated == [x.target for x in trials]
        print("four streamed paths matched the full greedy decode on the tiny hybrid")
    finally:
        lm.model.layers = original_layers
    backend.close()


if __name__ == "__main__":
    if pressure() != 1:
        raise SystemExit("requires normal memory pressure on Apple Silicon")
    with (
        device_lock(),
        tempfile.TemporaryDirectory() as t,
        patch.dict(os.environ, ATELIER_HOME=t, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1"),
    ):
        exercise(Path(t))
