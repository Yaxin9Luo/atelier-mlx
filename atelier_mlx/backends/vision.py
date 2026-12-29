"""Native Qwen dense VLM path, optionally using verified multi-token prediction."""

from __future__ import annotations

import time

from ..cache import Checkpoints, attention_format, state_position
from ..config import MIB, load_json
from ..resident import Prompt, parking_limit, seal, shrink
from .lookup import enabled
from .pixels import Pixels, reserve

MIN_EDIT_REUSE = 64


def materialize_text(model, evaluate, check):
    """Bound the gap between memory checks while reading a large decoder.

    Loading the whole lazy tree in one call can queue many GiB after the
    application asked to stop. Evaluate existing parameter references only,
    then catch the embeddings, normalization and output head in a final pass.
    """
    if check is not None:
        layers = model.layers
        check(0, len(layers))
        for start in range(0, len(layers), 8):
            group = layers[start : start + 8]
            evaluate([layer.parameters() for layer in group])
            check(start + len(group), len(layers))
    evaluate(model.parameters())


def settle_prefill(state, evaluate, check=None, *, group=8):
    """Drain an existing lazy cache graph in layer groups, not smaller token chunks.

    The host updates offsets during graph construction. Until the *last*
    group is done, these are not a valid checkpoint, even on cancellation.
    """
    if check is None or len(state) <= group:
        evaluate([c.state for c in state])
        return
    for start in range(0, len(state), group):
        evaluate([c.state for c in state[start : start + group]])
        if start + group < len(state):
            check()


class Vision:
    disk = None

    def __init__(self, spec, *, tokenizer=None, processor=None, load_check=None):
        import mlx.core as mx
        from mlx_lm.utils import load_tokenizer
        from mlx_vlm.speculative.drafters import load_drafter, validate_drafter_compatibility
        from mlx_vlm.utils import load_model

        from .target_math import enable

        # Validate the full checkpoint but materialize only the text path.
        # The first picture evaluates the vision tower through Pixels._picture.
        self.model = load_model(spec.path, lazy=True)
        self.model.eval()
        materialize_text(self.model.language_model, mx.eval, load_check)
        self.draft = None
        self.draft_kind = getattr(spec, "draft_kind", "mtp")
        self.tok = tokenizer
        if self.tok is None:
            self.tok = load_tokenizer(
                spec.path, eos_token_ids=load_json(spec.path / "config.json")["eos_token_id"]
            )
        if spec.draft:
            self.draft, kind = load_drafter(str(spec.draft))
            if kind != self.draft_kind:
                raise ValueError("The detected drafter does not match the model registration")
            self.draft.eval()
            validate_drafter_compatibility(self.model, self.draft, kind)
            mx.eval(self.draft.parameters())
        self.vision = Pixels(self.model, spec.path, processor=processor)
        self.bank = Checkpoints(self.model, extra=2, spacing=12288)
        self.restore = enable(self.model.language_model, "qk") if self.draft else None

    def close(self):
        self.reset()
        if self.restore:
            self.restore()
            self.restore = None

    def reset(self):
        self.bank.clear()
        self.vision.clear()
        # The MTP head owns its own attention buffers and seed hidden state.
        if self.draft is not None:
            self.draft.reset(self.model)
        self.model.language_model._position_ids = None
        self.model.language_model._rope_deltas = None

    def prompt(self):
        if self.bank.images or not self.bank.state or not self.bank.ids:
            return None
        return Prompt(self.bank.ids, self.bank, self.bank.bytes(), tuple(self.bank.marks))

    def interrupt(self, ids):
        pos = self.bank.interrupt(ids)
        if pos:
            seal(self.bank.state, pos)
            if self.disk:
                self.disk.rewind(self.bank.state, pos)
        return pos

    def picture_memory(self):
        """Account for visual prefixes without making them eligible for text parking."""
        bank = self.bank
        marks = set(bank.marks)
        if bank.pin:
            marks.add(bank.pin[0])
        active = Prompt(bank.ids, bank, bank.bytes(), tuple(marks))
        visual = sum(v.nbytes for v in (self.vision.grids, self.vision.feats) if v is not None)
        return dict(
            cache_mib=round(active.size / MIB, 2),
            visual_mib=round(visual / MIB, 4),
            **active.layout(),
        )

    def activate(self, entry):
        self.vision.clear()
        self.bank = (
            entry.payload if entry is not None else Checkpoints(self.model, extra=2, spacing=12288)
        )

    def estimate(self, ids, images):
        if self.model.config.video_token_id in ids:
            raise ValueError("Unsupported video marker")
        return self.vision.estimate(ids, images)

    def expand(self, ids, images):
        if images:
            return self.vision.encode(ids, images)
        if self.vision.key:
            self.vision.clear()
        return ids, []

    def positions(self, ids, images):
        import mlx.core as mx

        if images:
            return self.model.language_model.get_rope_index(mx.array([ids]), self.vision.grids)
        return mx.broadcast_to(
            mx.arange(len(ids), dtype=mx.int32)[None, None, :], (3, 1, len(ids))
        ), mx.zeros((1, 1), dtype=mx.int32)

    def generate(self, ids, anchors, turn, policy, stats, update, *, guarded=False):
        import mlx.core as mx
        from mlx_vlm.generate.ar import generate_step

        m = self.model
        self.conserve = False

        def step(pos):
            target = policy.chunk(pos)
            return min(target, 256) if self.conserve else target

        def measure_interval():
            elapsed = time.perf_counter() - before
            stats["prefill_interval_s"] = max(stats.get("prefill_interval_s", 0), round(elapsed, 5))

        def progress_inside_chunk():
            nonlocal before
            measure_interval()
            stats["prefill_checks"] = stats.get("prefill_checks", 0) + 1
            update(
                phase="prefill",
                prefill_checks=stats["prefill_checks"],
                prefill_interval_s=stats["prefill_interval_s"],
            )
            before = time.perf_counter()

        lm = m.language_model
        lm._rope_deltas = None
        lm._position_ids = None
        imgs = turn.images
        if imgs:
            stats.update(image_hits=self.vision.item_hits, image_runs=self.vision.item_runs)
        p, d = self.positions(ids, imgs)

        def create():
            return attention_format(lm.make_cache(), policy.kv_bits, policy.kv_group)

        tool = stats.get("tool_anchor") if self.bank.extra >= 2 else None
        root = stats.get("root_anchor") if self.bank.extra >= 2 else None
        # A second, earlier tool change can use the spare text-only mark
        # when no shared template is pinned. Never add a recurrent slot.
        older = stats.get("trim_anchor") if tool and not root else None
        if older and 0 < older < tool:
            root = older
        else:
            older = None
        durable = root or tool
        if self.disk:
            live = self.bank.usable(ids, anchors) if self.bank.state is not None else None
            pins = {}
            recovered = self.disk.load(
                turn.scope,
                ids,
                anchors,
                create,
                stats,
                resident=live,
                root=durable,
                tool=tool if older else None,
                retained=pins,
                source=self.bank.state,
                marks=self.bank.marks,
            )
            if recovered:
                self.bank.clear()
                n, self.bank.state = recovered
                self.bank.ids = ids[:n]
                self.bank.images = [a for a in anchors if a[0] < n]
                self.bank.prompt_end = n
                self.bank._mark(n)
                self.bank.marks.update(pins)
            # From here the checkpoint bank exclusively owns live marks.
            # Otherwise the generator frame retains superseded tensors.
            del recovered, pins
        reuse = self.bank.begin(m, ids, anchors, create)
        state = reuse.cache
        matched = reuse.n
        if self.disk:
            self.disk.rewind(state, matched)
        self.bank.protect(tool or root, root if tool else None)
        forks = tuple(k for k in (self.bank.root, self.bank.anchor) if k)
        n_in = len(ids)
        block = policy.width(n_in)
        tail = min(128, n_in - matched)
        if policy.kv_bits < 16:
            tail = min(tail, policy.chunk(n_in))
        if imgs:
            tail = min(tail, ids[::-1].index(m.config.image_token_id))
        if tail < 1:
            raise ValueError("Incomplete vision sequence")
        new = n_in - matched
        mx.eval(p, d)

        stats.update(
            input=n_in,
            reused=matched,
            common=reuse.common,
            cache="restore" if stats.get("disk_hits") else reuse.reason,
            block=block,
            step=policy.chunk(matched),
            prefill_done=0,
        )
        update(**stats)
        mx.random.seed(turn.seed)
        pos = matched
        # Intentionally keep prefill in bounded chunks and skip all unneeded logits.
        # The verifier may transiently move past the last requested token.
        # Avoid reserving a 1K decode window for short replies and retries.
        max_pos = n_in + turn.cap + block
        initial = min(max_pos, n_in + 1024)
        if matched:
            freed = shrink(state, initial)
            if freed:
                stats["reclaimed_mib"] = round(freed / MIB, 2)
        reserve(state, initial)
        # Take a reference at a natural chunk end. No extra model step and
        # no fifth snapshot. Use actual allocation sizes, including packed KV.
        want_park = bool(policy.hot_mib and not imgs and self.bank.extra >= 2)
        park_at = None

        def plan_parking():
            nonlocal park_at
            park_at = parking_limit(state, policy.hot_mib * MIB)
            if 0 < park_at < n_in - 1:
                self.bank.parking = max((k for k in self.bank.marks if k <= park_at), default=None)
            else:
                park_at = 0

        if want_park and matched:
            plan_parking()
        while pos < n_in - tail:
            size = min(step(pos), n_in - tail - pos)
            if self.conserve:
                stats["pressure_step"] = step(pos)
            for fork in forks:
                if pos < fork < pos + size:
                    size = fork - pos
            right = pos + size
            before = time.perf_counter()
            x = mx.array([ids[pos:right]])
            features = self.vision.chunk(ids, pos, right) if imgs else None
            lm(
                x,
                cache=state,
                inputs_embeds=features,
                position_ids=p[..., pos:right],
                rope_deltas=d,
                skip_logits=True,
            )
            try:
                # On the measured 27B a long chunk crossed half a second
                # per eight layers. Keep smaller chunks on the cheaper path.
                settle_prefill(
                    state,
                    mx.eval,
                    progress_inside_chunk if guarded else None,
                    group=4 if size >= 512 else 8,
                )
            except BaseException:
                # interrupt() must not seal a cursor advanced only by lazy
                # graph construction. No partially evaluated group survives.
                self.bank.clear()
                raise
            measure_interval()
            del x, features
            pos = right
            if pos == size:
                reserve(state, initial)
            # Save only on a real prefill boundary, while KV and the
            # recurrent state are simultaneous. Keep the existing template
            # priority and permit advancing an old tool parent on append.
            if self.disk and not imgs and not self.conserve:
                if pos == older:
                    self.disk.write_root(turn.scope, ids, pos, n_in - tail, state, stats, following=2)
                elif pos == durable or (older and pos == tool):
                    self.disk.write_root(turn.scope, ids, pos, n_in - tail, state, stats)
            # If an edit fell between checkpoints, keep the last natural
            # chunk before that fork. A future sibling can then reuse it.
            # Never split a matmul or copy a snapshot from the old branch.
            next_end = min(pos + step(pos), n_in - tail)
            for fork in forks:
                if pos < fork < next_end:
                    next_end = fork
            if want_park and not self.conserve and park_at is None:
                plan_parking()
            if not self.conserve and park_at and pos <= park_at < next_end:
                self.bank.parking = pos
            self.bank.progress(
                pos - matched,
                new,
                before_fork=pos in forks or pos == self.bank.parking or pos <= reuse.common < next_end,
            )
            update(
                phase="prefill",
                prefill_done=pos - matched,
                prefill_interval_s=stats["prefill_interval_s"],
            )
            if self.conserve or n_in > 32768:
                mx.clear_cache()
        if pos > matched:
            self.bank.boundary = pos
        if pos and pos not in self.bank.marks:
            self.bank._mark(pos)
        if state_position(state) != pos:
            raise ValueError("Inconsistent post-prefill offsets")
        if self.disk and not self.conserve and (not matched or self.disk.interval):
            self.disk.write(turn.scope, ids, anchors, pos, state, stats)
        mx.clear_cache()
        chunk = mx.array([ids[pos:]])
        # A short fork inside the final chunk costs an extra model call on
        # this edit. Only split on opt-in and when enough work can be reused.
        lengths = [tail - 1] if tail > 1 else []
        shared = reuse.common - pos
        if policy.cache_edits and MIN_EDIT_REUSE <= shared < tail - 1:
            lengths.append(shared)
        for fork in forks:
            if 0 < fork - pos < tail - 1 and fork - pos not in lengths:
                lengths.append(fork - pos)

        def checkpoint(done, cache):
            # MLX-VLM already evaluates the tail up to its last token. Capture
            # the matching GDN state here, before any speculative decode.
            if cache is not state or done not in lengths:
                raise ValueError("Inconsistent tail checkpoint")
            self.bank.progress(pos + done - matched, new, before_fork=done != tail - 1)

        series = generate_step(
            chunk,
            m,
            None,
            None,
            temperature=turn.temp,
            top_p=turn.top_p,
            top_k=0,
            seed=turn.seed,
            max_tokens=turn.cap,
            prompt_cache=state,
            prompt_cache_checkpoint=checkpoint,
            prompt_cache_checkpoint_lengths=lengths,
            draft_model=self.draft if block > 1 else None,
            draft_kind=self.draft_kind,
            draft_block_size=block,
            prefill_step_size=policy.prefill,
            # This function splits the tail again. MLX-VLM indexes the supplied
            # position array with the absolute cache offset, including the final token.
            position_ids=p,
            rope_deltas=d,
        )

        if block > 2 and self.draft_kind == "mtp" and policy.cache_edits:
            from mlx_vlm.speculative import mtp

            from .terminal import bounded

            series = bounded(series, mtp, self.tok.eos_token_ids, stats)
        if block > 1 and self.draft_kind == "mtp" and enabled(turn, policy):
            from .lookup_hybrid import stream

            series = stream(
                series, lm, self.draft, state, ids, turn, self.tok, block, policy.lookup, stats
            )
        if policy.tiled_verify and block >= 3 and not imgs:
            from .target_math import stream as tiled_stream

            series = tiled_stream(series, stats)
        det = self.tok.detokenizer
        generated = []
        last_mark = n_in
        next_alloc = n_in + 768
        try:
            for tok, _ in series:
                token = int(tok)
                generated.append(token)
                k = len(generated)
                total = n_in + k
                # A second GDN checkpoint one position later would retain a
                # full extra recurrent state for almost no additional reuse.
                if (k == 1 and n_in - 1 not in self.bank.marks) or total >= last_mark + 512:
                    held = state_position(state)
                    if held <= total:
                        self.bank._mark(held)
                        last_mark = held
                if total >= next_alloc:
                    advance = 512 if self.conserve else 2048
                    reserve(state, min(max_pos, total + advance))
                    next_alloc = total + advance - 256
                eos = token in self.tok.eos_token_ids
                last = eos or k == turn.cap
                if not eos:
                    det.add_token(token)
                if last:
                    det.finalize()
                yield token, det.last_segment, ("stop" if eos else "length") if last else None
                if last:
                    break
        finally:
            try:
                series.close()
            finally:
                # A one-token stop may skip the library's initial drafter
                # reset entirely. Counters and draft inputs belong to one
                # request only, even on client cancellation or verifier errors.
                if block > 1:
                    stats.update(
                        proposed=int(sum(self.draft.draft_lens)),
                        accepted=int(sum(self.draft.accept_lens)),
                    )
                    self.draft.reset(m)
                lm._position_ids = None
                lm._rope_deltas = None
        mx.synchronize()
        self.bank.close(generated, lookahead=block - 1)
        if self.bank.parking and self.bank.parking in self.bank.marks:
            stats["park_anchor"] = self.bank.parking
