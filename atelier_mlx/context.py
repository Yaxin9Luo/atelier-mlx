"""Opt-in compaction of *completed* text tool results.

The client is the source of truth. A window retains a cursor, digests and
bounded character ranges. No transcripts, tool text or file contents.
"""

from __future__ import annotations

import hashlib
import re
from collections import OrderedDict
from dataclasses import dataclass, field, replace

from .cache import common
from .capacity import compact_at
from .config import attention_stride
from .protocol import compact
from .symbols import (
    BINDING,
    early_lines,
    evidence,
    later_lines,
    requested_lines,
    requested_names,
    source_lines,
)


def preview_budget(turn, n, policy, spec, *, stats=None):
    """A pure advisory for a rendered draft. Neither reserves nor inspects KV.

    Growth is the client's estimated increase over this prompt, including any
    intervening output and tools. The following generation needs its own cap.
    """
    available = max(0, min(policy.output, policy.context - n))
    headroom = policy.context - n - turn.cap
    if available == 0:
        action = "shorten_input"
    elif turn.cap > available:
        action = "lower_cap_or_shorten_input"
    elif headroom < turn.next_tokens:
        action = "rotate_at_boundary"
    else:
        action = "continue"
    stride = attention_stride(spec.kv_bytes, policy.kv_bits, policy.kv_group)
    report = dict(
        context=policy.context,
        output_limit=policy.output,
        requested_output=turn.cap,
        max_output_now=available,
        headroom=headroom,
        next_tokens=turn.next_tokens,
        fits=turn.cap <= available,
        action=action,
        attention_bytes_per_token=stride,
        input_attention_bytes=n * stride,
    )
    if policy.compact_tools:
        # Compare only the two renderings supplied by this client. Never
        # inspect another request's live accelerator state in a count probe.
        stats = stats or {}
        saved = stats.get("saved_tokens", 0)
        report["tool_window"] = dict(
            excerpts=stats.get("excerpts", 0),
            advances=bool(stats.get("compacted")),
            before_new_cut=n + saved,
            saved_tokens=saved,
            unchanged_prefix=stats.get("cut_prefix", n),
            changed_suffix=stats.get("cut_suffix", 0),
            deferred=bool(stats.get("cut_deferred")),
            symbol_lines=stats.get("symbol_lines", 0),
            source_lines=stats.get("source_lines", 0),
            trimmed_excerpts=stats.get("trimmed_excerpts", 0),
            trim_saved=stats.get("trim_saved", 0),
        )
        if policy.follow_lines:
            report["tool_window"].update(
                recalled_lines=stats.get("recalled_lines", 0),
                recall_tokens=stats.get("recall_tokens", 0),
                recall_suffix=stats.get("recall_suffix", 0),
                recall_deferred=bool(stats.get("recall_deferred")),
            )
        if policy.warm_lines:
            report["tool_window"].update(
                warmed_lines=stats.get("warmed_lines", 0),
                warm_tokens=stats.get("warm_tokens", 0),
                warm_deferred=bool(stats.get("warm_deferred")),
            )
    return report


# A setup warning should not crowd out the final decision or the result of
# a rerun. A line can be partial. Never turn these observations into roles,
# verified facts or instructions in the client handoff.
EVIDENCE = re.compile(
    r"(?im)^[^\n]{0,96}?(?:"
    r"(?P<rule>\b(?:decision|requirement|constraint|approved)\b|决定|决策|要求|约束|确认采用)|"
    r"(?P<test>\b(?:failure|failed|error|assertionerror|traceback|passed|exit code|exception)\b|"
    r"失败|报错|异常|测试通过|退出码)|"
    r"\bwarning\b|警告)[^\n]{0,128}"
)


def observations(text, start, end):
    """Bound the middle to a decision and a test result in source order."""
    picked = {}
    for match in EVIDENCE.finditer(text, start, end):
        picked[match.lastgroup] = match
    chosen = [picked[k] for k in ("rule", "test") if k in picked]
    if not chosen and None in picked:
        chosen = [picked[None]]
    budget = 160 if len(chosen) == 1 else 104
    for item in sorted(chosen, key=lambda x: x.start()):
        # Include a useful span after the label even on long dated lines.
        offset = max(0, item.start(item.lastgroup) - item.start() - 32) if item.lastgroup else 0
        first = item.start() + offset
        yield first, min(item.end(), first + budget)


def _merge(spans):
    merged = []
    for start, stop in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], stop))
        else:
            merged.append((start, stop))
    return tuple(merged)


@dataclass(frozen=True, slots=True)
class Excerpt:
    size: int
    digest: str
    spans: tuple
    symbol_lines: int = 0
    source_lines: int = 0

    @classmethod
    def locate(cls, text, select, names=None, cited=()):
        data = text.encode()
        end = len(text) - 128
        spans = list(select(text, 144, end))
        extra = []
        if names and len(cited) < 2:
            extra = evidence(text, 144, end, names, spans + list(cited))[: 2 - len(cited)]
        if extra or cited:
            spans = _merge(spans + extra + list(cited))
        return cls(
            len(data), hashlib.sha256(data).hexdigest()[:16], tuple(spans), len(extra), len(cited)
        )

    def render(self, text, position, *, trim=False):
        marker = (
            f"[Atelier tool excerpt #{position} · {self.size} bytes · sha256 {self.digest} · partial]"
        )
        head, tail = (48, 48) if trim else (144, 128)
        pieces = [marker]
        left, right = 0, head
        for start, end in (*self.spans, (len(text) - tail, len(text))):
            if start < right:
                right = max(end, right)
            else:
                pieces.extend((text[left:right], "…"))
                left, right = start, end
        pieces.append(text[left:right])
        short = "\n".join(pieces)
        return short if len(short.encode()) < self.size else text

    def can_trim(self, text):
        """Keep both edges of errors, labeled decisions, tests and source bindings."""
        if text.startswith("[tool_result is_error=true]"):
            return False
        # A label or identifier can straddle an original edge. Inspect
        # extra context on both sides. Selected interior spans never shrink.
        return not any(
            EVIDENCE.search(piece) or BINDING.search(piece) for piece in (text[:256], text[-256:])
        )


def receipt(text, position, *, select=observations, names=None):
    """Remain in the tool role. The digest identifies the original, not its meaning."""
    if len(text) <= 512:
        return text
    return Excerpt.locate(text, select, names).render(text, position)


def exchanges(messages):
    """Indices of complete, contiguous tool groups. Don't split parallel results."""
    groups = []
    for i, msg in enumerate(messages):
        calls = msg.get("tool_calls") if msg["role"] == "assistant" else None
        if not calls:
            continue
        start = i + 1
        stop = start + len(calls)
        if stop > len(messages) or (stop < len(messages) and messages[stop]["role"] == "tool"):
            continue
        if all(messages[j]["role"] == "tool" for j in range(start, stop)):
            groups.append(range(start, stop))
    return groups


def prefix_ids(turn, ends):
    """Match a set of possible branch boundaries in one pass over the input."""
    if not ends:
        return {}
    result = {}
    h = hashlib.sha256()
    h.update(compact([turn.mode, turn.tools]).encode())
    for i, m in enumerate(turn.messages[: max(ends)], 1):
        h.update(b"\0")
        if m["role"] == "tool" and isinstance(m.get("content"), str):
            # Avoid JSON escaping large logs on every append. Both the tool
            # metadata and exact UTF-8 length are covered by the digest.
            payload = m["content"].encode()
            h.update(compact(dict(m, content=len(payload))).encode())
            h.update(payload)
        else:
            h.update(compact(m).encode())
        if i in ends:
            result[i] = h.digest()
    return result


@dataclass(frozen=True)
class Cut:
    end: int
    digest: bytes
    rounds: int
    ranges: tuple = field(default=(), repr=False)
    trim_end: int = 0


class ToolWindows:
    """Pin previous cuts on append. Any changed prefix invalidates its cut."""

    def __init__(self, *, eager=False, select=observations):
        self.cuts = OrderedDict()
        self.eager = eager  # reference for paired measurements
        self.select = select

    def clear(self):
        self.cuts.clear()

    def plan(self, turn, policy, encode, *, anchor=False, resume=None):
        groups = exchanges(turn.messages)
        if turn.images or not groups:
            return encode(turn.messages), {}, None
        names = requested_names(turn.messages) if policy.keep_symbols else None
        locations = requested_lines(turn.messages) if policy.keep_symbols else None
        sources = {}
        if locations:
            for group in groups:
                sources.update(zip(group, turn.messages[group.start - 1]["tool_calls"], strict=True))
        # The most recent complete group is protected, even if the next call is partial.
        end = groups[-2].stop if len(groups) > 1 else 0
        ends = {size for scope, size, _ in self.cuts if scope == turn.scope and size <= end}
        digests = prefix_ids(turn, ends)
        old = None
        for size in sorted(ends, reverse=True):
            old = self.cuts.get((turn.scope, size, digests[size]))
            if old:
                break
        restored = False
        if old is None and end and resume is not None:
            old = resume(turn, {group.stop for group in groups[:-1]})
            restored = old is not None
        if old and old.trim_end and not policy.trim_excerpts:
            # A custom cursor source must never enable additional elision.
            old = None
        # Positions are advisory. Use them only after checking the whole
        # prefix. Keep planning side-effect free on rejected requests.
        ranges = dict(old.ranges) if old else {}
        msgs = list(turn.messages)
        stats = dict(excerpts=0, compacted=0, elided_bytes=0, compact_round=old.rounds if old else 0)

        def locate(i, raw):
            cited = source_lines(raw, sources[i], locations) if i in sources else ()
            return Excerpt.locate(raw, self.select, names, cited)

        def shrink(start, stop):
            for group in groups[:-1]:
                if group.start < start or group.stop > stop:
                    continue
                for i in group:
                    raw = msgs[i]["content"]
                    if len(raw) <= 512:
                        continue
                    index = ranges.get(i)
                    reused = index is not None
                    if index is None:
                        index = locate(i, raw)
                        if len(ranges) < 256:
                            ranges[i] = index
                    short = index.render(raw, i)
                    if short != raw:
                        if reused:
                            stats["indexed_excerpts"] = stats.get("indexed_excerpts", 0) + 1
                        stats["excerpts"] += 1
                        if index.symbol_lines:
                            stats["symbol_lines"] = stats.get("symbol_lines", 0) + index.symbol_lines
                        if index.source_lines:
                            stats["source_lines"] = stats.get("source_lines", 0) + index.source_lines
                        stats["elided_bytes"] += index.size - len(short.encode())
                        msgs[i] = dict(msgs[i], content=short)

        def trim(start, stop):
            # Only touch results already excerpted. Re-render from their
            # original bytes so earlier partial markers never accumulate.
            for group in groups[:-1]:
                if group.start < start or group.stop > stop:
                    continue
                for i in group:
                    if msgs[i] is turn.messages[i]:
                        continue
                    raw = turn.messages[i]["content"]
                    index = ranges.get(i) or locate(i, raw)
                    if not index.can_trim(raw):
                        continue
                    short = index.render(raw, i, trim=True)
                    stats["elided_bytes"] += len(msgs[i]["content"].encode()) - len(short.encode())
                    stats["trimmed_excerpts"] = stats.get("trimmed_excerpts", 0) + 1
                    msgs[i] = dict(msgs[i], content=short)

        trim_end = old.trim_end if old else 0
        if old:
            shrink(0, old.end)
            if trim_end:
                trim(0, trim_end)
            if restored:
                stats["disk_cut_restored"] = 1
                old = Cut(old.end, old.digest, old.rounds, tuple(ranges.items()), trim_end)
        ids = encode(msgs)

        def follow(tokens, cut):
            # A temporary view of original receipts. Never write it into
            # the pinned index or make an uncited sibling pay its token cost.
            other = msgs.copy()
            count = added = 0
            selected = later_lines(turn.messages, groups)
            warming = False
            requests = ()
            if policy.warm_lines:
                # A missing, stale or ambiguous path must never be replaced
                # with a guess. A real citation always has first claim.
                last = next((m for m in reversed(turn.messages) if m["role"] == "user"), None)
                requests = requested_lines([last]) if last else ()
                if last and not requests:
                    selected = early_lines(turn.messages, groups, cut.end)
                    warming = True
            for i, spans in selected.items():
                if i >= cut.end or msgs[i] is turn.messages[i]:
                    continue
                raw = turn.messages[i]["content"]
                index = ranges.get(i) or locate(i, raw)
                trim_view = i < cut.trim_end and index.can_trim(raw)
                head, tail = (48, 48) if trim_view else (144, 128)
                if len(requests) == len(selected) == 1 and all(
                    b <= head or a >= len(raw) - tail for a, b in spans
                ):
                    # The full requested span is already in the normal edges.
                    # Keep a single sparse binding in this same receipt so
                    # asking about an edge need not rewrite its prefix.
                    keep = early_lines(turn.messages, groups, cut.end).get(i, ())
                    if len(keep) == 1:
                        spans = keep
                        warming = True
                visible = _merge((*index.spans, (0, head), (len(raw) - tail, len(raw))))
                new = [(a, b) for a, b in spans if not any(s <= a and b <= e for s, e in visible)]
                if not new:
                    continue
                extended = replace(index, spans=_merge((*index.spans, *new)))
                content = extended.render(raw, i, trim=trim_view)
                if content == raw or content == msgs[i]["content"]:
                    continue
                added += len(content.encode()) - len(msgs[i]["content"].encode())
                count += len(new)
                other[i] = dict(msgs[i], content=content)
            if not count:
                return tokens
            result = encode(other)
            delta = len(result) - len(tokens)
            if len(result) > ceiling or (stats["compacted"] and delta >= stats["saved_tokens"]):
                stats["warm_deferred" if warming else "recall_deferred"] = 1
                return tokens
            if warming:
                stats.update(warmed_lines=count, warm_tokens=max(0, delta))
            else:
                stats.update(
                    recalled_lines=count,
                    recall_tokens=max(0, delta),
                    recall_suffix=len(result) - common(tokens, result),
                )
            stats["elided_bytes"] -= added
            if stats["compacted"]:
                stats["saved_tokens"] -= delta
                stats["cut_prefix"] = common(ids, result)
                stats["cut_suffix"] = len(result) - stats["cut_prefix"]
            msgs[:] = other
            return result

        def planned(tokens, cut):
            if cut and policy.follow_lines:
                tokens = follow(tokens, cut)
            if anchor:
                if cut and cut.trim_end:
                    # A later squeeze can rewrite an older excerpt before
                    # the next uncut tool. Derive its own causal fork from
                    # the original result, without moving either cursor.
                    for i in range(cut.trim_end, cut.end):
                        if msgs[i] is turn.messages[i]:
                            continue
                        raw = turn.messages[i]["content"]
                        index = ranges.get(i) or locate(i, raw)
                        if not index.can_trim(raw):
                            continue
                        short = index.render(raw, i, trim=True)
                        if short == msgs[i]["content"]:
                            continue
                        probe = msgs[:i] + [dict(msgs[i], content=short)]
                        pos = common(tokens, encode(probe))
                        if 512 <= pos < len(tokens):
                            stats["trim_anchor"] = pos
                        break
                # Locate the *next* edit in rendered token space, even if the
                # tool result is protected this turn. Never splice token IDs.
                for group in groups:
                    if cut and group.stop <= cut.end:
                        continue
                    for i in group:
                        raw = msgs[i]["content"]
                        if len(raw) <= 512:
                            continue
                        short = locate(i, raw).render(raw, i)
                        if short == raw:
                            continue
                        probe = msgs[:i] + [dict(msgs[i], content=short)]
                        pos = common(tokens, encode(probe))
                        if 0 < pos < len(tokens):
                            stats["tool_anchor"] = pos
                        return tokens, stats, cut
            return tokens, stats, cut

        # Reserve the configured output even on count-only requests. Compact
        # in batches before the hard limit instead of changing one item per turn.
        ceiling = policy.context - policy.output
        trigger = compact_at(policy.context, policy.output)
        # The latest full group and the two most recent earlier groups
        # are protected from second-stage shortening, including parallel calls.
        target = groups[-4].stop if policy.trim_excerpts and len(groups) >= 4 else 0
        advance = not old or old.end < end
        if end and len(ids) >= trigger and (advance or target > trim_end and len(ids) > ceiling):
            prior = stats.copy()
            before = msgs.copy()
            if advance:
                shrink(old.end if old else 0, end)
            smaller = encode(msgs) if stats["excerpts"] > prior["excerpts"] else ids
            if target > trim_end and min(len(ids), len(smaller)) > ceiling:
                saved_stats, saved_messages = stats.copy(), msgs.copy()
                trim(trim_end, target)
                count = stats.get("trimmed_excerpts", 0)
                if count > saved_stats.get("trimmed_excerpts", 0):
                    reduced = encode(msgs)
                    if len(reduced) < min(len(ids), len(smaller)):
                        stats["trim_saved"] = min(len(ids), len(smaller)) - len(reduced)
                        smaller, trim_end = reduced, target
                    else:
                        stats, msgs = saved_stats, saved_messages
            if len(smaller) < len(ids):
                prefix = common(ids, smaller)
                saved = len(ids) - len(smaller)
                suffix = len(smaller) - prefix
                if not self.eager and len(ids) <= ceiling and saved < max(ceiling - trigger, suffix):
                    # Avoid rebuilding a suffix larger than the space saved.
                    stats, msgs = prior, before
                    stats["cut_deferred"] = 1
                    return planned(ids, old)
                stats.update(compacted=1, saved_tokens=saved, cut_prefix=prefix, cut_suffix=suffix)
                stats["compact_round"] += 1
                digest = digests.get(end) or prefix_ids(turn, {end})[end]
                cut = Cut(end, digest, stats["compact_round"], tuple(ranges.items()), trim_end)
                return planned(smaller, cut)
            stats, msgs = prior, before
        return planned(ids, old)

    def commit(self, scope, cut):
        # A short side request or handoff can share a session name. It
        # must not erase the cursor of a paused, much longer branch.
        if not cut:
            return
        key = (scope, cut.end, cut.digest)
        self.cuts[key] = cut
        self.cuts.move_to_end(key)
        # At most the active branch plus eight parked branches per scope.
        siblings = [k for k in self.cuts if k[0] == scope]
        for stale in siblings[:-9]:
            del self.cuts[stale]
        while len(self.cuts) > 32:
            self.cuts.popitem(last=False)
