"""Opt-in compaction of *completed* text tool results.

The client is the source of truth. A window retains one digest and a cursor,
never a transcript, tool output, model-generated summary or file content.
"""

from __future__ import annotations

import hashlib
import re
from collections import OrderedDict
from dataclasses import dataclass

from .cache import common
from .protocol import compact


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
    # Logical full-attention payload at this input length. A group of 64
    # packed values also stores a 16-bit affine scale and a 16-bit bias.
    bits = policy.kv_bits
    stride = spec.kv_bytes if bits == 16 else spec.kv_bytes * (64 * bits + 32) // 1024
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
        )
    return report


# Retain an error/validation line even when buried in the middle of a build log.
EVIDENCE = re.compile(
    r"(?im)^[^\n]{0,96}?\b(?:failure|failed|error|assertionerror|traceback|passed|exit code|"
    r"warning|exception|decision|requirement)\b[^\n]{0,96}"
)


def receipt(text, position):
    """Remain in the tool role. The digest identifies the original, not its meaning."""
    if len(text) <= 512:
        return text
    data = text.encode("utf-8")
    digest = hashlib.sha256(data).hexdigest()[:16]
    head, tail = text[:144], text[-128:]
    evidence = EVIDENCE.search(text, len(head), len(text) - len(tail))
    marker = f"[Atelier tool excerpt #{position} · {len(data)} bytes · sha256 {digest} · partial]"
    pieces = [marker, head, "…"]
    if evidence:
        pieces.extend((evidence[0][:160], "…"))
    pieces.append(tail)
    short = "\n".join(pieces)
    return short if len(short.encode("utf-8")) < len(data) else text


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


def prefix_id(turn, end):
    h = hashlib.sha256()
    h.update(compact([turn.mode, turn.tools]).encode())
    for m in turn.messages[:end]:
        h.update(b"\0")
        h.update(compact(m).encode())
    return h.digest()


@dataclass(frozen=True)
class Cut:
    end: int
    digest: bytes
    rounds: int


class ToolWindows:
    """Pin previous cuts on append. Any changed prefix invalidates its cut."""

    def __init__(self, *, eager=False):
        self.cuts = OrderedDict()
        self.eager = eager  # reference for paired measurements

    def clear(self):
        self.cuts.clear()

    def plan(self, turn, policy, encode, *, anchor=False):
        groups = exchanges(turn.messages)
        if turn.images or not groups:
            return encode(turn.messages), {}, None
        # The most recent complete group is protected, even if the next call is partial.
        end = groups[-2].stop if len(groups) > 1 else 0
        old = self.cuts.get(turn.scope)
        if old and (old.end > end or prefix_id(turn, old.end) != old.digest):
            old = None
        msgs = list(turn.messages)
        stats = dict(excerpts=0, compacted=0, elided_bytes=0, compact_round=old.rounds if old else 0)

        def shrink(start, stop):
            for group in groups[:-1]:
                if group.start < start or group.stop > stop:
                    continue
                for i in group:
                    raw = msgs[i]["content"]
                    short = receipt(raw, i)
                    if short != raw:
                        stats["excerpts"] += 1
                        stats["elided_bytes"] += len(raw.encode()) - len(short.encode())
                        msgs[i] = dict(msgs[i], content=short)

        if old:
            shrink(0, old.end)
        ids = encode(msgs)

        def planned(tokens, cut):
            if anchor:
                # Locate the *next* edit in rendered token space, even if the
                # tool result is protected this turn. Never splice token IDs.
                for group in groups:
                    if cut and group.stop <= cut.end:
                        continue
                    for i in group:
                        raw = msgs[i]["content"]
                        short = receipt(raw, i)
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
        trigger = ceiling * 4 // 5
        if end and len(ids) >= trigger and (not old or old.end < end):
            prior = stats.copy()
            before = msgs.copy()
            shrink(old.end if old else 0, end)
            if stats["excerpts"] > prior["excerpts"]:
                smaller = encode(msgs)
                if len(smaller) < len(ids):
                    prefix = common(ids, smaller)
                    saved = len(ids) - len(smaller)
                    suffix = len(smaller) - prefix
                    if not self.eager and len(ids) <= ceiling and saved < max(ceiling - trigger, suffix):
                        # Rewriting early tool results invalidates everything
                        # after them on a causal decoder. If the original fits,
                        # wait until one cut buys at least the 20% reserve and
                        # covers the length of the rewritten tail. Always
                        # attempt a beneficial cut above the input ceiling.
                        stats, msgs = prior, before
                        stats["cut_deferred"] = 1
                        return planned(ids, old)
                    stats.update(
                        compacted=1,
                        saved_tokens=saved,
                        cut_prefix=prefix,
                        cut_suffix=suffix,
                    )
                    stats["compact_round"] += 1
                    return planned(smaller, Cut(end, prefix_id(turn, end), stats["compact_round"]))
                stats = prior
                msgs = before
        return planned(ids, old)

    def commit(self, scope, cut):
        self.cuts.pop(scope, None)
        if cut:
            self.cuts[scope] = cut
            while len(self.cuts) > 32:
                self.cuts.popitem(last=False)
