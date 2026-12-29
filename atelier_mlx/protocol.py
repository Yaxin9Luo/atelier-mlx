"""The supported Messages, Chat Completions and stateless Responses subsets.

Only the calling agent can execute tools. No remote media, file reads, or
server-side conversation retrieval are part of the inference contract.
"""

from __future__ import annotations

import base64
import json
import math
import re
import secrets
from dataclasses import dataclass, field

from . import calls
from .config import safe_name
from .modes import mode_for

MESSAGE = "/v1/messages"
COUNT = MESSAGE + "/count_tokens"
CHAT = "/v1/chat/completions"
RESPONSES = "/v1/responses"
PATHS = {MESSAGE, COUNT, CHAT, RESPONSES}
IMAGE = "<|vision_start|><|image_pad|><|vision_end|>"
MAX_MEDIA = 32
MAX_BODY = 24 * 1024**2
TOOL = re.compile(r"[a-zA-Z0-9_.:-]{1,128}")
CALL = re.compile(r"<tool_call>(.*?)</tool_call>", re.S)


class Invalid(ValueError):
    pass


class ContextFull(Invalid):
    """A caller may recover by reducing the history or output budget."""


def check(ok, message):
    if not ok:
        raise Invalid(message)


def integer(value, lo, hi):
    check(type(value) is int and lo <= value <= hi, "Integer argument outside supported range")
    return value


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def strict_json(raw):
    def invalid_number(_):
        raise Invalid("Invalid JSON number")

    def unique(pairs):
        data = dict(pairs)
        if len(data) != len(pairs):
            raise Invalid("Duplicate key in JSON object")
        return data

    data = json.loads(raw, parse_constant=invalid_number, object_pairs_hook=unique)
    if "\\ud" in raw.lower():
        compact(data).encode("utf-8")
    return data


def blocks(value):
    if isinstance(value, str):
        return [{"type": "text", "text": value}]
    if value is None:
        return []
    check(isinstance(value, list) and all(isinstance(x, dict) for x in value), "Expected content blocks")
    return value


def media(block):
    if block["type"] == "image":
        item = block["source"]
        check(item["type"] == "base64", "Use base64 image data only")
    else:
        url = block["image_url"]
        if isinstance(url, dict):
            url = url["url"]
        header, _, data = url.partition(",")
        check(header.startswith("data:") and header.endswith(";base64"), "Remote images are disabled")
        item = dict(type="base64", media_type=header[5:-7], data=data)
    check(item["media_type"] in ("image/png", "image/jpeg", "image/webp"), "Expected PNG, JPEG or WebP")
    check(0 < len(item["data"]) <= 12 * 1024**2, "Image too large or empty")
    base64.b64decode(item["data"], validate=True)
    return item


def line(value):
    check(isinstance(value, str), "Expected text")
    check(not any(x in value for x in ("<|image_pad|>", "<|video_pad|>")), "Reserved media token")
    return value


def text_blocks(value, images=None):
    parts = []
    for item in blocks(value):
        kind = item["type"]
        if kind in ("text", "input_text", "output_text"):
            parts.append(line(item["text"]))
        elif images is not None and kind in ("image", "input_image", "image_url"):
            check(len(images) < MAX_MEDIA, "Too many images")
            images.append(media(item))
            parts.append(IMAGE)
        else:
            raise Invalid("Unsupported content block")
    return "\n".join(parts)


def toolname(name):
    check(isinstance(name, str) and TOOL.fullmatch(name), "Invalid function name")
    return name


def function(obj):
    args = obj.get("arguments", obj.get("input", {}))
    if isinstance(args, str):
        args = strict_json(args)
    check(isinstance(args, dict), "Expected tool argument object")
    return dict(type="function", function=dict(name=toolname(obj["name"]), arguments=args))


def qualified(namespace, name):
    return (
        toolname(toolname(namespace) + "__" + toolname(name))
        if namespace is not None
        else toolname(name)
    )


def tools_for(body, route):
    # Qwen has a flat function name space. Keep the reversible mapping out of the
    # rendered prompt and reject ambiguous declarations, including collisions.
    tools = []
    seen = set()
    for entry in body.get("tools") or []:
        grouped = entry.get("type") == "namespace"
        check(not grouped or route == RESPONSES, "Namespaces require Responses")
        namespace = toolname(entry["name"]) if grouped else None
        group_text = line(entry.get("description") or "") if grouped else ""
        for item in entry["tools"] if grouped else [entry]:
            check(
                item.get("type", "function") == "function"
                or (route in (MESSAGE, COUNT) and item.get("type") == "custom"),
                "Only function tools are supported",
            )
            fn = item.get("function", item)
            args = fn.get("parameters", fn.get("input_schema", {}))
            check(isinstance(args, dict), "Expected a function schema")
            name = qualified(namespace, fn["name"])
            check(name not in seen, "Duplicate tool name")
            seen.add(name)
            check(len(tools) < 512, "Too many tools")
            description = line(fn.get("description") or "")
            if grouped and group_text:
                description = group_text + "\n" + description
            tool = dict(
                type="function", function=dict(name=name, description=description, parameters=args)
            )
            if grouped:
                tool["binding"] = (namespace, fn["name"])
            tools.append(tool)
    choice = body.get("tool_choice", "auto")
    if isinstance(choice, dict):
        choice = choice.get("type", "auto")
    check(choice in (None, "none", "auto"), "Forced function selection is unsupported")
    return [] if choice == "none" else tools


def _join_tools(messages, images):
    """Qwen's tool template pairs by order, while clients can return by ID.

    Only permute a contiguous group of results. Its media must travel with
    the result that owns it. Never carry protocol-specific IDs into a prefix.
    """
    for i, msg in enumerate(messages):
        order = msg.pop("_calls", None)
        if not order:
            continue
        start = i + 1
        stop = start
        while stop < len(messages) and messages[stop]["role"] == "tool":
            stop += 1
        if stop == start:
            # A count probe can end at an unanswered call.
            continue
        group = messages[start:stop]
        replies = [m["_reply"] for m in group]
        # Legacy single results do not always have both IDs. Entirely
        # positional batches are also legal. A partially keyed batch is not.
        if len(order) == len(replies) == 1 and None in (order[0], replies[0]):
            continue
        if all(k is None for k in order + replies):
            check(len(replies) == len(order), "Wrong number of positional tool results")
            continue
        check(
            len(replies) == len(order)
            and all(isinstance(k, str) and k for k in order + replies)
            and len(set(order)) == len(order)
            and set(replies) == set(order),
            "Missing, duplicate or unmatched tool result",
        )
        if replies == order:
            continue
        by_id = dict(zip(replies, group, strict=True))
        ordered = [by_id[k] for k in order]
        lo, hi = group[0]["_media"][0], group[-1]["_media"][1]
        if hi > lo:
            images[lo:hi] = [image for m in ordered for image in images[slice(*m["_media"])]]
        messages[start:stop] = ordered
    for msg in messages:
        if msg["role"] == "tool":
            del msg["_reply"], msg["_media"]


def failed_rounds(messages):
    """Count only complete trailing batches with every receipt marked as an error."""
    end = len(messages)
    count = 0
    while end and messages[end - 1]["role"] == "tool" and count < 64:
        start = end
        while start and messages[start - 1]["role"] == "tool":
            if not messages[start - 1].get("_failed"):
                return count
            start -= 1
        if not start or messages[start - 1]["role"] != "assistant":
            return count
        if len(messages[start - 1].get("tool_calls", ())) != end - start:
            return count
        count += 1
        end = start - 1
    return count


def tool_repeats(messages):
    """Count the run at the tip of this text history, never across user turns.

    Compare complete ordered batches after matching result IDs. Read-only
    polling can be intentional. An exact round additionally requires identical
    visible assistant text and tool results. Never keep messages or arguments.
    """
    end = len(messages)
    first = None
    count = identical = 0
    while end and messages[end - 1]["role"] == "tool" and count < 64:
        start = end - 1
        while start and messages[start - 1]["role"] == "tool":
            start -= 1
        if not start:
            break
        msg = messages[start - 1]
        calls = msg.get("tool_calls")
        if msg["role"] != "assistant" or not calls or len(calls) != end - start:
            break
        if first is None and (start < 3 or messages[start - 2]["role"] != "tool"):
            # The normal, single-batch case can contain an entire file edit.
            # Do not serialize the payload just to discover no predecessor.
            break
        # JSON equality distinguishes booleans from numbers. A different
        # argument serialization is deliberately treated as new work.
        key = compact(calls)
        results = messages[start:end]
        if first is None:
            first = (key, msg["content"], results)
        elif key != first[0]:
            break
        if identical == count and msg["content"] == first[1] and results == first[2]:
            identical += 1
        count += 1
        end = start - 1
    return (count if count > 1 else 0, identical if identical > 1 else 0)


def normalized(route, body, *, receipt_stats=None):
    system = body.get("instructions") if route == RESPONSES else body.get("system")
    seq = body["input"] if route == RESPONSES else body["messages"]
    if route == RESPONSES and isinstance(seq, str):
        seq = [{"role": "user", "content": seq}]
    check(isinstance(seq, list) and 0 < len(seq) <= 10000, "Expected a nonempty message list")
    msgs = []
    images = []
    errors = 0

    def result(identifier, content, failed=False):
        nonlocal errors
        start = len(images)
        text = text_blocks(content, images)
        check(type(failed) is bool, "Expected a boolean tool error flag")
        if failed:
            errors += 1
            # The local Qwen template renders only tool content. Preserve
            # the host's failure bit in that same (untrusted) role.
            text = "[tool_result is_error=true]\n" + text
        msg = dict(role="tool", content=text, _reply=identifier, _media=(start, len(images)))
        if failed:
            msg["_failed"] = True
        msgs.append(msg)

    if system:
        msgs.append(dict(role="system", content=text_blocks(system)))
    for item in seq:
        kind = item.get("type")
        if route == RESPONSES and kind == "function_call":
            call = function(dict(item, name=qualified(item.get("namespace"), item["name"])))
            if msgs and msgs[-1]["role"] == "assistant":
                msgs[-1].setdefault("tool_calls", []).append(call)
                msgs[-1].setdefault("_calls", []).append(item.get("call_id"))
            else:
                msgs.append(
                    dict(role="assistant", content="", tool_calls=[call], _calls=[item.get("call_id")])
                )
            continue
        if route == RESPONSES and kind == "function_call_output":
            result(item.get("call_id"), item["output"])
            continue
        if route == RESPONSES and kind == "reasoning":
            continue
        role = item["role"]
        if role == "developer":
            role = "system"
        check(role in ("system", "assistant", "user", "tool"), "Unsupported role")
        content = blocks(item.get("content"))
        if role == "tool":
            result(item.get("tool_call_id"), content)
        elif role == "assistant":
            calls = [function(b) for b in content if b.get("type") == "tool_use"]
            calls.extend(function(c["function"]) for c in (item.get("tool_calls") or []))
            msg = dict(
                role=role,
                content=text_blocks(
                    [
                        b
                        for b in content
                        if b["type"] not in ("tool_use", "thinking", "redacted_thinking")
                    ]
                ),
            )
            if calls:
                msg["tool_calls"] = calls
                msg["_calls"] = [b.get("id") for b in content if b.get("type") == "tool_use"]
                msg["_calls"].extend(c.get("id") for c in (item.get("tool_calls") or []))
            msgs.append(msg)
        else:
            pending = []
            for b in content:
                if b["type"] == "tool_result" and role == "user":
                    if pending:
                        msgs.append(dict(role=role, content=text_blocks(pending, images)))
                        pending = []
                    result(b.get("tool_use_id"), b.get("content"), b.get("is_error", False))
                else:
                    pending.append(b)
            if pending or not content:
                msgs.append(
                    dict(role=role, content=text_blocks(pending, images if role != "system" else None))
                )
    check(any(m["role"] == "user" for m in msgs), "Expected at least one user turn")
    _join_tools(msgs, images)
    if receipt_stats is not None and not images and route != COUNT:
        # Before dropping the flag distinguish an actual failure from a
        # successful result whose text happens to contain the same marker.
        receipt_stats["repeated_batches"], receipt_stats["identical_rounds"] = tool_repeats(msgs)
        if errors and route == MESSAGE:
            receipt_stats["failed_rounds"] = failed_rounds(msgs)
    if errors:
        for msg in msgs:
            msg.pop("_failed", None)
    if receipt_stats is not None and route in (MESSAGE, COUNT):
        # Count explicit client flags only. A file can contain the exact
        # error marker and histories can be replayed on multiple requests.
        receipt_stats["tool_errors"] = errors
    return standard_messages(msgs), tools_for(body, route), images


@dataclass
class Turn:
    messages: list
    tools: list
    images: list
    mode: str
    cap: int
    temp: float
    top_p: float
    seed: int
    scope: str
    stream: bool = False
    usage: bool = False
    preflight: bool = False
    next_tokens: int = 0
    # Observability only. Identical rendered inputs across protocols remain
    # equivalent even if one transport doesn't supply a failure bit.
    tool_errors: int | None = field(default=None, compare=False)
    repeated_batches: int = field(default=0, compare=False)
    identical_rounds: int = field(default=0, compare=False)
    failed_rounds: int = field(default=0, compare=False)


def parse(route, body, spec, plan, default="off", scope="local"):
    try:
        check(isinstance(body, dict) and route in PATHS, "Expected a JSON request")
        check(body.get("model", spec.alias) in (spec.alias, "local"), "Unknown model alias")
        check(
            not body.get("previous_response_id") and not body.get("conversation"),
            "Send the full history",
        )
        check(not body.get("store"), "Response storage is disabled")
        preflight = body.get("atelier_preflight", False)
        check(
            type(preflight) is bool and (not preflight or route == COUNT),
            "Preflight is only for counting",
        )
        check(preflight or "atelier_next_tokens" not in body, "Next-turn estimates require preflight")
        growth = integer(body.get("atelier_next_tokens", 0), 0, 2**31 - 1)
        check(
            not any(
                body.get(k)
                for k in ("stop", "stop_sequences", "logprobs", "response_format", "logit_bias")
            ),
            "Unsupported generation option",
        )
        integer(body.get("n", 1), 1, 1)
        check(type(body.get("stream", False)) is bool, "Expected boolean stream")
        for key in ("temperature", "top_p"):
            value = body.get(key, 0.5)
            check(
                type(value) in (float, int) and math.isfinite(value),
                "Expected a finite sampling parameter",
            )
        temp = body.get("temperature", 0.5)
        top_p = body.get("top_p", 0.91)
        check(0 <= temp <= 2 and 0 < top_p <= 1, "Invalid temperature or top_p")
        mode = mode_for(body, default)
        check(spec.vision or mode == "off", "This text model uses non-thinking mode")
        receipt_stats = {}
        msgs, tools, imgs = normalized(route, body, receipt_stats=receipt_stats)
        check(spec.vision or not imgs, "Images require a vision model")
        cap = body.get(
            "max_tokens",
            body.get("max_completion_tokens", body.get("max_output_tokens", min(1024, plan.output))),
        )
        if route == COUNT and not preflight:
            cap = 1
        return Turn(
            msgs,
            tools,
            imgs,
            mode,
            integer(cap, 1, 2**31 - 1 if preflight else plan.output),
            temp,
            top_p,
            integer(body.get("seed", 8482), 0, 2**32 - 1),
            safe_name(scope),
            body.get("stream", False),
            bool((body.get("stream_options") or {}).get("include_usage")),
            preflight,
            growth,
            **receipt_stats,
        )
    except Invalid:
        raise
    except (
        KeyError,
        AttributeError,
        IndexError,
        TypeError,
        ValueError,
        OverflowError,
        RecursionError,
    ) as e:
        raise Invalid("Invalid request fields, media or thinking settings") from e


def extract(text, tools):
    """Convert only complete, declared calls. Unrecognized syntax stays text."""
    names = {t["function"]["name"]: t.get("binding") for t in tools}
    schemas = {t["function"]["name"]: t["function"].get("parameters", {}) for t in tools}
    cursor = 0
    parts = []
    for match in CALL.finditer(text) if names else ():
        raw = match[1].strip()
        try:
            if raw.startswith("{"):
                obj = strict_json(raw)
                check(not ("input" in obj and "arguments" in obj), "Ambiguous arguments")
            else:
                obj = calls.parse_tags(raw, schemas, strict_json)
            fn = function(obj)["function"]
            if fn["name"] not in names:
                continue
            calls.validate(fn["arguments"], schemas[fn["name"]])
            compact(fn["arguments"]).encode("utf-8")
        except (
            ValueError,
            ImportError,
            KeyError,
            TypeError,
            AttributeError,
            OverflowError,
            RecursionError,
            IndexError,
            SyntaxError,
        ):
            continue
        if prefix := text[cursor : match.start()]:
            parts.append(dict(type="text", text=prefix))
        parts.append(
            dict(
                type="tool_use",
                name=fn["name"],
                id="call_" + secrets.token_hex(10),
                input=fn["arguments"],
            )
        )
        if binding := names[fn["name"]]:
            parts[-1]["namespace"], parts[-1]["name"] = binding
        cursor = match.end()
    if text[cursor:]:
        parts.append(dict(type="text", text=text[cursor:]))
    return parts


class Visible:
    """Forward incremental answer text while withholding private reasoning and tool syntax."""

    def __init__(self, mode, tools, emit):
        self.emitting = emit
        self.pending = ""
        self.text = []
        self.hidden = mode != "off"
        self.tail = None
        self.interrupted = False
        self.tools = tools

    def add(self, s, final=False):
        self.pending += s
        while self.pending:
            watch_tool = self.tools and self.tail is None
            marks = (
                ("</think>",)
                if self.hidden
                else (("<think>", "<tool_call>") if watch_tool else ("<think>",))
            )
            at, which = min(
                ((self.pending.index(m), m) for m in marks if m in self.pending), default=(-1, "")
            )
            if at < 0:
                keep = (
                    0
                    if final
                    else max(
                        (i for m in marks for i in range(1, len(m)) if self.pending.endswith(m[:i])),
                        default=0,
                    )
                )
                at = len(self.pending) - keep
            if not self.hidden and at:
                if self.tail is None:
                    self.emitting(self.pending[:at])
                    self.text.append(self.pending[:at])
                else:
                    self.tail.append(self.pending[:at])
            self.pending = self.pending[at:]
            if not which:
                break
            if which == "<tool_call>":
                self.tail = [which]
            else:
                if self.tail is not None and which == "<think>" and not self.interrupted:
                    # Filtering inside arguments must never concatenate two
                    # halves of a string and turn it into a different edit.
                    seen = "".join(self.tail)
                    self.interrupted = seen.rfind("<tool_call>") > seen.rfind("</tool_call>")
                self.hidden = which == "<think>"
            self.pending = self.pending[len(which) :]

    def finish(self, *, limited=False):
        self.add("", True)
        out = []
        if self.text:
            out.append(dict(type="text", text="".join(self.text)))
        if self.tail is not None:
            tail = "".join(self.tail)
            # Never execute the first edit of an incomplete parallel batch.
            # A length stop cannot certify that the last call was final.
            proposed = [] if limited or self.interrupted else extract(tail, self.tools)
            count = sum(p["type"] == "tool_use" for p in proposed)
            if count and count == tail.count("<tool_call>") == tail.count("</tool_call>"):
                out.extend(proposed)
            else:
                out.append(dict(type="text", text=tail))
        return out


def standard_messages(msgs):
    """Coalesce the initial system messages exactly as before. Preserve later ones
    where the CLI issued them, separate from user messages and tool data."""
    split = next((i for i, m in enumerate(msgs) if m["role"] != "system"), len(msgs))
    prefix = msgs[:split]
    system = [m["content"] for m in prefix if m["role"] == "system"]
    return ([dict(role="system", content="\n".join(system))] if system else []) + msgs[split:]


def qwen_tokens(tok, msgs, tools, mode, *, encoding=None):
    """Use the checkpoint template, extending only its unsupported mid-turn system case.
    The system text and role remain intact. Never insert instructions, strip them,
    or move messages added late to the front of the conversation.
    """
    opts = dict(
        tools=[{"type": "function", "function": t["function"]} for t in tools] or None,
        tokenize=encoding is None,
        add_generation_prompt=True,
        enable_thinking=mode != "off",
        reasoning_effort=mode,
    )
    if any(m["role"] == "system" for m in msgs[1:]):
        template = tok.chat_template
        error = "{{- raise_exception('System message must be at the beginning.') }}"
        if not isinstance(template, str):
            raise ValueError("Unknown Qwen template")
        if '(message.role == "system" and not loop.first)' not in template:
            if template.count(error) != 1:
                raise ValueError("Unknown Qwen template")
            opts["chat_template"] = template.replace(
                error, "{{- '<|im_start|>system\\n' + content + '<|im_end|>\\n' }}"
            )
    rendered = tok.apply_chat_template(msgs, **opts)
    return list(rendered) if encoding is None else encoding(rendered)
