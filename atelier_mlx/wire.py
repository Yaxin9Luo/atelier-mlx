"""Small, explicit HTTP response formats. Keep tokens out of the event journal."""

from __future__ import annotations

import secrets
import time

from .protocol import CHAT, MESSAGE, RESPONSES, compact


def error_body(route, code, *, failed_tools=False):
    names = {
        400: ("invalid_request_error", "Invalid or unsupported request"),
        401: ("authentication_error", "Local credentials required"),
        403: ("permission_error", "Loopback clients only"),
        404: ("not_found_error", "Unknown path"),
        411: ("invalid_request_error", "Send a Content-Length"),
        413: ("request_too_large", "Request too large"),
        422: (
            "invalid_request_error",
            "Repeated identical tool rounds reached the local limit. Review the tool results or send a new instruction.",
        ),
        429: ("rate_limit_error", "Queue full or system memory under pressure"),
        503: ("overloaded_error", "Local model unavailable"),
    }
    name, message = names.get(code, ("api_error", "Local inference failed"))
    if code == 422 and failed_tools:
        message = (
            "Every tool failed for consecutive rounds at the configured local limit. "
            "Check tool access or send new instructions before retrying."
        )
    obj = {"error": dict(type=name, message=message)}
    if route in (MESSAGE, MESSAGE + "/count_tokens"):
        obj["type"] = "error"
    return obj


def to_call(p):
    return dict(
        id=p["id"], type="function", function=dict(name=p["name"], arguments=compact(p["input"]))
    )


def usage(stats, route):
    n, out = stats["input"], stats["output"]
    if route == MESSAGE:
        return dict(input_tokens=n, output_tokens=out)
    if route == CHAT:
        return dict(
            prompt_tokens=n,
            completion_tokens=out,
            total_tokens=n + out,
            prompt_tokens_details=dict(cached_tokens=stats.get("reused", 0)),
        )
    return dict(
        input_tokens=n,
        output_tokens=out,
        total_tokens=n + out,
        input_tokens_details=dict(cached_tokens=stats.get("reused", 0)),
    )


class Wire:
    def __init__(self, route, model, include_usage=False):
        self.route = route
        self.model = model
        self.include_usage = include_usage
        self.created = int(time.time())
        self.id = {MESSAGE: "msg_", CHAT: "chatcmpl-", RESPONSES: "resp_"}[route] + secrets.token_hex(10)
        self.message_id = "msg_" + self.id[5:]
        self.sent = False
        self.sequence = 0

    def _chat(self, delta, reason=None):
        return dict(
            id=self.id,
            object="chat.completion.chunk",
            created=self.created,
            model=self.model,
            choices=[dict(index=0, delta=delta, finish_reason=reason)],
        )

    def _response(self, items, status, stats=None):
        return dict(
            id=self.id,
            object="response",
            created_at=self.created,
            status=status,
            model=self.model,
            error=None,
            output=items,
            usage=usage(stats, self.route) if stats else None,
            incomplete_details=dict(reason="max_output_tokens") if status == "incomplete" else None,
        )

    def _item(self, p, progress=False):
        status = "in_progress" if progress else "completed"
        if p["type"] == "tool_use":
            return dict(
                type="function_call",
                id="fc_" + p["id"],
                call_id=p["id"],
                name=p["name"],
                arguments="" if progress else compact(p["input"]),
                **({"namespace": p["namespace"]} if "namespace" in p else {}),
                status=status,
            )
        return dict(
            type="message",
            id=self.message_id,
            role="assistant",
            status=status,
            content=[] if progress else [dict(type="output_text", text=p["text"], annotations=[])],
        )

    def _resp_parts(self, parts):
        # A single output message precedes any function calls.
        out = [self._item(p) for p in parts if p["type"] == "tool_use"]
        text = "".join(p["text"] for p in parts if p["type"] == "text")
        return ([self._item(dict(type="text", text=text))] if text else []) + out

    def reason(self, result):
        tool = any(p["type"] == "tool_use" for p in result.parts)
        limited = result.finish == "length" and not tool
        if self.route == MESSAGE:
            return "tool_use" if tool else ("max_tokens" if limited else "end_turn")
        return "tool_calls" if tool else ("length" if limited else "stop")

    def response(self, result):
        why = self.reason(result)
        if self.route == MESSAGE:
            return dict(
                id=self.id,
                type="message",
                role="assistant",
                model=self.model,
                content=result.parts,
                stop_reason=why,
                stop_sequence=None,
                usage=usage(result.stats, self.route),
            )
        if self.route == RESPONSES:
            return self._response(
                self._resp_parts(result.parts),
                "incomplete" if why == "length" else "completed",
                result.stats,
            )
        text = "".join(p["text"] for p in result.parts if p["type"] == "text")
        calls = [to_call(p) for p in result.parts if p["type"] == "tool_use"]
        msg = {"role": "assistant", "content": text or (None if calls else "")}
        if calls:
            msg["tool_calls"] = calls
        return dict(
            id=self.id,
            model=self.model,
            created=self.created,
            object="chat.completion",
            choices=[dict(index=0, message=msg, finish_reason=why)],
            usage=usage(result.stats, self.route),
        )

    def event(self, name, **kwargs):
        obj = dict(type=name, **kwargs)
        if self.route == RESPONSES:
            obj["sequence_number"] = self.sequence
            self.sequence += 1
        return name, obj

    def start(self, n):
        if self.route == MESSAGE:
            yield self.event(
                "message_start",
                message=dict(
                    id=self.id,
                    type="message",
                    role="assistant",
                    model=self.model,
                    content=[],
                    stop_reason=None,
                    stop_sequence=None,
                    usage=dict(input_tokens=n, output_tokens=0),
                ),
            )
        elif self.route == CHAT:
            yield None, self._chat({"role": "assistant", "content": ""})
        else:
            for name in ("response.created", "response.in_progress"):
                yield self.event(name, response=self._response([], "in_progress"))

    def text(self, segment):
        if not segment:
            return
        if self.route == MESSAGE:
            if not self.sent:
                yield self.event(
                    "content_block_start", index=0, content_block=dict(type="text", text="")
                )
            yield self.event("content_block_delta", index=0, delta=dict(type="text_delta", text=segment))
        elif self.route == CHAT:
            yield None, self._chat({"content": segment})
        else:
            if not self.sent:
                yield self.event(
                    "response.output_item.added", output_index=0, item=self._item({"type": "text"}, True)
                )
                yield self.event(
                    "response.content_part.added",
                    item_id=self.message_id,
                    output_index=0,
                    content_index=0,
                    part=dict(type="output_text", text="", annotations=[]),
                )
            yield self.event(
                "response.output_text.delta",
                item_id=self.message_id,
                output_index=0,
                content_index=0,
                delta=segment,
            )
        self.sent = True

    def end(self, result):
        why = self.reason(result)
        offset = int(self.sent)
        parts = result.parts[offset:]
        if self.route == MESSAGE:
            if self.sent:
                yield self.event("content_block_stop", index=0)
            for i, p in enumerate(parts, offset):
                tool = p["type"] == "tool_use"
                blank = {**p, "input": {}} if tool else {"type": "text", "text": ""}
                yield self.event("content_block_start", index=i, content_block=blank)
                delta = (
                    dict(type="input_json_delta", partial_json=compact(p["input"]))
                    if tool
                    else dict(type="text_delta", text=p["text"])
                )
                yield self.event("content_block_delta", index=i, delta=delta)
                yield self.event("content_block_stop", index=i)
            yield self.event(
                "message_delta",
                delta=dict(stop_reason=why, stop_sequence=None),
                usage=dict(output_tokens=result.stats["output"]),
            )
            yield self.event("message_stop")
        elif self.route == CHAT:
            n = 0
            for p in parts:
                if p["type"] == "tool_use":
                    yield None, self._chat({"tool_calls": [dict(index=n, **to_call(p))]})
                    n += 1
                else:
                    yield from self.text(p["text"])
            yield None, self._chat({}, why)
            if self.include_usage:
                yield None, dict(self._chat({}), choices=[], usage=usage(result.stats, self.route))
            yield None, "[DONE]"
        else:
            for p in parts:
                if p["type"] == "text":
                    yield from self.text(p["text"])
            reply = self.response(result)
            for i, item in enumerate(reply["output"]):
                meta = dict(item_id=item["id"], output_index=i)
                if item["type"] == "message":
                    part = item["content"][0]
                    yield self.event(
                        "response.output_text.done", **meta, content_index=0, text=part["text"]
                    )
                    yield self.event("response.content_part.done", **meta, content_index=0, part=part)
                else:
                    yield self.event(
                        "response.output_item.added",
                        output_index=i,
                        item=dict(item, arguments="", status="in_progress"),
                    )
                    yield self.event(
                        "response.function_call_arguments.delta", **meta, delta=item["arguments"]
                    )
                    yield self.event(
                        "response.function_call_arguments.done", **meta, arguments=item["arguments"]
                    )
                yield self.event("response.output_item.done", output_index=i, item=item)
            yield self.event("response." + reply["status"], response=reply)
