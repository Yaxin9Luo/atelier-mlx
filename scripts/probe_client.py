"""Exercise a running local service with public synthetic prompts. No model downloads or tools run."""

from __future__ import annotations

import argparse
import gzip
import http.client
import json
from concurrent.futures import ThreadPoolExecutor

from atelier_mlx.config import load_json
from atelier_mlx.protocol import CHAT, COUNT, MESSAGE, RESPONSES
from atelier_mlx.server import session_path


def probe(port):
    session = load_json(session_path(port))
    alias = session["model"]
    root = "127.0.0.1"

    def request(route, body=None, scope="check", status=200, packed=False):
        conn = http.client.HTTPConnection(root, port, timeout=360)
        try:
            headers = {
                "X-Atelier": "board",
                "Content-Type": "application/json",
                "X-Atelier-Session": scope,
                "Authorization": "Bearer " + session["token"],
            }
            raw = json.dumps(body).encode() if body is not None else None
            if packed:
                raw = gzip.compress(raw)
                headers["Content-Encoding"] = "gzip"
            conn.request("POST" if raw else "GET", route, raw, headers)
            r = conn.getresponse()
            content = r.read()
            assert r.status == status, (route, r.status)
            if "text/event-stream" in r.getheader("Content-Type"):
                return [
                    json.loads(s[6:])
                    for s in content.decode().splitlines()
                    if s.startswith("data: ") and s != "data: [DONE]"
                ]
            return json.loads(content)
        finally:
            conn.close()

    def board():
        return request("/api/status")

    prompt = "Reply with only the word apricot."
    turn = {
        "model": alias,
        "messages": [dict(role="user", content=prompt)],
        "max_tokens": 16,
        "temperature": 0,
    }
    token_count = request(COUNT, turn)["input_tokens"]
    base = request(MESSAGE, turn, packed=True)
    assert base["usage"]["input_tokens"] == token_count
    expected = "".join(b["text"] for b in base["content"])
    assert expected.strip(), "empty generation"
    msg = request(MESSAGE, {**turn, "stream": True})
    assert msg[0]["type"] == "message_start" and msg[-1]["type"] == "message_stop"
    assert "".join(d["delta"]["text"] for d in msg if d["type"] == "content_block_delta") == expected
    chat = request(CHAT, turn)
    assert chat["choices"][0]["message"]["content"] == expected
    cs = request(CHAT, dict(turn, stream=True, stream_options=dict(include_usage=True)))
    assert cs[-1]["choices"] == [] and cs[-1]["usage"]["prompt_tokens"] == token_count
    assert "".join(c["delta"].get("content", "") for item in cs for c in item["choices"]) == expected
    resp = {"model": alias, "input": prompt, "temperature": 0, "max_output_tokens": 16, "store": False}
    out = request(RESPONSES, resp)
    assert out["output"][0]["content"][0]["text"] == expected
    seq = request(RESPONSES, dict(resp, stream=True))
    assert seq[-1]["type"] == "response.completed"
    assert [v["sequence_number"] for v in seq] == list(range(len(seq)))
    assert "".join(v["delta"] for v in seq if v["type"] == "response.output_text.delta") == expected
    print("6 generations: same answer across 3 protocols and stream on/off")
    previous = board()
    assert previous["rows"][-1]["reused"] == token_count - 1
    assert prompt not in str(previous) and session["token"] not in str(previous)
    request(CHAT, turn, scope="isolated")
    assert board()["rows"][-1]["reused"] == 0
    print("session boundary cold, no request/token in status")
    request(MESSAGE, dict(turn, temperature=-1), status=400)
    request(CHAT, dict(turn, max_tokens=500000), status=400)
    request(RESPONSES, dict(resp, previous_response_id="no"), status=400)
    print("invalid settings rejected")
    with ThreadPoolExecutor(max_workers=2) as pool:
        replies = list(pool.map(lambda x: request(CHAT, turn, scope=x), ["one", "two"]))
    assert all(a["choices"][0]["message"]["content"] == expected for a in replies)
    print("two simultaneous requests completed via FIFO")
    tool = dict(
        name="lookup_colour",
        description="Return the colour of a fruit",
        input_schema={
            "type": "object",
            "properties": {"fruit": {"type": "string"}},
            "required": ["fruit"],
        },
    )
    call = request(
        MESSAGE,
        dict(
            turn,
            tools=[tool],
            max_tokens=96,
            messages=[
                dict(
                    role="user",
                    content="Call lookup_colour for the fruit orange. Only call the function.",
                )
            ],
        ),
    )
    calls = [v for v in call["content"] if v["type"] == "tool_use"]
    if calls:
        assert calls[0]["name"] == tool["name"]
        follow = dict(
            turn,
            tools=[tool],
            max_tokens=48,
            messages=[
                dict(
                    role="user",
                    content="Call lookup_colour for the fruit orange. Only call the function.",
                ),
                dict(role="assistant", content=call["content"]),
                dict(
                    role="user",
                    content=[dict(type="tool_result", tool_use_id=calls[0]["id"], content="orange")],
                ),
            ],
        )
        assert request(MESSAGE, follow)["content"]
        print("tool invocation parsed, synthetic tool result returned to model")
    else:
        print("No model tool invocation on this prompt")
    return board()["info"]["id"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    print("run:", probe(parser.parse_args().port))
