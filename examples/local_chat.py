"""Minimal local client. Run inside the subshell described in docs/clients.md."""

import http.client
import json
import os
from urllib.parse import urlsplit


def ask(prompt):
    url = urlsplit(os.environ["OPENAI_BASE_URL"])
    if (
        url.scheme != "http"
        or url.hostname != "127.0.0.1"
        or url.path != "/v1"
        or not url.port
        or url.username
        or url.password
        or url.query
        or url.fragment
    ):
        raise SystemExit("Expected Atelier on the IPv4 loopback interface")
    body = dict(
        model=os.environ["ATELIER_MODEL"],
        messages=[dict(role="user", content=prompt)],
        temperature=0,
        max_tokens=32,
    )
    head = {
        "Content-Type": "application/json",
        "X-Atelier-Session": os.environ.get("ATELIER_SESSION", "example"),
        "Authorization": "Bearer " + os.environ["OPENAI_API_KEY"],
    }
    conn = http.client.HTTPConnection("127.0.0.1", url.port, timeout=120)
    try:
        conn.request("POST", "/v1/chat/completions", json.dumps(body).encode(), head)
        reply = conn.getresponse()
        if reply.status != 200:
            raise SystemExit(f"Local HTTP status {reply.status}")
        return json.load(reply)["choices"][0]["message"]["content"]
    finally:
        conn.close()


if __name__ == "__main__":
    print(ask("Reply with just the word apricot."))
