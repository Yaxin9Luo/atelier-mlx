"""Optional macOS smoke check of already installed command-line clients.

Use a fresh HOME, temporary project and client state, and a loopback-only
socket policy. Default to a one-word synthetic request. With --coding, give
Claude Code just Read and Edit in a disposable workspace. Check the change
independently. No user accounts or external model API are needed.
"""

from __future__ import annotations

import argparse
import contextlib
import http.client
import json
import os
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from pathlib import Path

from atelier_mlx.cli import claude_limits, codex_provider, compact_at
from atelier_mlx.config import Hardware, Model, Policy, load_json
from atelier_mlx.engine import Completion
from atelier_mlx.protocol import MESSAGE, RESPONSES
from atelier_mlx.server import Gateway, serve, session_path

if __package__:
    from .check_coding import TASKS, check, materialize
else:
    from check_coding import TASKS, check, materialize

TEST = "Reply with exactly the lowercase word apricot. Do not use any tools. Do not add punctuation."
SANDBOX = Path("/usr/bin/sandbox-exec")


def profile(port, root, read):
    def path(p):
        return json.dumps(str(p.resolve()))

    return f"""
    (version 1)
    (allow default)
    (deny network*)
    (allow network-outbound (remote ip "localhost:{port}"))
    (deny file-write*)
    (allow file-write* (subpath {path(root)}) (literal "/dev/null"))
    (deny file-read-data (require-all (subpath {path(Path.home())}) (require-not (subpath {path(read)}))))
    (allow file-read* (subpath {path(root)}) (subpath {path(read)}))
    (deny mach-lookup (global-name "com.apple.securityd"))
    """


def executable(client):
    exe = shutil.which(client)
    if not exe or not SANDBOX.exists():
        raise RuntimeError(f"Need installed {client} and sandbox-exec on macOS")
    path = Path(exe).absolute()
    return path


def base_env(path, top):
    return dict(
        PATH=f"{path.parent}:/usr/bin:/bin:/usr/sbin",
        HOME=str(top),
        TMPDIR=str(top / "tmp"),
        LANG="en_US.UTF-8",
        TERM="dumb",
        NO_COLOR="1",
        DISABLE_TELEMETRY="1",
        DISABLE_AUTOUPDATER="1",
    )


def claude_options(path, top, root_url, alias, token, cap=512):
    env = base_env(path, top)
    env.update(
        ANTHROPIC_BASE_URL=root_url,
        ANTHROPIC_AUTH_TOKEN=token,
        ANTHROPIC_MODEL=alias,
        ANTHROPIC_DEFAULT_HAIKU_MODEL=alias,
        CLAUDE_CONFIG_DIR=str(top / "config"),
        CLAUDE_CODE_TMPDIR=str(top / "tmp"),
        CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1",
        CLAUDE_CODE_MAX_OUTPUT_TOKENS=str(cap),
        CLAUDE_CODE_MAX_RETRIES="0",
    )
    args = [
        "--bare",
        "--no-session-persistence",
        "--strict-mcp-config",
        "--setting-sources",
        "",
        "--disable-slash-commands",
        "--model",
        alias,
    ]
    return env, args


def codex_options(path, top, port, alias, token, scope, context, cap):
    env = base_env(path, top)
    env.update(
        CODEX_HOME=str(top / "config"),
        ATELIER_LOCAL_TOKEN=token,
        ATELIER_SESSION=scope,
    )
    args = [
        "exec",
        "--web-search",
        "disabled",
        "--ephemeral",
        "--skip-git-repo-check",
        "--no-subagents",
        "--sandbox",
        "read-only",
        "--ignore-user-config",
        "--color",
        "never",
        "--model",
        alias,
        "-c",
        'model_provider="atelier"',
        "-c",
        codex_provider(port),
    ]
    if context:
        args += [
            "-c",
            f"model_context_window={context}",
            "-c",
            f"model_auto_compact_token_limit={compact_at(context, cap)}",
            "-c",
            'model_auto_compact_token_limit_scope="total"',
        ]
    return env, args


def invoke(path, top, port, env, args, *, timeout):
    install_root = path.parent.parent if path.parent.name == "bin" else path.parent
    if install_root == Path.home() or Path.home().is_relative_to(install_root):
        raise ValueError("Expected a dedicated client installation directory")
    cmd = [str(SANDBOX), "-p", profile(port, top, install_root), str(path), *args]
    p = subprocess.Popen(
        cmd,
        cwd=top / "work",
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    try:
        out, err = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(p.pid, signal.SIGKILL)
        p.communicate()
        raise RuntimeError(path.name + " exceeded test limit") from None
    return p.returncode, out, err


def run(client, port, session, *, coding=None, full_system=False):
    path = executable(client)
    root_url = f"http://127.0.0.1:{port}"
    if session["url"] != root_url:
        raise RuntimeError("Unexpected local address")
    alias = session["model"]
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.request("GET", "/v1/models", headers={"Authorization": "Bearer " + session["token"]})
        model = json.loads(conn.getresponse().read())["data"][0]
        if model["id"] != alias:
            raise ValueError("Unexpected local model")
        context, cap = model["context_window"], model["max_output_tokens"]
    finally:
        conn.close()
    scope = "client-" + client
    with tempfile.TemporaryDirectory() as tmp:
        top = Path(tmp).resolve()
        for sub in ("config", "tmp", "work"):
            (top / sub).mkdir(mode=0o700)
        work = top / "work"
        if coding:
            if client != "claude":
                raise ValueError("The edit check requires Claude Code")
            task = TASKS[coding]
            materialize(work, task)
        if client == "claude":
            env, args = claude_options(path, top, root_url, alias, session["token"], min(512, cap))
            env.update(
                ANTHROPIC_CUSTOM_HEADERS=f"X-Atelier-Session: {scope}",
                CLAUDE_CODE_ATTRIBUTION_HEADER="0",
            )
            with contextlib.suppress(ValueError):
                env.update(claude_limits(context, cap))
            if coding:
                args.extend(["--tools", "Read,Edit", "--allowedTools", "Read", "Edit"])
                if not full_system:
                    args.extend(
                        [
                            "--system-prompt",
                            "Use Read and Edit in the working directory. Answer briefly.",
                        ]
                    )
                args.extend(
                    [
                        "-p",
                        task.request
                        + " Read and edit "
                        + str(work / "rules.py")
                        + " in place. Change only the comparison operators. I will run the tests independently.",
                    ]
                )
            else:
                args.extend(["--tools", "", "--system-prompt", "Answer briefly.", "-p", TEST])
        elif client == "codex":
            env, args = codex_options(path, top, port, alias, session["token"], scope, context, cap)
            args.append(TEST)
        else:
            raise ValueError(client)
        code, out, err = invoke(path, top, port, env, args, timeout=360 if coding else 65)
        if coding:
            passed = (
                code == 0
                and not work.is_symlink()
                and {path.name for path in work.iterdir()} == {"rules.py", "checks.py"}
                and all(
                    path.is_file() and not path.is_symlink() and path.stat().st_size <= 2048
                    for path in work.iterdir()
                )
                and (work / "checks.py").read_text() == task.tests
                and check(work, task, final=True) == "PASS"
            )
        else:
            passed = code == 0 and out.strip().lower() == b"apricot"
        print(client, "OK" if passed else "failed", "exit", code)
        if not passed:
            # Classify problems without forwarding a CLI's prompt or diagnostic text.
            flags = [
                "error",
                "unauthorized",
                "login",
                "permission",
                "not permitted",
                "unexpected argument",
                "tool",
                "invalid",
                "failed",
                "connection",
                "sandbox",
                "unknown",
                "gateway",
                "HTTP",
                "authentication",
            ]
            print("diagnostic tags:", [k for k in flags if k.lower().encode() in (err + out).lower()])
        return passed


class Echo:
    def __init__(self, *args):
        pass

    def reset(self):
        pass

    def close(self):
        pass

    def prepare(self, turn, count=False):
        return 5

    def run(self, turn, update, emit):
        update(phase="prefill", input=5)
        emit("apricot")
        return Completion(
            [dict(type="text", text="apricot")],
            dict(input=5, output=3, phase="done", seconds=0.01),
            "stop",
        )


def contract(clients):
    observed = []

    class ScopedEcho(Echo):
        def run(self, turn, update, emit):
            observed.append(turn.scope)
            return super().run(turn, update, emit)

    spec = Model("local", Path("."), None, "qwen3", 4, 1, 32768, 4096, "fixture")
    app = Gateway(spec, Policy(32768, 4096, 512, 1, 1), Hardware("fixture", 1, True), record=False)
    ports = []
    listener = threading.Thread(target=serve, args=(app, 0, ScopedEcho, ports.append), daemon=True)
    listener.start()
    try:
        deadline = time.monotonic() + 5
        while app.monitor.state != "ready" and listener.is_alive() and time.monotonic() < deadline:
            threading.Event().wait(0.02)
        if app.monitor.state != "ready":
            raise RuntimeError("Could not start isolated test gateway")
        for client in clients:
            before = app.monitor.total
            observed.clear()
            ok = run(client, ports[0], load_json(session_path(ports[0])))
            route = MESSAGE if client == "claude" else RESPONSES
            if not ok or not any(
                r["id"] > before and r["route"] == route and r["status"] == 200 for r in app.monitor.rows
            ):
                raise RuntimeError("Client protocol smoke did not complete")
            if set(observed) != {"client-" + client}:
                raise RuntimeError("Client did not apply its isolated cache scope")
            print(client, "cache scope verified")
    finally:
        app.stopping.set()
        listener.join(6)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--client", choices=["codex", "claude"])
    ap.add_argument(
        "--coding", choices=list(TASKS), help="isolated Claude Code file edit with external checks"
    )
    ap.add_argument(
        "--full-system", action="store_true", help="use the CLI's own system prompt for the edit"
    )
    ap.add_argument(
        "--port", type=int, help="Use an already-running local model instead of deterministic fixture"
    )
    a = ap.parse_args()
    if a.coding and (not a.port or a.client != "claude"):
        ap.error("--coding needs --port and --client claude")
    names = [a.client] if a.client else ["claude", "codex"]
    if a.port:
        for name in names:
            if not run(
                name, a.port, load_json(session_path(a.port)), coding=a.coding, full_system=a.full_system
            ):
                raise SystemExit(1)
    else:
        contract(names)
