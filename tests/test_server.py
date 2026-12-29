import gzip
import http.client
import io
import json
import shlex
import threading
import time
import tomllib
import weakref
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

from atelier_mlx import cli
from atelier_mlx.engine import Completion
from atelier_mlx.memory import Reading
from atelier_mlx.protocol import CHAT, COUNT, MESSAGE, RESPONSES, Invalid
from atelier_mlx.server import Gateway, Job, serve, session_path
from atelier_mlx.telemetry import load_run

from .support import BODY, MAC, PLAN, TEXT, HomeTest, request


class Synthetic:
    def __init__(self, *args):
        self.opened = threading.Event()
        self.release = threading.Event()
        self.seen = []
        self.closed = False
        self.resets = 0
        self.counter_thread = None
        self.run_thread = None

    def prepare(self, turn, count=False):
        self.counter_thread = threading.get_ident()
        return 5

    def run(self, turn, update, emit):
        text = turn.messages[0]["content"]
        self.seen.append(text)
        self.run_thread = threading.get_ident()
        if text == "yield":
            self.opened.set()
            for i in range(280):
                update(phase="decode", output=i + 1, input=5)
                if self.release.wait(0.015):
                    break
        if text == "hold":
            self.opened.set()
            if not self.release.wait(5):
                raise AssertionError("fixture timed out")
        if text == "cancel me":
            self.opened.set()
            for _ in range(150):
                update(phase="prefill")
                threading.Event().wait(0.02)
        if text == "invalid":
            raise Invalid("do not leak a prompt")
        update(input=5, phase="prefill", prompt=text)
        emit("secret answer")
        if text == "fail":
            raise RuntimeError("do not leak stack content")
        result = dict(input=5, output=2, reused=0, phase="done", seconds=0.02, raw=text)
        return Completion([dict(type="text", text="secret answer")], result, "stop")

    def reset(self):
        self.resets += 1

    def close(self):
        self.closed = True


def eventually(check):
    end = time.monotonic() + 4
    while not check():
        if time.monotonic() > end:
            raise AssertionError("local test listener timed out")
        threading.Event().wait(0.005)


class HTTPTests(HomeTest):
    def setUp(self):
        super().setUp()
        self.worker = Synthetic()
        self.app = Gateway(TEXT, PLAN, MAC, capacity=1)
        self.port = None
        self.output = io.StringIO()
        self.enterContext(redirect_stdout(self.output))
        self.enterContext(redirect_stderr(self.output))
        self.enterContext(patch("atelier_mlx.telemetry.sample", return_value=dict(pressure=1)))
        self.enterContext(patch("atelier_mlx.telemetry.gpu_sample", return_value={}))
        self.enterContext(patch("atelier_mlx.telemetry.read_vm", return_value=None))
        t = threading.Thread(
            target=serve,
            args=(self.app, 0, lambda *_: self.worker, lambda p: setattr(self, "port", p)),
            daemon=True,
        )
        t.start()
        self.addCleanup(self.shutdown, t)
        # Subsequent commands may capture process-wide stdout for JSON.
        # Wait for the worker's startup print as well as its published state.
        eventually(
            lambda: (
                self.port
                and self.app.monitor.state == "ready"
                and "Ready. Model startup" in self.output.getvalue()
            )
        )

    def shutdown(self, t):
        self.worker.release.set()
        self.app.stopping.set()
        t.join(4)
        self.assertFalse(t.is_alive())
        self.assertTrue(self.worker.closed)
        self.assertFalse(session_path(self.port).exists())
        self.assertNotIn(self.app.token, self.output.getvalue())
        self.assertNotIn("do not leak", self.output.getvalue())

    def call(self, path, body=None, headers=None, authorize=True):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=6)
        try:
            heads = {"Authorization": "Bearer " + self.app.token} if authorize else {}
            heads.update(headers or {})
            raw = json.dumps(body).encode() if isinstance(body, dict) else body
            conn.request("GET" if raw is None else "POST", path, raw, heads)
            rep = conn.getresponse()
            return rep.status, rep.read().decode()
        finally:
            conn.close()

    def test_opt_in_identical_round_limit_rejects_before_decode_and_never_blocks_counts(self):
        msgs = [dict(role="user", content="test")]
        for i in range(3):
            msgs.extend(
                [
                    dict(
                        role="assistant",
                        content=[
                            dict(
                                type="tool_use",
                                name="Read",
                                id=str(i),
                                input={"path": "sensitive-input"},
                            )
                        ],
                    ),
                    dict(
                        role="user",
                        content=[
                            dict(type="tool_result", tool_use_id=str(i), content="sensitive-result")
                        ],
                    ),
                ]
            )
        body = dict(messages=msgs, max_tokens=2)
        self.assertEqual(self.call(MESSAGE, body)[0], 200)
        self.assertEqual(len(self.worker.seen), 1)
        self.app.max_identical_rounds = 3
        status, reason = self.call(MESSAGE, dict(body, stream=True))
        self.assertEqual(status, 422)
        self.assertIn("identical tool", reason)
        self.assertEqual(self.call(COUNT, body)[0], 200)
        self.assertEqual(self.app.monitor.info["repeat_refusals"], 1)
        self.assertEqual(len(self.worker.seen), 1)
        rows = self.app.monitor.snapshot()["rows"]
        self.assertEqual(rows[-1]["identical_rounds"], 3)
        self.assertNotIn("sensitive", reason + json.dumps(rows))
        msgs.append(dict(role="user", content="Please check the new value."))
        self.assertEqual(self.call(MESSAGE, body)[0], 200)
        self.assertEqual(len(self.worker.seen), 2)
        for value in (True, 1, -1, 65, 2.5):
            with self.assertRaises(ValueError):
                Gateway(TEXT, PLAN, MAC, max_identical_rounds=value)

    def test_consecutive_tool_errors_do_not_wake_a_worker_under_opt_in_limit(self):
        msgs = [dict(role="user", content="Check.")]
        for i in range(3):
            key = str(i)
            msgs.extend(
                [
                    dict(
                        role="assistant",
                        content=[
                            dict(
                                type="tool_use",
                                name="Read",
                                id=key,
                                input={"path": "private-input-" + key},
                            )
                        ],
                    ),
                    dict(
                        role="user",
                        content=[
                            dict(
                                type="tool_result",
                                tool_use_id=key,
                                content="private-result-" + key,
                                is_error=True,
                            )
                        ],
                    ),
                ]
            )
        body = dict(messages=msgs, max_tokens=2)
        self.app.max_identical_rounds = 2
        self.assertEqual(self.call(MESSAGE, body)[0], 200)
        self.assertEqual(self.app.monitor.snapshot()["rows"][-1]["failed_rounds"], 3)
        self.app.max_failed_rounds = 3
        status, reason = self.call(MESSAGE, dict(body, stream=True))
        self.assertEqual(status, 422)
        self.assertIn("Every tool failed", reason)
        self.assertNotIn("private-", reason + json.dumps(self.app.monitor.snapshot()["rows"]))
        self.assertEqual(self.call(COUNT, body)[0], 200)
        self.assertEqual(len(self.worker.seen), 1)
        self.assertEqual(self.app.monitor.info["failed_refusals"], 1)
        msgs.append(dict(role="user", content="New instruction"))
        self.assertEqual(self.call(MESSAGE, body)[0], 200)
        self.assertEqual(len(self.worker.seen), 2)
        for value in (True, -1, 1, 65, "2"):
            with self.assertRaises(ValueError):
                Gateway(TEXT, PLAN, MAC, max_failed_rounds=value)

    def test_history_errors_count_explicit_receipts_and_do_not_record_payloads(self):
        calls = [dict(type="tool_use", id=i, name="Read", input={}) for i in ("a", "b")]
        replies = [
            dict(type="tool_result", tool_use_id="b", is_error=True, content="do not leak"),
            dict(type="tool_result", tool_use_id="a", content="[tool_result is_error=true]"),
        ]
        body = dict(
            messages=[
                dict(role="user", content="repair"),
                dict(role="assistant", content=calls),
                dict(role="user", content=replies),
            ]
        )
        for _ in range(2):
            self.assertEqual(self.call(MESSAGE, body)[0], 200)
        code, text = self.call("/api/status", headers={"X-Atelier": "board"})
        self.assertEqual(code, 200)
        self.assertNotIn("do not leak", text)
        self.assertNotIn("is_error", text)
        self.assertEqual(
            [(r["tool_results"], r["tool_errors"]) for r in json.loads(text)["rows"]], [(2, 1), (2, 1)]
        )

    def test_credential_origin_and_static_asset_boundaries(self):
        for url in ("/", "/app.css", "/app.js", "/mark.svg", "/health"):
            code, text = self.call(url, authorize=False)
            self.assertEqual(code, 200)
            self.assertNotIn(self.app.token, text)
        for path in ("/../models.json", "/v1/no", "/api/status/../"):
            self.assertEqual(self.call(path)[0], 404)
        self.assertEqual(self.call("/v1/models", authorize=False)[0], 401)
        self.assertEqual(self.call(MESSAGE, BODY, authorize=False)[0], 401)
        self.assertEqual(
            self.call("/v1/models", headers={"x-api-key": self.app.token}, authorize=False)[0], 200
        )
        for extra in (
            {"Host": "invalid:123"},
            {"Origin": "https://example.invalid"},
            {"Sec-Fetch-Site": "cross-site"},
        ):
            self.assertEqual(self.call(CHAT, BODY, headers=extra)[0], 403)
        self.assertEqual(self.call("/api/status", authorize=False)[0], 403)
        self.assertEqual(session_path(self.port).stat().st_mode & 0o777, 0o600)
        self.assertFalse(self.worker.seen)

    def test_preflight_gives_client_the_budget_without_starting_a_turn(self):
        body = dict(BODY, max_tokens=100, atelier_preflight=True, atelier_next_tokens=1944)
        code, data = self.call(COUNT, body)
        self.assertEqual(code, 200)
        result = json.loads(data)
        self.assertEqual(result["input_tokens"], 5)
        budget = result["atelier"]
        self.assertTrue(budget["fits"])
        self.assertEqual(budget["headroom"], 1943)
        self.assertEqual(budget["action"], "rotate_at_boundary")
        self.assertFalse(self.worker.seen)
        self.assertEqual(self.app.monitor.total, 0)

    def test_invalid_and_count_only_traffic_does_not_renew_a_prefix(self):
        self.assertIsNone(self.app.last_inference)
        self.assertEqual(self.call(MESSAGE, BODY)[0], 200)
        stamp = self.app.last_inference
        self.assertIsNotNone(stamp)
        self.assertEqual(self.call(COUNT, BODY)[0], 200)
        self.assertEqual(
            self.call(MESSAGE, dict(messages=[dict(role="user", content="invalid")]))[0], 400
        )
        self.assertEqual(self.app.last_inference, stamp)

    def test_count_gzip_invalid_and_live_stream(self):
        code, data = self.call(
            COUNT, gzip.compress(json.dumps(BODY).encode()), {"Content-Encoding": "gzip"}
        )
        self.assertEqual((code, json.loads(data)), (200, {"input_tokens": 5}))
        self.assertEqual(self.app.monitor.total, 0)
        for body in (b"{", b'{"temperature":NaN}', b'{"messages":[]}', dict(BODY, max_tokens=500)):
            self.assertEqual(self.call(CHAT, body)[0], 400)
        self.assertEqual(self.call(CHAT, b"oops", {"Content-Encoding": "gzip"})[0], 400)
        with patch("atelier_mlx.server.MAX_BODY", 100):
            self.assertEqual(
                self.call(CHAT, gzip.compress(b"0" * 500), {"Content-Encoding": "gzip"})[0], 413
            )
        for route, body, last in (
            (CHAT, BODY, "[DONE]"),
            (MESSAGE, BODY, "message_stop"),
            (RESPONSES, dict(input="hello"), "response.completed"),
        ):
            status, stream = self.call(route, dict(body, stream=True))
            self.assertEqual(status, 200)
            self.assertIn(last, stream)
            self.assertIn("secret answer", stream)

    def test_after_stream_headers_an_error_is_still_framed(self):
        bad = dict(messages=[dict(role="user", content="fail")], stream=True)
        code, data = self.call(MESSAGE, bad)
        self.assertEqual(code, 200)
        self.assertIn("event: error", data)
        self.assertNotIn("stack content", data)
        self.assertEqual(self.worker.resets, 1)
        self.assertEqual(self.call(CHAT, BODY)[0], 200)
        self.assertEqual([r["status"] for r in self.app.monitor.rows], [500, 200])

    def test_fifo_backpressure_and_live_stats(self):
        first = dict(messages=[dict(role="user", content="hold")])
        with ThreadPoolExecutor(max_workers=2) as pool:
            a = pool.submit(self.call, CHAT, first)
            self.assertTrue(self.worker.opened.wait(2))
            b = pool.submit(self.call, CHAT, BODY)
            eventually(lambda: self.app.queue.qsize() == 1)
            try:
                self.assertEqual(self.call(CHAT, BODY)[0], 429)
                status, body = self.call("/health", authorize=False)
                health = json.loads(body)
                self.assertEqual((status, health["state"]), (200, "busy"))
                self.assertEqual(self.call("/ready", authorize=False)[0], 503)
                self.assertEqual(health["waiting"], 1)
                self.assertEqual(self.worker.seen, ["hold"])
            finally:
                self.worker.release.set()
            self.assertEqual([a.result()[0], b.result()[0]], [200, 200])
        self.assertEqual(self.worker.seen, ["hold", BODY["messages"][0]["content"]])
        self.assertEqual(self.app.monitor.total, 2)

    def test_small_text_probe_runs_inside_long_decode_even_with_a_full_fifo(self):
        first = dict(messages=[dict(role="user", content="yield")])
        with ThreadPoolExecutor(max_workers=2) as pool:
            a = pool.submit(self.call, CHAT, first)
            self.assertTrue(self.worker.opened.wait(2))
            b = pool.submit(self.call, CHAT, BODY)
            eventually(lambda: self.app.queue.qsize() == 1)
            try:
                code, data = self.call(COUNT, BODY)
                self.assertEqual((code, json.loads(data)["input_tokens"]), (200, 5))
                self.assertEqual(self.worker.counter_thread, self.worker.run_thread)
                self.assertEqual(self.worker.seen, ["yield"])
                self.assertFalse(a.done())
                self.assertEqual(self.app.monitor.total, 1)
                self.assertEqual(self.app.monitor.waiting, 1)
                # Parsing a large document remains subject to the normal FIFO.
                large = dict(messages=[dict(role="user", content="a" * (512 * 1024))])
                self.assertEqual(self.call(COUNT, large)[0], 429)
            finally:
                self.worker.release.set()
            self.assertEqual([a.result()[0], b.result()[0]], [200, 200])
        self.assertEqual(self.app.monitor.total, 2)
        self.assertTrue(self.app.probes.empty())
        self.assertEqual(self.app.monitor.info["waiting_probes"], 0)

    def test_disconnected_waiters_release_both_slots_before_running_job_finishes(self):
        first = dict(messages=[dict(role="user", content="hold")])
        with ThreadPoolExecutor(max_workers=2) as pool:
            a = pool.submit(self.call, CHAT, first)
            self.assertTrue(self.worker.opened.wait(2))
            try:
                for route, lane in ((CHAT, self.app.queue), (COUNT, self.app.probes)):
                    conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=2)
                    conn.request(
                        "POST",
                        route,
                        json.dumps(BODY).encode(),
                        headers={"Authorization": "Bearer " + self.app.token},
                    )
                    try:
                        eventually(lambda lane=lane: lane.qsize() == 1)
                    finally:
                        conn.close()
                    eventually(lane.empty)
                self.assertFalse(a.done())
                self.assertEqual(self.app.monitor.info["queue_withdrawals"], 2)
                self.assertEqual(self.app.availability, "ready")
                b = pool.submit(self.call, MESSAGE, BODY)
                eventually(lambda: self.app.monitor.waiting == 1)
            finally:
                self.worker.release.set()
            self.assertEqual([a.result()[0], b.result()[0]], [200, 200])
        self.assertEqual(self.worker.seen, ["hold", "synthetic private prompt"])
        self.assertEqual(self.app.monitor.total, 2)

    def test_worker_releases_request_object_without_a_second_request(self):
        job = Job(request(), CHAT)
        ref = weakref.ref(job)
        self.assertEqual(self.app.submit(job), 200)
        self.assertEqual(job.events.get(timeout=2)[0], "result")
        del job
        eventually(lambda: ref() is None)

    def test_health_board_and_admission_agree_on_memory_pressure(self):
        for level, state, ready, admission in ((2, "pressure", 503, 429), (1, "ready", 200, 200)):
            with patch("atelier_mlx.telemetry.sample", return_value={"pressure": level}):
                self.app.monitor.refresh()
                status, body = self.call("/health", authorize=False)
                self.assertEqual((status, json.loads(body)["state"]), (200, state))
                status, body = self.call("/ready", authorize=False)
                self.assertEqual((status, json.loads(body)["state"]), (ready, state))
                board = self.call("/api/status", headers={"X-Atelier": "board"})
                self.assertEqual(json.loads(board[1])["state"], state)
                self.assertEqual(self.call(CHAT, BODY)[0], admission)

    def test_status_and_export_never_include_generated_or_client_text(self):
        self.assertEqual(self.call(MESSAGE, BODY)[0], 200)
        snapshot = self.call("/api/status", headers={"X-Atelier": "board"}, authorize=False)[1]
        replay = json.dumps(load_run("latest"))
        for payload in (snapshot, replay, self.app.monitor.file.read_text()):
            for sensitive in (
                "synthetic private prompt",
                "secret answer",
                self.app.token,
                str(self.folder),
            ):
                self.assertNotIn(sensitive, payload)
        self.assertEqual(json.loads(replay)["rows"][0]["status"], 200)

    def test_real_client_disconnect_stops_nonstreaming_work(self):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=2)
        body = json.dumps(dict(messages=[dict(role="user", content="cancel me")])).encode()
        conn.request("POST", CHAT, body, headers={"Authorization": "Bearer " + self.app.token})
        self.assertTrue(self.worker.opened.wait(2))
        conn.close()
        eventually(lambda: len(self.app.monitor.rows) > 0)
        self.assertEqual(self.app.monitor.rows[-1]["status"], 499)
        self.assertEqual(self.worker.resets, 1)
        self.assertEqual(self.call(CHAT, BODY)[0], 200)

    def test_cli_budget_uses_the_local_route_without_generating_or_echoing_input(self):
        args = ["count", "--session", "workspace", "--port", str(self.port)]
        stdout, stderr = io.StringIO(), io.StringIO()
        secret = "private non-public request"
        body = json.dumps(dict(messages=[dict(role="user", content=secret)], max_tokens=500))
        with patch("sys.stdin", io.StringIO(body)), redirect_stdout(stdout):
            self.assertEqual(cli.main([*args, "--request", "--json"]), 0)
        x = json.loads(stdout.getvalue())
        self.assertEqual(x["input_tokens"], 5)
        self.assertEqual(x["atelier"]["requested_output"], 500)
        self.assertFalse(x["atelier"]["fits"])
        self.assertNotIn(secret, stdout.getvalue())
        stdout = io.StringIO()
        with patch("sys.stdin", io.StringIO(body)), redirect_stdout(stdout):
            self.assertEqual(
                cli.main([*args, "--request", "--max-tokens", "120", "--next-tokens", "2000"]), 0
            )
        self.assertIn("rotate_at_boundary", stdout.getvalue())
        self.assertIn("120 reply", stdout.getvalue())
        self.assertNotIn(secret, stdout.getvalue())
        with (
            patch("sys.stdin", io.StringIO(secret)),
            redirect_stderr(stderr),
            redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(cli.main([*args, "--request"]), 1)
            self.assertEqual(cli.main([*args, "--request", secret]), 1)
        self.assertNotIn(secret, stderr.getvalue())
        self.assertEqual(self.app.monitor.total, 0)
        self.assertFalse(self.worker.seen)

    def test_explicit_client_hint_preserves_actual_limits(self):
        args = ["--port", str(self.port), "--client-percent", "40"]
        for client, extra in (("claude", []), ("codex", ["--agent-context"]), ("openai", [])):
            out = io.StringIO()
            with redirect_stdout(out), redirect_stderr(io.StringIO()):
                self.assertEqual(cli.main(["env", client, *args, *extra]), 1)
            self.assertFalse(out.getvalue())
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(cli.main(["env", "claude", "--agent-context", *args]), 0)
        self.assertIn("CLAUDE_AUTOCOMPACT_PCT_OVERRIDE=40", out.getvalue())
        self.assertIn("ATELIER_CONTEXT=" + str(PLAN.context), out.getvalue())
        self.assertIn("ATELIER_OUTPUT=" + str(PLAN.output), out.getvalue())
        self.assertEqual(self.app.monitor.total, 0)

    def test_cli_only_connects_to_local_live_instance(self):
        for cmd in ("ask", "status", "env"):
            args = {
                "ask": ["ask", "ok", "--max-tokens", "5"],
                "status": ["status"],
                "env": ["env", "claude"],
            }[cmd]
            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(cli.main([*args, "--port", str(self.port)]), 0)
            self.assertTrue(out.getvalue())
            if cmd == "env":
                self.assertIn("ANTHROPIC_BASE_URL=http://127.0.0.1:", out.getvalue())
            else:
                self.assertNotIn(self.app.token, out.getvalue())

    def test_native_exports_include_scoped_local_limits(self):
        for client in ("claude", "codex", "openai"):
            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(
                    cli.main(["env", client, "--port", str(self.port), "--session", "review-a"]), 0
                )
            text = out.getvalue()
            self.assertIn("ATELIER_SESSION=review-a", text)
            self.assertIn("ATELIER_CONTEXT=" + str(PLAN.context), text)
            self.assertIn("ATELIER_COMPACT_AT=" + str((PLAN.context - PLAN.output) * 4 // 5), text)
            if client == "claude":
                self.assertIn("X-Atelier-Session: review-a", text)
                self.assertIn("CLAUDE_CODE_MAX_OUTPUT_TOKENS=" + str(PLAN.output), text)
            elif client == "codex":
                line = next(
                    row for row in text.splitlines() if row.startswith("export ATELIER_CODEX_PROVIDER=")
                )
                override = shlex.split(line)[1].split("=", 1)[1]
                provider = tomllib.loads(override)["model_providers"]["atelier"]
                self.assertEqual(provider["env_http_headers"], {"X-Atelier-Session": "ATELIER_SESSION"})
                self.assertEqual(provider["base_url"], f"http://127.0.0.1:{self.port}/v1")
                self.assertNotIn(self.app.token, override)


class GuardTests(HomeTest):
    def test_withdrawal_removes_only_that_client_and_preserves_fifo(self):
        app = Gateway(TEXT, PLAN, MAC, capacity=3, record=False)
        app.monitor.system = {"pressure": 1}
        app.monitor.state = "ready"
        turn = request()
        a, b, c, d = [Job(turn, MESSAGE) for _ in range(4)]
        self.assertEqual([app.submit(job) for job in (a, b, c, d)], [200, 200, 200, 429])
        app.disconnect(b)
        app.disconnect(b)
        self.assertEqual(app.submit(d), 200)
        self.assertEqual([app.take(app.queue) for _ in range(4)], [a, c, d, None])
        self.assertEqual(app.monitor.waiting, 0)
        app.disconnect(c)
        self.assertEqual(app.monitor.info["queue_withdrawals"], 1)
        self.assertTrue(b.cancel.is_set() and c.cancel.is_set())
        self.assertFalse(a.cancel.is_set() or d.cancel.is_set())

    @patch("atelier_mlx.telemetry.read_vm")
    def test_spike_backoff_and_abort_during_decode(self, read):
        app = Gateway(TEXT, PLAN, MAC, record=False)
        app.monitor.state = "ready"
        read.side_effect = [Reading(1, 2000 + x, 3000) for x in (0, 200, 512)]
        app.monitor.pulse()
        worker = Synthetic()
        trims = []
        worker.trim_working_set = lambda: trims.append(1) or 0

        def generate(turn, update, emit):
            app.monitor.pulse()
            update(phase="decode")
            self.assertEqual(app.submit(Job(request(), CHAT)), 429)
            self.assertFalse(app.stopping.is_set())
            app.monitor.pulse()
            update(phase="decode")
            self.fail("Should have stopped the live request")

        worker.run = generate
        job = Job(request(), CHAT)
        with redirect_stderr(io.StringIO()):
            app.execute(worker, job)
        self.assertEqual(trims, [1])
        self.assertTrue(app.stopping.is_set())
        self.assertEqual(job.events.get_nowait(), ("error", 503))
        self.assertEqual(app.submit(Job(request(), CHAT)), 503)
        self.assertEqual(worker.resets, 1)

    def test_memory_warning_in_generation_only_sheds_idle_branches_once(self):
        app = Gateway(TEXT, PLAN, MAC, record=False)
        app.monitor.system = {"pressure": 1}
        worker = Synthetic()
        trims = []
        worker.trim_working_set = lambda: trims.append(1) or 3 * 1048576
        original = worker.run

        def warn(turn, update, emit):
            app.monitor.system = {"pressure": 2}
            update(phase="prefill")
            update(phase="decode")
            return original(turn, update, emit)

        worker.run = warn
        app.execute(worker, Job(request(), CHAT))
        self.assertEqual(trims, [1])
        self.assertEqual(worker.resets, 0)
        self.assertEqual(app.monitor.rows[-1]["status"], 200)
        self.assertEqual(app.monitor.rows[-1]["pressure_trim"], 1)
        self.assertEqual(app.monitor.info["pressure_evicted_mib"], 3)

    def test_busy_stopping_and_pressure(self):
        app = Gateway(TEXT, PLAN, MAC, record=False)
        job = Job(request(), CHAT)
        self.assertEqual(app.submit(job), 503)
        app.monitor.state = "ready"
        app.monitor.system = {"pressure": 2}
        self.assertEqual(app.submit(job), 429)
        worker = Synthetic()
        app.execute(worker, job)
        self.assertEqual(job.events.get_nowait(), ("error", 429))
        self.assertFalse(worker.seen)
        app.monitor.system = {"pressure": 1}
        app.stopping.set()
        self.assertEqual(app.submit(job), 503)

    def test_endpoint_cancellation_clears_inflight_state(self):
        app = Gateway(TEXT, PLAN, MAC, record=False)
        worker = Synthetic()
        job = Job(request(), CHAT)
        worker.release.set()

        def cancel(*args, update, **kwargs):
            job.cancel.set()
            update(phase="decode")

        worker.run = cancel
        app.execute(worker, job)
        self.assertEqual(worker.resets, 1)
        self.assertEqual(app.monitor.rows[-1]["status"], 499)
        self.assertFalse((self.folder / "runs").exists())

    def test_critical_memory_unloads_and_does_not_serialize_input(self):
        app = Gateway(TEXT, PLAN, MAC, record=False)
        job = Job(request(), CHAT)
        app.monitor.abort = True
        worker = Synthetic()
        with redirect_stderr(io.StringIO()):
            app.execute(worker, job)
        self.assertEqual(job.events.get_nowait(), ("error", 503))
        self.assertTrue(app.stopping.is_set())
        self.assertEqual(worker.resets, 1)
        self.assertEqual(app.monitor.rows[-1]["status"], 503)
