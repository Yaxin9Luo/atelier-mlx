"""Exercise two unload / wake cycles through one loopback endpoint.

Synthetic tool history only. Uses the real local tokenizer and model, a
temporary private home and the same authenticated client across two sleeps.
No transcripts or tokens are printed. Counts during standby must agree with
the same request after wake. The first answer after wake includes queue time.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

from atelier_mlx.config import Hardware, load_json, policy, require_runtime, resolve
from atelier_mlx.context import ToolWindows
from atelier_mlx.engine import Counter, Engine, offline
from atelier_mlx.protocol import COUNT, MESSAGE, ContextFull, parse, qwen_tokens
from atelier_mlx.server import Gateway, serve, session_path
from atelier_mlx.snapshots import Snapshots, namespace
from atelier_mlx.telemetry import device_lock, sample, timing_window

if __package__:
    from .check_coding import Local
    from .check_context import EXPECTED, INSPECT, trace
    from .check_hybrid import pixel
    from .symbol_cases import SETTINGS
else:
    from check_coding import Local
    from check_context import EXPECTED, INSPECT, trace
    from check_hybrid import pixel
    from symbol_cases import SETTINGS


def preflight(alias, symbols=False):
    """Exercise the same prompt counter with local CPU assets and no weights."""
    offline()
    from mlx_lm.utils import load_config, load_tokenizer

    from atelier_mlx.backends.pixels import Pixels
    from atelier_mlx.backends.text import Text
    from atelier_mlx.backends.vision import Vision

    spec = resolve(alias)
    plan = replace(policy(spec, Hardware.detect(), 4096, 512), compact_tools=True, keep_symbols=symbols)
    cfg = load_json(spec.path / "config.json") if spec.vision else load_config(spec.path)
    backend = Vision.__new__(Vision) if spec.vision else Text.__new__(Text)
    backend.tok = load_tokenizer(spec.path, eos_token_ids=cfg.get("eos_token_id"))
    if spec.vision:
        backend.model = SimpleNamespace(
            config=SimpleNamespace(
                video_token_id=cfg["video_token_id"], image_token_id=cfg["image_token_id"]
            )
        )
        backend.vision = Pixels(backend.model, spec.path)
    engine = Engine.__new__(Engine)
    engine.spec, engine.policy, engine.backend = spec, plan, backend
    engine.windows = ToolWindows()
    cold = Counter.start(spec, plan, None)
    tokenizer, pre = cold.resources(spec, plan)
    assert tokenizer is cold.tok and tokenizer.eos_token_ids == backend.tok.eos_token_ids
    assert tokenizer.detokenizer is not tokenizer.detokenizer
    if spec.vision:
        assert pre is cold.geometry[2]
    else:
        assert pre is None
    checks = images = excerpts = large = 0
    requests = []

    def check(body, advance=False):
        nonlocal checks, images, excerpts, large
        query = dict(model=alias, **body, atelier_preflight=True)
        turn = parse(COUNT, query, spec, plan, scope="probe")
        cold.windows.clear()
        cold_stats = {}
        size = cold.prepare(turn, count=True, stats=cold_stats)
        requests.append((query, size, cold_stats.get("symbol_lines", 0)))
        idle = Counter.detach(engine)
        a, b = {}, {}
        expected = engine.prepare(turn, count=True, stats=a)
        actual = idle.prepare(turn, count=True, stats=b)
        assert actual == expected and a == b and idle.windows.cuts == engine.windows.cuts
        cold.windows.cuts.update(engine.windows.cuts)
        c = {}
        assert cold.prepare(turn, count=True, stats=c) == expected and c == a
        forward = parse(
            MESSAGE, dict(model=alias, max_tokens=plan.output, **body), spec, plan, scope="probe"
        )
        if expected + forward.cap <= plan.context:
            wake = cold.admit(forward)
            ids, n, measured, _ = wake.payload
            assert n == expected

            def oracle(m):
                return qwen_tokens(backend.tok, m, forward.tools, forward.mode)

            assert ids == engine.windows.plan(forward, plan, oracle, anchor=spec.vision)[0]
            assert all(measured[k] == v for k, v in a.items())
        else:
            try:
                cold.admit(forward)
            except ContextFull:
                pass
            else:
                raise AssertionError("Admitted an over-budget wake")
        checks += 1
        images += len(turn.images)
        excerpts += a.get("indexed_excerpts", 0)
        large += int(expected > plan.context)
        if advance and expected + plan.output <= plan.context:
            _, _, cut = engine.windows.plan(
                turn, plan, lambda m: qwen_tokens(backend.tok, m, turn.tools, turn.mode)
            )
            engine.windows.commit(turn.scope, cut)

    check(dict(messages=[dict(role="user", content="Explain this change in two lines.")]))
    for n in range(1, 13):
        check(dict(tools=[INSPECT], messages=trace(n)), advance=True)
    if symbols:
        for case in SETTINGS:
            check(dict(tools=[INSPECT], messages=case.messages(8)))
        assert sum(v for _, _, v in requests) == 6
    check(dict(messages=[dict(role="user", content="code review " * 3500)]))
    if spec.vision:
        for size in (1, 2):
            content = [dict(type="image", source=pixel("blue")) for _ in range(size)]
            content.append(dict(type="text", text="Count the blue images."))
            check(dict(messages=[dict(role="user", content=content)]))
    assert large and excerpts
    check_initial_idle(spec, plan, requests)
    print(
        json.dumps(
            dict(
                model=alias,
                matched=checks,
                over_context=large,
                indexed_excerpts=excerpts,
                images=images,
                cpu_http=len(requests),
            )
        )
    )


def check_initial_idle(spec, plan, requests):
    """Exercise count-only admission through the same authenticated HTTP API."""

    def forbid(*args):
        raise AssertionError("A count request tried to load model weights")

    with (
        device_lock(),
        tempfile.TemporaryDirectory() as d,
        patch.dict(os.environ, ATELIER_HOME=d),
        ThreadPoolExecutor(max_workers=1) as pool,
    ):
        app = Gateway(spec, plan, Hardware.detect(), record=False, idle=90, start_standby=True)
        ports = []
        job = pool.submit(serve, app, 0, forbid, ports.append)
        try:
            deadline = time.monotonic() + 30
            while not ports or app.monitor.state != "standby":
                if job.done():
                    job.result()
                    raise RuntimeError("Standby worker exited")
                if time.monotonic() > deadline:
                    raise TimeoutError("No CPU counter available")
                app.stopping.wait(0.02)
            client = Local(ports[0])
            assert client.call("/health")["state"] in ("standby", "headroom")
            for query, expected, symbols in requests:
                reply = client.call(COUNT, query, "probe")
                assert reply["input_tokens"] == expected
                assert reply["atelier"]["tool_window"]["symbol_lines"] == symbols
                if expected > plan.context:
                    oversized = dict(query, max_tokens=plan.output)
                    del oversized["atelier_preflight"]
                    try:
                        client.call(MESSAGE, oversized, "probe")
                    except RuntimeError as exc:
                        assert "HTTP 400" in str(exc)
                    else:
                        raise AssertionError("Missing overflow")
            assert app.monitor.info["wake_overflows"] > 0
            assert app.monitor.info["standby_counts"] == len(requests)
            assert not app.monitor.total and not app.monitor.info.get("reloads")
        finally:
            app.stopping.set()
            app.pending.set()
            job.result(timeout=30)
            if ports:
                assert not session_path(ports[0]).exists()


def log_request(alias, step, setting=None):
    return dict(
        model=alias,
        system="Answer user questions based on the recorded build results.",
        tools=[INSPECT],
        messages=setting.messages(step) if setting else trace(step),
        max_tokens=32,
        temperature=0,
        top_p=1,
    )


def test(
    alias,
    *,
    disk=False,
    bits=16,
    start_cold=False,
    reload_tokenizer=False,
    symbols=False,
    trim=False,
    growth=False,
):
    spec = resolve(alias)
    hw = Hardware.detect()
    require_runtime(spec, hw)
    plan = replace(
        policy(spec, hw, 4096, 512, kv_bits=bits),
        compact_tools=True,
        keep_symbols=symbols,
        trim_excerpts=trim,
    )
    setting = SETTINGS[0] if symbols else None

    def body(step):
        return log_request(alias, step, setting)

    with (
        device_lock(),
        tempfile.TemporaryDirectory() as d,
        patch.dict(os.environ, ATELIER_HOME=d),
        ThreadPoolExecutor(max_workers=1) as pool,
        timing_window() as system,
    ):
        gateway = Gateway(
            spec, plan, hw, record=False, idle=120, standby_after=1, start_standby=start_cold
        )
        if disk:
            gateway.snapshots = Snapshots(namespace(spec, hw, plan), 768, interval=512)
        port = []
        initial = sample()
        ready = threading.Event()

        def announce(value):
            port.append(value)
            ready.set()

        def fresh(spec, plan):
            # A two-argument factory opts out of host object reuse. Keep CPU
            # preflight and every other wake step identical for the control.
            return Engine(spec, plan)

        job = pool.submit(serve, gateway, 0, fresh if reload_tokenizer else Engine, announce)

        def guard():
            if job.done():
                job.result()
                raise RuntimeError("Unexpected exit")
            now = sample()
            if now.get("pressure") != 1 or now.get("swap_mib") != initial.get("swap_mib"):
                raise RuntimeError("Memory pressure or swapout during standby exercise")

        def wait_state(target):
            deadline = time.monotonic() + 120
            recovery = None
            while gateway.availability != target:
                if gateway.monitor.state == target and recovery is None:
                    recovery = time.monotonic()
                if job.done():
                    job.result()
                    raise RuntimeError("Gateway exited")
                if time.monotonic() > deadline:
                    raise RuntimeError("Timed out waiting for " + target)
                gateway.stopping.wait(0.05)
            guard()
            return round(time.monotonic() - recovery, 3) if recovery is not None else 0

        try:
            if not ready.wait(5):
                guard()
                raise RuntimeError("Local server did not start")
            recovery = wait_state("standby" if start_cold else "ready")
            client = Local(port[0])
            steps = (14, 15, 15) if trim else (3, 4, 4)
            if growth:
                last = 16 if spec.vision else 19
                steps = (*range(14, last + 1), last)
            prior_trim = 0
            for i, step in enumerate(steps):
                counts = []
                if i:
                    recovery = wait_state("standby")
                    before = client.status()
                    info = before["info"]
                    assert info["unloads"] == i and info.get("reloads", 0) == i - 1 + start_cold
                    assert not info["resident"]["cache_mib"]
                    assert info["standby_active_mib"] < 64, "Accelerator arrays retained after close"
                    assert info["standby_freed_mib"] > spec.size * 0.75 / 1048576
                if i or start_cold:
                    assert client.call("/ready")["state"] == "standby"
                    start = time.monotonic()
                    for _ in range(3):
                        res = client.call(COUNT, dict(body(step), atelier_preflight=True), "project")
                        assert res["atelier"]["tool_window"]["symbol_lines"] == int(symbols)
                        if trim:
                            count = res["atelier"]["tool_window"]["trimmed_excerpts"]
                            assert prior_trim <= count <= step - 3 and count >= 11
                        assert res["atelier"]["fits"]
                        counts.append(res["input_tokens"])
                    count_s = (time.monotonic() - start) / len(counts)
                    still = client.status()
                    assert still["state"] == "standby" and still["total"] == i
                    assert still["info"]["standby_counts"] == 3 * (i + start_cold)
                guard()
                start = time.monotonic()
                answer = client.call(MESSAGE, body(step), "project")
                wall = time.monotonic() - start
                after = client.status()
                row = after["rows"][-1]
                info = after["info"]
                assert info.get("reloads", 0) == i + start_cold
                assert info.get("host_reuses", 0) == (0 if reload_tokenizer else i + start_cold)
                assert after["total"] == i + 1 and row["status"] == 200
                assert row["excerpts"] == (step - 1 if trim else 2)
                assert all(n == row["input"] for n in counts)
                if trim:
                    current = row["trimmed_excerpts"]
                    assert prior_trim <= current <= step - 3 and current >= 11
                    assert not counts or current == count
                    assert (row.get("trim_saved", 0) > 0) == (current > prior_trim)
                    prior_trim = current
                assert row.get("symbol_lines", 0) == int(symbols)
                if i:
                    if not growth or not disk or i == len(steps) - 1:
                        assert bool(row.get("disk_hits")) == disk
                    assert row.get("disk_hits", 0) == row["reused"]
                    assert row["indexed_excerpts"] == (steps[i - 1] - 1 if trim else 2)
                expected = setting.exact if setting else EXPECTED
                exact = "".join(p.get("text", "") for p in answer["content"]).strip() == expected
                print(
                    json.dumps(
                        dict(
                            index=i,
                            start_cold=start_cold,
                            bits=bits,
                            ssd=disk,
                            exact=exact,
                            reloads=info.get("reloads", 0),
                            host_reuses=info.get("host_reuses", 0),
                            freed_mib=info.get("standby_freed_mib"),
                            idle_mib=info.get("standby_active_mib"),
                            active_mib=row["active_mib"],
                            preflights=len(counts),
                            count_s=round(count_s, 5) if counts else None,
                            input=row["input"],
                            output=row["output"],
                            reused=row["reused"],
                            excerpts=row["excerpts"],
                            symbol_lines=row.get("symbol_lines", 0),
                            trimmed_excerpts=row.get("trimmed_excerpts", 0),
                            trim_saved=row.get("trim_saved", 0),
                            disk_root_saved=row.get("disk_root_saved", 0),
                            disk_trim_saved=row.get("disk_trim_saved", 0),
                            disk_parts=row.get("disk_parts", 0),
                            tool_anchor=row.get("tool_anchor", 0),
                            trim_anchor=row.get("trim_anchor", 0),
                            disk_saved=row.get("disk_saved", 0),
                            disk_mib=row.get("disk_mib", 0),
                            disk_s=row.get("disk_s", 0),
                            recovery_s=recovery,
                            queue_s=row["wait_s"],
                            startup_s=info["startup"]["ready_s"],
                            ttft_s=row["ttft_s"],
                            wall_s=round(wall, 4),
                        )
                    ),
                    flush=True,
                )
                if bits == 16 and not exact:
                    raise RuntimeError("Lost target on a native-KV task")
            guard()
        finally:
            gateway.stopping.set()
            gateway.pending.set()
            job.result(timeout=120)
            assert not session_path(port[0]).exists()
    print(json.dumps(system))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", nargs="?", default="qwen4")
    parser.add_argument("--ssd", action="store_true")
    parser.add_argument("--start-standby", action="store_true")
    parser.add_argument("--trim-excerpts", action="store_true", help="use 14 then 15 build logs")
    parser.add_argument(
        "--growth", action="store_true", help="append logs through multiple trim boundaries"
    )
    parser.add_argument(
        "--keep-symbols", action="store_true", help="check named values through restarts"
    )
    parser.add_argument(
        "--preflight-only", action="store_true", help="Compare counters without loading weights"
    )
    parser.add_argument("--kv-bits", type=int, choices=(4, 8, 16), default=16)
    parser.add_argument(
        "--reload-tokenizer", action="store_true", help="control: reload CPU assets on every wake"
    )
    args = parser.parse_args()
    if args.growth and not args.trim_excerpts:
        parser.error("--growth requires --trim-excerpts")
    if args.trim_excerpts and (not args.keep_symbols or args.preflight_only):
        parser.error("the long exercise requires --keep-symbols and real generations")
    if args.preflight_only:
        preflight(args.model, args.keep_symbols)
    else:
        test(
            args.model,
            disk=args.ssd,
            bits=args.kv_bits,
            start_cold=args.start_standby,
            reload_tokenizer=args.reload_tokenizer,
            symbols=args.keep_symbols,
            trim=args.trim_excerpts,
            growth=args.growth,
        )
