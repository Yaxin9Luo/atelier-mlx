from __future__ import annotations

import argparse
import http.client
import json
import os
import shlex
import signal
import sys
from dataclasses import replace
from pathlib import Path

from . import __version__
from .capacity import cold_window, compact_at, describe, describe_cold, estimate
from .config import (
    Hardware,
    Model,
    home,
    link,
    load_json,
    packages,
    pressure,
    registry,
    require_runtime,
    resolve,
    safe_name,
    save,
)
from .memory import read_vm, start_budget
from .protocol import COUNT, MAX_BODY
from .server import Gateway, serve, session_path
from .telemetry import device_lock, load_run
from .tune import calibrate, choose_plan


def number(lo, hi):
    def validate(v):
        v = int(v)
        if not lo <= v <= hi:
            raise argparse.ArgumentTypeError(f"expected {lo}..{hi}")
        return v

    return validate


def parser():
    p = argparse.ArgumentParser(prog="atelier-mlx", description="Local Qwen agents for Apple Silicon")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="command", required=True)

    def command(name, desc):
        return sub.add_parser(name, help=desc, description=desc)

    doctor = command("doctor", "Inspect the Mac and linked model budgets, without loading weights")
    doctor.add_argument("--json", action="store_true")
    command(
        "fetch", "Download public weights from Hugging Face (qwen4 ~2.3 GB, qwen27 + draft ~16.3 GB)"
    ).add_argument("name", choices=("qwen4", "qwen27"))
    ref = command("link", "Register existing local weights by reference")
    ref.add_argument("name")
    ref.add_argument("directory", type=Path)
    ref.add_argument("--draft", type=Path)
    ref.add_argument("--replace", action="store_true")
    command("unlink", "Forget a reference, never remove weights").add_argument("name")
    from .project import register

    register(command("handoff", "Save and verify a local, metadata-only coding checkpoint"))
    cache = command(
        "cache", "Inspect optional SSD snapshots, or explicitly clear all of them while stopped"
    )
    cache.add_argument("action", nargs="?", choices=("status", "clear"), default="status")
    cache.add_argument("--yes", action="store_true", help="required for clear")
    bench = command("bench", "Compare exact repeats and changed suffixes against cold prompts")
    bench.add_argument("name")
    bench.add_argument("--repeat", type=number(2, 6), default=2)
    bench.add_argument("--no-profile", action="store_true")
    bench.add_argument("--block", type=int, choices=(1, 2, 3, 5, 8))
    bench.add_argument("--open", action="store_true", help="open the offline report after unloading")
    tune = command("tune", "Compare short cold prompts on this Mac and save a local profile")
    tune.add_argument("name")
    tune.add_argument(
        "--repeat", type=number(2, 6), default=2, help="timed passes per prompt (default 2)"
    )
    launch = command("serve", "Run the loopback dashboard and APIs with one model")
    plan = command("plan", "Estimate attention and recurrent memory without loading weights")
    plan.add_argument("--json", action="store_true")
    for cmd in (launch, plan):
        cmd.add_argument("name")
        cmd.add_argument("--context", type=int, help="total input + output positions")
        cmd.add_argument("--max-output", type=int)
        cmd.add_argument(
            "--reserve-mib",
            type=number(0, 1048576),
            default=0 if cmd is launch else None,
            help="extra MiB for other apps at load, admission and during generation. May interrupt a request (0 disables)"
            if cmd is launch
            else "estimate a cold standby wake with this many MiB for other apps. Use 0 for no margin",
        )
        cmd.add_argument(
            "--kv-bits",
            type=int,
            choices=(4, 8, 16),
            default=16,
            help="Attention KV precision. 4/8 are lossy, may slow prefill and never quantize GDN",
        )
        cmd.add_argument(
            "--kv-group",
            type=int,
            choices=(32, 64),
            default=64,
            help="Values sharing an affine scale and bias. Smaller groups cost more space and can preserve detail with packed KV",
        )
        cmd.add_argument(
            "--hot-mib",
            type=number(0, 4096),
            default=0,
            help="reserve a RAM budget in MiB for idle text sessions and branches (0 disables)",
        )
        cmd.add_argument(
            "--kv-mib",
            type=number(1, 32768),
            help="Target active attention MiB including a spare page. May reduce the default context. Excludes recurrent states, drafts and workspace",
        )
    launch.add_argument("--open", action="store_true", help="open dashboard in the default browser")
    launch.add_argument("--prefill", type=int)
    launch.add_argument(
        "--aligned-prefill",
        action="store_true",
        help="Reuse only complete prefill chunks or exact retries on text models. Reduces shape changes at an extra input cost.",
    )
    launch.add_argument(
        "--resume-input",
        action="store_true",
        help="on disconnect keep only a verified text input prefix in RAM (off by default)",
    )
    launch.add_argument(
        "--tiled-verify",
        action="store_true",
        help="Experimental 4-bit hybrid text verification with on-demand recurrent rollback",
    )
    launch.add_argument(
        "--lookup",
        type=int,
        choices=(5, 8, 16),
        help="Experimental verified prompt copying on text turns. Requires native KV",
    )
    launch.add_argument(
        "--grouped-kv",
        action="store_true",
        help="Experimental shared key and value reads for supported 4/8-bit affine KV",
    )
    launch.add_argument("--block", type=int, choices=(1, 2, 3, 5, 8))
    launch.add_argument("--mode", choices=("off", "low", "medium", "xhigh"), default="off")
    launch.add_argument(
        "--max-identical-rounds",
        type=number(2, 64),
        default=0,
        help="Reject the next generation after N identical text tool exchanges. Off by default. Avoid for polling tasks.",
    )
    launch.add_argument("--no-profile", action="store_true")
    launch.add_argument(
        "--max-failed-rounds",
        type=number(2, 64),
        default=0,
        help="Stop after N consecutive text Messages batches in which every tool explicitly failed. Off by default.",
    )
    launch.add_argument(
        "--compact-tools",
        action="store_true",
        help="allow lossy excerpts of older, completed text tool results near the context limit",
    )
    launch.add_argument(
        "--trim-excerpts",
        action="store_true",
        help="with --compact-tools, shorten older excerpts again only if the full reply reserve still does not fit",
    )
    launch.add_argument(
        "--keep-symbols",
        action="store_true",
        help="with --compact-tools, try to keep two short fragments matching names or path:line references in the opening user turn",
    )
    launch.add_argument(
        "--follow-lines",
        action="store_true",
        help="with --compact-tools, resurface up to two path:line citations from the latest user message in old Read receipts. May require fresh prefill",
    )
    launch.add_argument(
        "--warm-lines",
        action="store_true",
        help="with --follow-lines, keep up to two likely source lines from a small sparse Read ahead of a question",
    )
    launch.add_argument(
        "--cache-edits",
        action="store_true",
        help="hybrid only: spend extra prefill and memory to reuse repeated edits near the end",
    )
    launch.add_argument(
        "--ssd-mib",
        type=number(0, 32768),
        default=0,
        help="opt in to sensitive local KV and recurrent checkpoints, including digest-only excerpt boundaries with --compact-tools (0 disables)",
    )
    launch.add_argument("--no-record", action="store_true", help="only keep metrics in memory")
    launch.add_argument(
        "--ssd-step",
        type=number(0, 65536),
        default=0,
        help="Opt into incremental SSD writes every N new positions (512–65536) with --ssd-mib",
    )
    launch.add_argument(
        "--cache-idle",
        type=number(0, 86400),
        default=0,
        help="expire parked branches individually and clear RAM prefixes after N idle seconds (0 disables)",
    )
    launch.add_argument(
        "--start-standby",
        action="store_true",
        help="start with the CPU tokenizer only. The first generation loads local weights",
    )
    launch.add_argument(
        "--standby-after",
        type=number(0, 86400),
        default=0,
        help="unload idle weights after N seconds or sooner on memory pressure. Keep the local endpoint and CPU counter up (0 disables)",
    )
    launch.add_argument(
        "--queue", type=number(1, 12), default=3, help="FIFO wait slots, not parallel GPUs"
    )
    launch.add_argument(
        "--idle",
        type=number(0, 86400),
        default=0,
        help="exit after this many idle seconds (default 0, disabled)",
    )
    ask = command("ask", "Send one local request. Omit the prompt to read stdin")
    ask.add_argument("prompt", nargs="?")
    ask.add_argument("--max-tokens", type=number(1, 32768), default=256)
    ask.add_argument("--session", default="local")
    count = command("count", "Check the real input, reply and next-turn budget without generation")
    count.add_argument("prompt", nargs="?", help="one user message, defaults to stdin")
    count.add_argument(
        "--request", action="store_true", help="read an entire Messages request as JSON from stdin"
    )
    count.add_argument("--max-tokens", type=number(1, 2**31 - 1), help="requested reply reserve")
    count.add_argument(
        "--next-tokens",
        type=number(0, 2**31 - 1),
        help="expected context growth including tool results before the next call",
    )
    count.add_argument("--session", default="local")
    count.add_argument("--json", action="store_true", help="return the full budget object")
    env = command("env", "Print ephemeral shell exports for a local client. Treat stdout as secret")
    env.add_argument("client", choices=("claude", "openai", "codex"))
    env.add_argument(
        "--agent-context",
        action="store_true",
        help="opt in to Claude Code's early native auto-compaction for this local window",
    )
    env.add_argument(
        "--client-percent",
        type=number(1, 100),
        help="override the --agent-context trigger (1–100%% of Claude Code's 100k reference, no change to the local window)",
    )
    env.add_argument(
        "--session", default="local", help="use a distinct cache namespace for each project"
    )
    state = command("status", "Show counters for the running service")
    for cmd in (launch, ask, count, env, state):
        cmd.add_argument("--port", type=number(1024, 65535), default=8765)
    demo = command("demo", "Build an offline demo dashboard with clearly labeled synthetic traffic")
    report = command("report", "Build an offline dashboard from a local metrics run")
    report.add_argument("run", nargs="?", default="latest")
    for cmd in (demo, report):
        cmd.add_argument("--out", type=Path)
        cmd.add_argument(
            "--open", action="store_true", help="open the exported file in your default browser"
        )
    command("runs", "List the latest 20 local runs")
    return p


def doctor(as_json):
    hw = Hardware.detect()
    memory = read_vm()
    info = dict(
        version=__version__,
        python=sys.version.split()[0],
        machine=hw.public(),
        pressure=pressure(),
        packages=packages(),
        models=[],
    )
    if memory:
        info["free_file_mib"] = memory.reclaimable
    for alias in registry():
        try:
            m = resolve(alias)
            plan, tuned = choose_plan(m, hw)
            item = dict(m.public(), plan=plan.public(), tuned=bool(tuned), minimum_mib=start_budget(m))
            if memory:
                item["headroom_ok"] = memory.pressure == 1 and memory.reclaimable >= start_budget(m)
            info["models"].append(item)
        except (OSError, KeyError, ValueError, TypeError):
            info["models"].append(dict(alias=alias, error="check files, budget and config"))
    if as_json:
        print(json.dumps(info, indent=2, ensure_ascii=False))
        return
    print(
        f"Atelier MLX {__version__}   {hw.chip}   {info['machine']['memory_gib']:g} GiB   pressure {info['pressure']}"
    )
    print("  ".join(k + " " + (v or "—") for k, v in info["packages"].items()))
    if memory:
        print(f"Free + file-backed {memory.reclaimable} MiB · estimate before model load")
    for item in info["models"]:
        if item.get("error"):
            print(item["alias"], item["error"])
            continue
        p = item["plan"]
        print(
            f"  {item['alias']} · {item['family']} {item['bits']}-bit · {item['weights_gib']} GiB · "
            f"context {p['context']} · output {p['output']} · prefill {p['prefill']} · "
            f"block {p['block']}/{p['long_block']} · "
            + ("tuned" if item["tuned"] else "default")
            + f" · load floor {item['minimum_mib']} MiB"
            + (" · WAIT for more free memory" if item.get("headroom_ok") is False else "")
        )
    if not info["models"]:
        print("No weights linked. Try './atelier demo' or './atelier link NAME LOCAL_DIR'.")


def claude_limits(context, cap, *, percent=None):
    """Translate a local budget to the client's 100k reference window.

    This is a trigger hint, never a guarantee about a large incoming tool
    result. Claude Code owns compaction and may reserve additional positions.
    """
    if percent is None:
        percent = compact_at(context, cap) // 1000
    if type(percent) is not int or not 1 <= percent <= 100:
        raise ValueError("The local budget cannot be expressed as a percentage of 100000")
    return dict(CLAUDE_CODE_AUTO_COMPACT_WINDOW="100000", CLAUDE_AUTOCOMPACT_PCT_OVERRIDE=str(percent))


def codex_provider(port):
    """One TOML override referencing the token and scope by environment name.

    Keep the bearer token out of shell arguments, config files and process lists.
    """
    if type(port) is not int or not 1024 <= port <= 65535:
        raise ValueError("Invalid local port")
    return (
        'model_providers.atelier={name="Atelier",'
        f'base_url="http://127.0.0.1:{port}/v1",env_key="ATELIER_LOCAL_TOKEN",'
        'wire_api="responses",supports_websockets=false,request_max_retries=0,stream_max_retries=0,'
        'env_http_headers={"X-Atelier-Session"="ATELIER_SESSION"}}'
    )


def count_request(a, name):
    if a.prompt is not None and a.request:
        raise ValueError("Use --request with stdin only")
    text = a.prompt if a.prompt is not None else sys.stdin.read(MAX_BODY + 1)
    if len(text) > MAX_BODY:
        raise ValueError("Local input exceeds request size limit")
    if a.request:
        try:
            body = json.loads(text)
        except (ValueError, RecursionError) as e:
            raise ValueError("Expected a Messages JSON object on stdin") from e
        if not isinstance(body, dict) or not isinstance(body.get("messages"), list):
            raise ValueError("Expected a Messages JSON object on stdin")
    else:
        body = dict(messages=[dict(role="user", content=text)])
    if body.get("model", name) not in (name, "local"):
        raise ValueError("Request model does not match this endpoint")
    body.update(model=name, atelier_preflight=True)
    if a.max_tokens is not None:
        body["max_tokens"] = a.max_tokens
    if a.next_tokens is not None:
        body["atelier_next_tokens"] = a.next_tokens
    try:
        data = json.dumps(body, ensure_ascii=False, allow_nan=False).encode()
    except (ValueError, RecursionError) as e:
        raise ValueError("Invalid Messages request") from e
    if len(data) > MAX_BODY:
        raise ValueError("Local input exceeds request size limit")
    return data


def format_count(payload):
    data = payload["atelier"]
    lines = [
        f"{payload['input_tokens']:,} input + {data['requested_output']:,} reply / {data['context']:,} total",
        f"{data['headroom']:,} positions left after reservation · {data['max_output_now']:,} maximum output now",
        f"{data['next_tokens']:,} expected growth · context action {data['action']}",
        f"{data['input_attention_bytes'] / 1048576:.2f} MiB attention for the input before page rounding",
    ]
    if tool := data.get("tool_window"):
        lines.append(
            f"{tool['excerpts']:,} excerpts · {tool['saved_tokens']:,} positions saved by the new cut"
        )
        if tool.get("trimmed_excerpts"):
            lines.append(
                f"{tool['trimmed_excerpts']:,} older excerpts shortened · "
                f"{tool['trim_saved']:,} of the new savings from shortening"
            )
    if wake := data.get("wake"):
        estimate = "room estimated" if wake["estimated_room"] else "insufficient or unknown headroom"
        lines.append(f"Standby · {wake['minimum_mib']:,} MiB estimated wake floor · {estimate}")
        if not wake["estimated_room"]:
            lines.append("Wait for memory before generating. Counting remains available.")
    if resident := data.get("resident"):
        estimate = "room estimated" if resident["estimated_room"] else "insufficient or unknown room"
        lines.append(
            f"Resident · {resident['fresh_mib']:,} MiB before cache credit · {estimate} "
            f"(includes {resident['reserve_mib']:,} MiB reserve)"
        )
    return "\n".join(lines)


def client(a):
    path = session_path(a.port)
    if not path.exists():
        raise ValueError("Local server is not running on this port")
    meta = path.stat()
    if path.is_symlink() or meta.st_uid != os.getuid() or meta.st_mode & 0o077:
        raise ValueError("Unsafe local session file")
    cfg = load_json(path)
    if type(cfg.get("pid")) is not int or cfg["pid"] <= 0:
        raise ValueError("Invalid local session")
    try:
        os.kill(cfg["pid"], 0)
    except OSError as error:
        raise ValueError("Local session has expired") from error
    url = f"http://127.0.0.1:{a.port}"
    if cfg.get("url") != url:
        raise ValueError("Invalid local session")
    name = safe_name(cfg["model"])
    token = cfg["token"]
    conn = http.client.HTTPConnection("127.0.0.1", a.port, timeout=3600)
    try:
        headers = {
            "Authorization": "Bearer " + token,
            "Content-Type": "application/json",
            "X-Atelier": "board",
        }
        if a.command == "env":
            # Refuse to activate an expired session or an unrelated listener.
            conn.request("GET", "/v1/models", headers=headers)
            r = conn.getresponse()
            advertised = json.loads(r.read())["data"][0] if r.status == 200 else {}
            if advertised.get("id") != name:
                raise ValueError("Session expired")
            scope = safe_name(a.session)
            context, cap = advertised["context_window"], advertised["max_output_tokens"]
            if type(cap) is not int or type(context) is not int or not 0 < cap < context:
                raise ValueError("Invalid local limits")
            if a.agent_context and a.client != "claude":
                raise ValueError("--agent-context is for Claude Code. Use ATELIER_COMPACT_AT with Codex")
            if a.client_percent is not None and not a.agent_context:
                raise ValueError("--client-percent requires env claude --agent-context")
            if a.client == "claude":
                early = claude_limits(context, cap, percent=a.client_percent) if a.agent_context else {}
                print("unset ANTHROPIC_API_KEY")
                values = dict(
                    ANTHROPIC_AUTH_TOKEN=token,
                    ANTHROPIC_BASE_URL=url,
                    ANTHROPIC_MODEL=name,
                    ANTHROPIC_DEFAULT_SONNET_MODEL=name,
                    ANTHROPIC_DEFAULT_HAIKU_MODEL=name,
                    ANTHROPIC_DEFAULT_OPUS_MODEL=name,
                    ANTHROPIC_CUSTOM_HEADERS=f"X-Atelier-Session: {scope}",
                    CLAUDE_CODE_ATTRIBUTION_HEADER="0",
                    CLAUDE_CODE_MAX_OUTPUT_TOKENS=str(cap),
                    CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1",
                    **early,
                )
            elif a.client == "codex":
                values = dict(
                    ATELIER_LOCAL_TOKEN=token,
                    ATELIER_MODEL=name,
                    ATELIER_BASE_URL=url + "/v1",
                    ATELIER_CODEX_PROVIDER=codex_provider(a.port),
                )
            else:
                values = dict(OPENAI_API_KEY=token, OPENAI_BASE_URL=url + "/v1", ATELIER_MODEL=name)
            values.update(
                ATELIER_SESSION=scope,
                ATELIER_CONTEXT=str(context),
                ATELIER_OUTPUT=str(cap),
                ATELIER_COMPACT_AT=str(compact_at(context, cap)),
            )
            for k, v in values.items():
                print("export " + k + "=" + shlex.quote(v))
            return
        if a.command == "status":
            conn.request("GET", "/api/status", headers=headers)
        elif a.command == "count":
            headers["X-Atelier-Session"] = safe_name(a.session)
            conn.request("POST", COUNT, body=count_request(a, name), headers=headers)
        else:
            headers["X-Atelier-Session"] = safe_name(a.session)
            body = {
                "model": name,
                "messages": [{"role": "user", "content": a.prompt or sys.stdin.read()}],
                "max_tokens": a.max_tokens,
            }
            conn.request("POST", "/v1/chat/completions", body=json.dumps(body).encode(), headers=headers)
        r = conn.getresponse()
        payload = json.loads(r.read())
        if r.status != 200:
            raise ValueError(f"Local server returned {r.status}")
        if a.command == "count" and not a.json:
            print(format_count(payload))
            return
        print(
            payload["choices"][0]["message"]["content"]
            if a.command == "ask"
            else json.dumps(payload, indent=2)
        )
    finally:
        conn.close()


def report_progress(label, lap, axis, opt, row):
    line = f"{label:5}  {axis} {opt:>4}  "
    if row:
        line += f"pass {lap}  {row['seconds']:.3f} s  {row['decode_tps']:.1f} tok/s  match={row['same']}"
    else:
        line += "warmup"
    print(line, flush=True)


def exit_on_signal(*_):
    raise KeyboardInterrupt


def open_dashboard(port):
    import webbrowser

    if not webbrowser.open(f"http://127.0.0.1:{port}/"):
        print("Open the local URL above to see the dashboard.", file=sys.stderr)


def execute(a):
    if a.command == "handoff":
        from .project import run

        return run(a)
    if a.command == "doctor":
        return doctor(a.json)
    if a.command == "fetch":
        from .catalog import fetch

        fetch(a.name)
        print(f"Verified and linked {a.name}.")
        return
    if a.command == "link":
        model = Model.inspect(a.name, a.directory, a.draft)
        link(model, a.replace)
        print(
            f"Linked {model.alias} ({model.public()['weights_gib']} GiB). No weights copied or loaded."
        )
        return
    if a.command == "cache":
        from .config import MIB, private_dir
        from .cursors import markers
        from .snapshots import files

        root = home() / "snapshots"
        if root.is_symlink():
            raise ValueError("Expected a private snapshots folder, not a link")
        if root.is_dir():
            private_dir(root)
        if a.action == "clear":
            if not a.yes:
                raise ValueError("Add --yes to remove all local SSD checkpoints")
            with device_lock():
                for path in markers(root) + files(root):
                    path.unlink()
        paths = files(root)
        size = sum(p.stat().st_size for p in paths + markers(root))
        print(f"{len(paths)} SSD checkpoints · {size / MIB:.2f} MiB")
        return
    if a.command == "unlink":
        reg = registry()
        if safe_name(a.name) not in reg:
            raise ValueError("Unknown model alias")
        del reg[a.name]
        save(home() / "models.json", reg)
        print(f"Unlinked {a.name}. Weights untouched.")
        return
    if a.command in ("status", "env", "ask", "count"):
        return client(a)
    if a.command == "runs":
        for path in sorted((home() / "runs").glob("*.json"), reverse=True)[:20]:
            data = load_run(path.stem)
            print(path.stem, data["info"]["model"]["alias"], data["total"], "requests")
        return
    if a.command in ("demo", "report"):
        from .report import demo, export

        data = demo() if a.command == "demo" else load_run(a.run)
        path = export(data, a.out)
        print(path)
        if a.open:
            import webbrowser

            webbrowser.open(path.as_uri())
        return
    hw = Hardware.detect()
    spec = resolve(a.name)
    if a.command == "plan":
        plan, _ = choose_plan(
            spec,
            hw,
            a.context,
            a.max_output,
            auto=False,
            hot_mib=a.hot_mib,
            kv_mib=a.kv_mib,
            kv_bits=a.kv_bits,
            kv_group=a.kv_group,
        )
        budget = estimate(spec, plan)
        cold = cold_window(spec, plan, read_vm(), a.reserve_mib) if a.reserve_mib is not None else None
        if a.json:
            report = dict(model=spec.public(), policy=plan.public(), budget=budget)
            if cold:
                report["cold_start"] = cold
            print(json.dumps(report))
        else:
            print(describe(spec, plan, budget))
            if cold:
                print("\n" + describe_cold(cold))
        return
    require_runtime(spec, hw)
    signal.signal(signal.SIGTERM, exit_on_signal)
    with device_lock():
        if a.command == "bench":
            from .bench import benchmark
            from .report import export

            plan, profile = choose_plan(spec, hw, block=a.block, auto=not a.no_profile)

            def progress(lap, row):
                print(
                    f"{lap} / {row['scenario']:7}  {row['input']} in · {row['reused']} reused · {row['ttft_s']:.3f} s TTFT · {row['seconds']:.3f} s total",
                    flush=True,
                )

            print(
                "Synthetic prefix test. Startup and warm-up excluded. Four requests per pass. SSD off.",
                flush=True,
            )
            data = benchmark(spec, hw, plan, a.repeat, profile, progress)
            save(home() / "runs" / (data["info"]["id"] + ".json"), data)
            if data["system"]["timing_unstable"]:
                print("Memory pressure or swap changed, or counters unavailable. Speed ratios withheld.")
            for item in data["info"]["benchmark"]:
                outcome = (
                    f"{item['paired']:.2f}x TTFT · {item['overall']:.2f}x total"
                    if item["valid"]
                    else "inconclusive"
                )
                print(item["scenario"], f"{item['matched']}/{item['count']} exact ·", outcome)
            path = export(data)
            print(path)
            if a.open:
                import webbrowser

                webbrowser.open(path.as_uri())
        elif a.command == "tune":
            print(
                f"Calibrating {spec.alias}. Warm-up + {a.repeat} passes, two synthetic prompts, no external calls.",
                flush=True,
            )
            profile = calibrate(spec, hw, a.repeat, report_progress)
            print(f"Profile saved: {profile['axis']}={profile['pick']} (baseline {profile['baseline']})")
        else:
            if not spec.vision and a.mode != "off":
                raise ValueError("Only non-thinking mode is supported for this text path")
            plan, profile = choose_plan(
                spec,
                hw,
                a.context,
                a.max_output,
                a.prefill,
                a.block,
                not a.no_profile,
                hot_mib=a.hot_mib,
                kv_mib=a.kv_mib,
                kv_bits=a.kv_bits,
                kv_group=a.kv_group,
            )
            if a.kv_mib is not None:
                print(
                    f"Active attention target {a.kv_mib} MiB. Context {plan.context} positions.",
                    flush=True,
                )
            if a.kv_bits < 16:
                print(
                    f"Opt-in {a.kv_bits}-bit KV (groups of {a.kv_group}) changes attention numerics. "
                    "Context admission limits are unchanged.",
                    flush=True,
                )
            if a.aligned_prefill:
                if spec.vision:
                    raise ValueError("--aligned-prefill is currently for full-attention text models")
                plan = replace(plan, aligned_prefill=True)
                print("Aligned prefill selected. Short edits can recompute an extra chunk.", flush=True)
            if a.grouped_kv:
                plan = replace(plan, grouped_kv=True)
                print(
                    "Experimental grouped KV selected. Unsupported layouts keep MLX attention.",
                    flush=True,
                )
            if a.tiled_verify:
                if not spec.vision or spec.bits != 4 or not spec.draft or plan.block < 3:
                    raise ValueError("--tiled-verify requires a 4-bit hybrid with draft block >= 3")
                plan = replace(plan, tiled_verify=True)
                print("Tiled verification on eligible hybrid text rounds.", flush=True)
            if a.lookup:
                if spec.bits != 4 or (
                    spec.vision and (spec.draft_kind != "mtp" or not spec.draft or plan.block < 2)
                ):
                    raise ValueError("--lookup requires 4-bit Qwen3 text or a 4-bit hybrid with MTP")
                plan = replace(plan, lookup=a.lookup)
                print("Prompt lookup is experimental and applies only to text turns.", flush=True)
            if a.resume_input:
                plan = replace(plan, resume_input=True)
            if a.cache_edits:
                if not spec.vision:
                    raise ValueError("--cache-edits requires a hybrid model. Text KV can already rewind")
                plan = replace(plan, cache_edits=True)
            if a.compact_tools or a.keep_symbols or a.trim_excerpts or a.follow_lines or a.warm_lines:
                plan = replace(
                    plan,
                    compact_tools=a.compact_tools,
                    keep_symbols=a.keep_symbols,
                    trim_excerpts=a.trim_excerpts,
                    follow_lines=a.follow_lines,
                    warm_lines=a.warm_lines,
                )
                print(
                    "Opt-in tool compaction: older tool outputs may be excerpted. Keep the full history in your client.",
                    flush=True,
                )
            gateway = Gateway(
                spec,
                plan,
                hw,
                mode=a.mode,
                capacity=a.queue,
                record=not a.no_record,
                idle=a.idle,
                cache_idle=a.cache_idle,
                standby_after=a.standby_after,
                start_standby=a.start_standby,
                reserve_mib=a.reserve_mib,
                max_identical_rounds=a.max_identical_rounds,
                max_failed_rounds=a.max_failed_rounds,
                tuned=bool(profile),
            )
            if a.ssd_step and (not a.ssd_mib or a.ssd_step < 512):
                raise ValueError("Use --ssd-step 512–65536 together with --ssd-mib")
            if a.ssd_mib:
                if a.no_record:
                    raise ValueError("Choose either --no-record or --ssd-mib")
                from .snapshots import Snapshots, namespace

                print(
                    "Opt-in SSD cache: private, unencrypted activation tensors. Checking model bytes…",
                    flush=True,
                )
                gateway.snapshots = Snapshots(namespace(spec, hw, plan), a.ssd_mib, interval=a.ssd_step)
                gateway.monitor.info["ssd_mib"] = a.ssd_mib
                if a.ssd_step:
                    gateway.monitor.info["ssd_step"] = a.ssd_step
            if profile:
                gateway.monitor.info["calibration"] = {
                    k: profile[k] for k in ("axis", "pick", "baseline", "report")
                }
            serve(gateway, a.port, announce=open_dashboard if a.open else None)


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        execute(args)
    except KeyboardInterrupt:
        print("Stopped.", file=sys.stderr)
        return 130
    except (OSError, ValueError, KeyError, RuntimeError, ImportError, http.client.HTTPException) as e:
        print(f"atelier-mlx: {e}", file=sys.stderr)
        return 1
    return 0
