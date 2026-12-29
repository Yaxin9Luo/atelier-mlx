# Atelier MLX on Apple Silicon

[Home](../README.md) · [中文说明](../README.zh-CN.md) · [Client setup (中文)](clients.md) · [Benchmark method](../benchmarks/README.md)

Atelier serves one Qwen checkpoint on a Mac and shows where latency and unified memory go. It supports local Messages, Chat Completions and stateless Responses clients, including streaming and function calls. The agent keeps control of tools. The interface is in Chinese.

## Run

From the repository root, `python3 -m benchmarks.replay27 --open` opens five measured 27B runs in a single offline dashboard. Select a client handoff policy or switch between keeping and dropping the idle branch. For the 4B measurements use `python3 -m benchmarks.replay --open`. Both use only the Python 3.11+ standard library. `./atelier demo --open` is a separate simulated session with illustrative timings.

Use an arm64 terminal with [uv](https://docs.astral.sh/uv/) or CPython 3.12. Run these from the checkout. The service binds to `127.0.0.1:8765`. The first explicit download is about 2.3 GB.

```sh
./install.sh text
./atelier fetch qwen4
./atelier doctor
./atelier serve qwen4 --open --idle 600
```

From a second terminal in the same directory, run `./atelier ask 'How does a prefix cache work?'`. Stop with Ctrl+C. The idle timer counts inference traffic only. Visit `http://127.0.0.1:8765/` for the live dashboard.

For the Qwen3.8-27B vision and MTP path, stop the 4B instance, run `./install.sh vision`, then `./atelier fetch qwen27` and `./atelier serve qwen27 --open --idle 600`. Allow about 16.3 GB for this separate download. For existing trusted MLX files, skip `fetch` and point `./atelier link NAME DIRECTORY [--draft MTP_DIRECTORY]` at local copies.

The small preset is Qwen3-4B-Instruct-2507. Both models were run locally. The [27B agent tests](../benchmarks/agent27.md) cover short coding tasks and cache behavior on one Mac. Long multi-project sessions remain experimental.

For a first 27B session, stop the 4B process. Use `plan` to see how a 1 GiB attention budget would constrain a native KV cache. Planning never changes the service. The separate example below uses a fixed 16,384-token window, with a 2,048-token reply limit inside it.

```sh
./atelier plan qwen27 --kv-mib 1024 --hot-mib 320
./atelier serve qwen27 --context 16384 --max-output 2048 --cache-edits \
    --start-standby --cache-idle 120 --standby-after 300 --no-record --open
```

Add `--hot-mib 320` to the service to keep short idle branches. At native precision an attention position uses 64 KiB and each complete recurrent boundary adds about 147 MiB on this checkpoint. A branch needs both. Budget separately for weights, temporary memory, memory held by other apps and the client.

Before loading weights, try `./atelier plan qwen27 --context 16384 --max-output 2048 --reserve-mib 3072`. Adding the reserve asks for a live estimate of how much input would fit a cold wake today, leaving 3 GiB for other apps and reserving the full reply. Use the same `--reserve-mib 3072` on `serve` to apply that margin. A zero input limit may reflect memory pressure or insufficient space for even one input plus this reply. No memory is allocated or held by the planner. For a running service, use `count` against the actual messages instead.

With a positive reserve the worker also checks available memory while running. If shedding idle state fails to restore the margin, the turn ends early. Enable `--start-standby` or `--standby-after` so the interrupted worker can unload weights and keep the CPU counter alive. The request fails with HTTP 429, or 503 with shutdown if standby is disabled. An already-open stream receives an error event. Discard any incomplete reply, including partial tool arguments. The server never replays the interrupted job. Sudden demand from other applications can still cause swap or a protective shutdown.

## Connect a client

For a local Chat Completions call with the Python standard library, run this from the checkout in the second terminal. The subshell limits the temporary environment to the example. Avoid shell tracing, which can print credentials.

```sh
(
  set +x
  settings=$(./atelier env openai) || exit 1
  eval "$settings"
  .venv/bin/python examples/local_chat.py
)
```

The server accepts `POST /v1/messages`, `POST /v1/chat/completions` and `POST /v1/responses`, including HTTP streaming and declared functions. Include the complete history on every request. Supply an `Authorization: Bearer …` or `x-api-key` header. Remote images, hosted tools, `previous_response_id`, strict structured outputs and WebSockets are outside the supported subset. See [Claude Code and Codex CLI shell examples](clients.md).

Use `GET /ready` before the first request. It returns HTTP 200 when the worker can admit work and 503 while loading, warming, waiting for memory, draining or at queue capacity. `GET /health` stays a liveness check. Both return `state` and `waiting`. A successful probe cannot reserve a queue slot.

Hybrid models run a private, capped warm-up before admitting requests. The runtime clears that state before enabling SSD snapshots. A persistent warning, critical pressure or excessive swap activity during startup stops the load. Close other memory-intensive workloads before retrying.

For repeated variations of the last question on a shared document, try `./atelier serve qwen27 --cache-edits`. It can save a finer recurrent checkpoint inside the last 128 positions. The first edit can take longer and keep one more state in RAM. Later edits must share that prefix to benefit. This option changes prefill grouping and can affect floating-point results. Leave it off for one-off prompts. Full-attention text models already rewind to individual positions.

## Leave the endpoint up while you work

```sh
./atelier serve qwen4 --start-standby --cache-idle 120 --standby-after 300 --no-record
```

This optional configuration starts a CPU token counter, loads weights on the first valid generation, evicts idle prefixes after two minutes and unloads weights after five minutes. Model and KV timers ignore token counts. The endpoint and credential stay valid across wakes. Add `--idle` to shut the endpoint down after inactivity, including counts. A cold request pays for model startup. Include queue time in comparisons. An oversized request can return HTTP 400 before model load. When the state is `headroom`, counts can still run, `/ready` returns 503 and a generation with insufficient memory returns 429. System pressure protection can still close the service.

The client must continue sending its history. SSD restore requires separate opt-in and a full model fingerprint at service startup. The [agent memory guide](agent-memory.md) covers the limits of persistent state.

Try a local budget probe before sending large inputs. In a second terminal, run

```sh
./atelier count 'Summarize this change' --max-tokens 512 --next-tokens 3000
./atelier count --request --json --session project-a < request.json
```

The second command accepts a Messages request on stdin. Count the same history, tools, images and scope you will actually use. `atelier.fits` describes the window, not free RAM. A fitting standby request also reports `atelier.wake.estimated_room` and `minimum_mib`. The server checks again before loading. A successful count can report an oversized prompt. No generation or reservation follows a count.

### What survives repeated compaction?

Keep the authoritative transcript in the client. Start with the client's own handoff and keep a record of decisions, affected files and checks to rerun. Use `--compact-tools` only if you can tolerate incomplete older results. The service can excerpt long, completed text results. It leaves the newest tool exchange and all user instructions intact. If you know which settings matter at the start, `--compact-tools --keep-symbols` also looks for up to two matching source fragments per excerpt. The extra text consumes context.

For example, the opening request can name `replica_port`. A later assignment to this name in a tool log may survive a cut. Matching uses text and can pick up unrelated variables or comments. Confirm the value from the actual file. The [paired controls](../benchmarks/memory.md#source-fields-across-tool-cuts) show where this helped and where only the client can preserve evidence.

If the user names a line later, `--compact-tools --follow-lines` can bring up to two citations such as `pkg/model.py:37` back into the earlier Read receipt. This requires the full result in the client history and may trigger a long prefill. Add `--warm-lines` only when a small, sparse source file is likely to come up again. The server can retain up to two short lines before a question arrives. It uses ordinary citation selection for explicit requests. A missed guess may cost more. Check the current file before editing. [Paired costs and full-file counterexample](../benchmarks/memory.md#anticipating-a-later-file-citation).

### Pick up after a reset

Keep the task and its active constraints in a file the client can reopen. From the checkout, point these commands at a project with the named files. Supply only test results you actually observed.

```sh
./atelier handoff save --root ./work --session order-fix --task TASK.md \
  --edited src/fee.py --watch tests/test_fee.py --watch pyproject.toml --failed unit
./atelier handoff brief --root ./work --session order-fix --task TASK.md \
  --inspect src/fee.py --inspect tests/test_fee.py
```

Review the note and give it to a fresh client in that project along with the next request. It lists paths and reported test labels. It contains no source, terminal output or generated summary. Every tracked file is verified, even one omitted from the note. On any change, `brief` exits with no note. Run `handoff check` with the same root, session and task, inspect changes and repeat affected checks. The service never submits the note. Files outside the manifest and changes in the test environment are invisible to the check.

## Measure

In the request chart choose **新算**. The dashed line is the effective input length. The solid line subtracts the matching positions actually reused. Gaps include failed requests and missing cache counters. A context replacement can shrink the first line and raise the second. Check latency and the task outcome separately.

With the server stopped, `./atelier bench qwen4 --repeat 3 --open` compares two kinds of prefix reuse with empty caches. It excludes model loading and a warm-up. Identical generated token IDs are required for timing ratios. `./atelier tune qwen4` separately calibrates prefill chunks on short synthetic prompts. With a draft head, `tune` compares verification widths instead. Use `--no-profile` on the next launch to ignore the result.

`./atelier runs` and `./atelier report latest --open` produce offline replay without a resident model. The journal keeps at most 240 metric records per run. The monitor omits prompt text, outputs, images, tool arguments and private reasoning.

## Boundaries

- There is one accelerator worker and a bounded queue. `--queue` controls wait slots. Different `X-Atelier-Session` values do not share the active prompt cache. This is a single-user service.
- The default data root is `~/Library/Application Support/AtelierMLX`. Set `ATELIER_HOME` to an owned, private directory to change it. `env` emits a transient local credential. Avoid printing or logging it.
- Use `--no-record` to keep counters in memory. SSD snapshots are off by default. `--ssd-mib` enables **unencrypted, sensitive activations**. Use `./atelier cache` to inspect and `./atelier cache clear --yes` to clear all snapshots while idle.
- Explicit install and download steps can contact package and model hosts. The inference process has no remote fallback. A third-party agent may have independent network, permission and retention settings. Test client transport with `.venv/bin/python scripts/check_clients.py` using a deterministic local fixture on macOS.

See [release notes](release.md) for the distribution boundary. Checkpoint files, private runs and credentials live outside this repository.
