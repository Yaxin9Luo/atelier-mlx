![Atelier MLX runs Qwen on Apple silicon. Qwen3.8-27B decoded tool calls at 16.38 tokens/s with single steps and 24.47 with MTP width 3 on an M4 Max.](docs/atelier.svg)

[简体中文](README.zh-CN.md) · [Setup](docs/quickstart-en.md) · [Connect a client](docs/clients.md) · [27B results](benchmarks/agent27.md) · [4B results](benchmarks/README.md) · [MIT](LICENSE)

**Atelier MLX runs Qwen locally for coding agents on Apple silicon.** Use Claude Code, Codex CLI or your own client. Keep a project warm across interruptions, check whether the next tool result will fit, and release the model while your tests run. The dashboard shows what the engine actually reused and where each request spent its time.

## What changes on a 36 GiB Mac?

We tested 4-bit Qwen3.8-27B on one M4 Max. These are separate experiments with different baselines.

| Workload | Baseline | With the change |
| --- | ---: | ---: |
| Decode the next tool call | 16.38 tok/s | **24.47 tok/s** with MTP 3 |
| Return to the same prompt after a detour | 13.973 s to first token | **54 ms** with a 320 MiB idle cache |
| Fit a four-file task in 2,304 positions | 3/4 phases with full history | **4/4** with one client handoff |

**What held up.** Multi-token prediction (MTP) improved decode throughput by 49%. All 30 warm generations across five settings matched their greedy references. Every setting picked the intended tool on just **4 of 6** trials. The fast return reused 1,836 of 1,837 positions while the model was resident. A changed prefix can miss the cache. The small-window task used our test client, one run per setting. [Inspect the runs and failures](benchmarks/agent27.md)

## Replay a real Claude Code session

From a clone, Python 3.11+ can open the measured sessions as a standalone HTML file. No model, server or API key is required.

```sh
git clone https://github.com/Yaxin9Luo/atelier-mlx.git
cd atelier-mlx
python3 -m benchmarks.replay_native --open
```

In the Chinese dashboard, switch from **27B 常规** to **27B 提前摘要**. Select request **#005**. That summary took 75.32 seconds and hit the 1,536-token output limit.

![Offline replay of the 27B early-compaction run. Requests 3 and 5 were summaries. Request 5 reached the output cap.](docs/overview.png)

**Faster decoding can still mean a longer job.** The installed Claude Code client used only Read and Edit on a controlled four-file task. Both runs passed all four external file checks. The aligned run took **109.13 s**. Forcing earlier summaries took **213.11 s** and broke the requested reply format. The two summaries consumed 131.59 s. Edit batching also changed. Each configuration ran once. [Inspect the 14 requests](benchmarks/agent27.md#native-claude-code)

The replay contains 12 runs and 132 requests, including [4B retries](benchmarks/serving.md#when-native-compaction-loses-the-task). Run `python3 -m benchmarks.replay27 --open` for 60 more requests covering handoffs and project switches. Select **上下文** to compare input, reused positions and reply space. Older system Python? Use `uv run --no-project --python 3.12 -m benchmarks.replay_native --open`.

## Run on your Mac

Use a native arm64 terminal with [uv](https://docs.astral.sh/uv/) or CPython 3.12. From the checkout, choose one model. The installer creates `.venv`. Only `fetch` downloads model weights.

### Start small with Qwen3 4B

```sh
./install.sh text
./atelier fetch qwen4
./atelier serve qwen4 --open --idle 600
```

The [text preset](https://huggingface.co/mlx-community/Qwen3-4B-Instruct-2507-4bit) downloads about 2.3 GB. For an existing checkpoint, replace `fetch` with `./atelier link qwen4 /path/to/model`. After `Ready`, open a second terminal in the checkout.

```sh
./atelier ask 'Explain prefix caching in two sentences.'
./atelier status
```

The [live dashboard](http://127.0.0.1:8765/) is local to this Mac. Ctrl+C shuts down the service. This example also stops after ten idle minutes.

### Use Qwen3.8-27B with a memory reserve

Stop the 4B service first. The vision preset downloads about 16.3 GB for the [model](https://huggingface.co/mlx-community/Qwen3.8-27B-4bit) and [MTP head](https://huggingface.co/mlx-community/Qwen3.8-27B-MTP-4bit). For existing files, replace `fetch` with `./atelier link qwen27 /path/to/model --draft /path/to/mtp`.

```sh
./install.sh vision
./atelier fetch qwen27
./atelier doctor
./atelier plan qwen27 --context 16384 --max-output 2048 --reserve-mib 5632
```

`plan` estimates a cold start without loading weights. If the estimated input limit is zero, free memory first. The following example leaves a 5.5 GiB margin for other apps. A sudden memory spike can still interrupt a request.

```sh
./atelier serve qwen27 --context 16384 --max-output 2048 --reserve-mib 5632 \
  --start-standby --cache-idle 120 --standby-after 300 --no-record --open
```

The CPU counter starts first. Weights load on the first admitted generation. Idle prefixes expire after two minutes and weights unload after five. The endpoint stays up. Add `--hot-mib 320` to keep small idle branches when RAM permits. Use a distinct session label per project.

```sh
./atelier count 'Explain this diff.' --max-tokens 512 --next-tokens 3000 --session project-a
```

This probe only counts the text shown. For the cost of real tools and history, send a complete Messages payload with `count --request`. [Connect Claude Code](docs/clients.md#claude-code) · [Connect Codex CLI](docs/clients.md#codex-cli) · [Plan a longer session](docs/quickstart-en.md)

## Who owns the memory?

**The client keeps the task. Atelier caches the computation.** If the model forgets a requirement after a summary, a cache hit cannot bring it back.

| Component | Responsibility |
| --- | --- |
| Claude Code, Codex CLI or your own agent | Sends current history and tool definitions, grants permissions, runs tools, returns results and decides when to summarize. The installed clients are unmodified. |
| [Atelier server](atelier_mlx/server.py) | Counts inputs, admits work, runs the model, validates supported tool-call formats and streams replies. Optional `--compact-tools` excerpts older tool results for inference. It can lose detail. |
| [Local cache](atelier_mlx/cache.py) | Restores matching attention KV and recurrent GDN state at the same boundary. RAM branches and SSD recovery have separate opt-in budgets. |
| [Optional handoff helpers](docs/quickstart-en.md#pick-up-after-a-reset) | `handoff save`, `check` and `brief` track file fingerprints and reported checks. The caller supplies the task, runs tests and passes the checked note to a new session. |

After a change to any tracked file, `brief` withholds stale results. Files outside the manifest are invisible to it. Our [experimental client](scripts/check_long_agent.py) uses [WindowBudget and Handoff](atelier_mlx/handoff.py) to rotate at a complete tool boundary. Starting the server alone never enables that policy in Claude Code.

## Measure the trade-offs

- **Prefix reuse.** On Qwen3-4B-Instruct-2507, changing only the last instruction reused 2,184 of 2,198 positions. Median engine time fell from 2.698 s to 0.885 s for 96 output tokens. The median of three paired speedups was **3.03×** with the changed ending and **2.98×** on exact retries. [Method](benchmarks/README.md) · [Raw timings](benchmarks/m4-max-qwen3-4b.csv) · `python3 -m benchmarks.replay --open`
- **Memory.** At 11,058 positions the 27B attention buffer used 704 MiB at native precision and 198 MiB at 4 bits. The last extension took longer with packed KV. Recurrent state needs a separate budget. Start with native precision and full tool results. [Cache measurements](benchmarks/agent27.md) · [Evidence retention](benchmarks/memory.md)
- **Decoding.** A separately registered DFlash 2 draft reached 25.03 tok/s on the tool prompts. It needed about 0.8 GiB more weight storage than MTP. The experimental copy path helped file rewrites and slowed fresh code in a short probe. [Serving experiments](benchmarks/serving.md) · [Earlier prototype](benchmarks/mtp27.md) · [Engine revisions](benchmarks/prefix27.md)

<details>
<summary>Why did an earlier 27B run reach 32.05 tok/s?</summary>

The [earlier prototype](benchmarks/mtp27.md) used a different prompt with 7,077 input positions. Its greedy decode median rose from **20.24** to **32.05 tok/s** with MTP width 3. The tool-call test above uses three shorter prompts. The prototype is a separate measurement, and its speedup cannot be multiplied by the 4B prefix result.

</details>

With the service stopped, use `./atelier bench qwen4 --repeat 3 --open` for a paired local benchmark. `./atelier tune qwen4` tests prefill chunk sizes. For a recorded session, run `./atelier report latest --open`. Reports distinguish queue time, first model token and decoding. The first visible character may come later.

## Local data and limits

One model worker serves a bounded queue on `127.0.0.1`. Messages, Chat Completions and stateless Responses implement [documented subsets](docs/clients.md). The 27B path is experimental. The four-file tests do not establish reliability on long, unconstrained repository tasks.

Keep `./atelier env` output private. The journal stores up to 240 metric records per run and omits prompts, replies, images and tool arguments. `--no-record` keeps metrics in RAM. **SSD snapshots are off by default and unencrypted when enabled.** Handoff manifests can also reveal file names. Inference has no cloud fallback. Third-party clients have their own network and logging settings. [Security and storage](SECURITY.md)

[Contribute](CONTRIBUTING.md) · [Report a bug](https://github.com/Yaxin9Luo/atelier-mlx/issues) · [MIT license](LICENSE)

Atelier builds on [MLX](https://github.com/ml-explore/mlx), [MLX-LM](https://github.com/ml-explore/mlx-lm) and [MLX-VLM](https://github.com/Blaizzy/mlx-vlm). The [presets](atelier_mlx/catalog.py) pin revisions and weight digests. Model files and client binaries are distributed separately under their own licenses.
