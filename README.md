![Atelier MLX, local Qwen on Apple silicon. On a changed synthetic prompt, median engine time fell from 2.698 s to 0.885 s with prefix reuse on Qwen3 4B, M4 Max.](docs/atelier.svg)

[中文](README.zh-CN.md) · [Setup](docs/quickstart-en.md) · [4B](benchmarks/README.md) · [27B](benchmarks/mtp27.md) · [Clients](docs/clients.md) · [MIT](LICENSE)

**Atelier MLX runs Qwen on a Mac and shows where each request spends its time.** Connect Claude Code, Codex CLI or your own client to a local server. When an agent sends the same files with a new question, Atelier can skip the input it has already processed. The dashboard shows how much work it actually skipped.

## How much time does reuse save?

We gave Qwen3 4B a 144-row table, then changed the starting row in the last instruction. With **2,184 of 2,198 input positions reused**, the median wait for the first token fell from **1.844 s to 45 ms**. Generating the remaining tokens still took about 0.84 s.

| Input | First token | Total time | Speedup |
| --- | ---: | ---: | ---: |
| Repeat | 1.715 → 0.016 s | 2.560 → 0.856 s | **2.98×** |
| New suffix | 1.844 → 0.045 s | 2.698 → 0.885 s | **3.03×** |

Apple M4 Max, 36 GiB · Qwen3-4B-Instruct-2507, 4-bit · 96 tokens out · RAM only. Each row compares an empty prompt cache with reuse on a resident model. Times are medians of three runs per condition. Speedup is the median of the three paired ratios. **All six pairs produced identical greedy token IDs.**

The gain comes from avoiding repeated prefill. A new prompt with little overlap, a long answer or a different model can give very different results. [Inspect all 12 measurements](benchmarks/m4-max-qwen3-4b.csv) or [read the method](benchmarks/README.md).

### What changed for 27B?

With the full 4-bit Qwen3.8-27B resident, an exact retry of a 2,203-token prompt reused **2,202 positions**. Against the previous engine, median time to first token fell from **1.093 s to 59 ms**. Generating a 48-token answer took **2.678 → 1.726 s**. The six paired retries matched token for token. Cold prompts and a single suffix edit showed no clear first-token gain. [See the 20 calls and test conditions](benchmarks/prefix27.md).

A separate **earlier prototype** tested multi-token prediction (MTP) on Qwen3.8-27B. With 7,077 input positions and greedy decoding, the median went from **20.24 to 32.05 tokens/s** with a verification width of three. At 5,029 positions, width two was slightly faster than three. [See all five conditions and the verifier fix](benchmarks/mtp27.md). These historical decode rates are separate from the 4B prefix measurements above.

## Try it

Clone once. To explore the measurements without a model, run the replay with Python 3.11+. It uses the standard library and opens a local HTML file.

```sh
git clone https://github.com/Yaxin9Luo/atelier-mlx.git
cd atelier-mlx
python3 -m benchmarks.replay --open
```

If the system Python is older, [uv](https://docs.astral.sh/uv/) can select or install a compatible interpreter with `uv run --no-project --python 3.12 -m benchmarks.replay --open`.

**Run your own model** in a native arm64 terminal on an Apple silicon Mac with uv or CPython 3.12. The installer creates `.venv`. The explicit `fetch` downloads about 2.3 GB. If you already have the [text checkpoint](https://huggingface.co/mlx-community/Qwen3-4B-Instruct-2507-4bit), replace `fetch` with `./atelier link qwen4 /path/to/model`.

```sh
./install.sh text
./atelier fetch qwen4
./atelier doctor
./atelier serve qwen4 --open --idle 600
```

Wait for `Ready`, then run these from the checkout in another terminal.

```sh
./atelier ask 'Explain prefix caching in two sentences.'
./atelier status
```

The [dashboard](http://127.0.0.1:8765/) opens on the same Mac. Ctrl+C unloads the model. With `--idle 600`, ten minutes without inference also stops it. To measure your Mac, stop the server and run `./atelier bench qwen4 --repeat 3 --open`.

## Read a request

![Actual offline dashboard replay of 12 synthetic requests on M4 Max. The first-token plot alternates between cold controls and cache hits. Request 007 reused 99.4% of its input.](docs/overview.png)

The dashboard is in Chinese. Select **首字** for first-token latency and click **#007**. Its input reuse is 99.4%. The 49.8% at the top includes the six empty-cache controls. Switch to **解码** to see why the first token arrived sooner even though decode throughput barely changed.

## How it works

- **Serve one model.** Messages, Chat Completions and stateless Responses share a bounded queue and one model worker. The client sends the full history and executes tools. Streaming and function calls are supported on a [documented subset of each protocol](docs/clients.md).
- **Resume at a valid boundary.** For text, Atelier trims the attention cache to the shared token prefix and recomputes at least one position. For hybrid models it restores attention cursors and recurrent state together. A changed image limits reuse even if the placeholder tokens match.
- **Keep or discard state.** The active prefix lives in RAM. Optional SSD snapshots can restore a matching prefix across restarts. In a separate 4B test, the next process recovered 805 of 806 positions. Changing the session scope gave zero hits.
- **Tune against a baseline.** `./atelier tune qwen4` tests prefill chunk sizes on synthetic table and code inputs. It kept 512 on this Mac. A replacement must preserve output IDs, avoid slowing either input and reach a geometric mean speedup of at least 1.05×.

[How to run and tune](docs/quickstart-en.md) · [Cache rollback and memory limits (中文)](docs/architecture.md) · [Validation notes (中文)](docs/verification.md)

## What has been tested?

| Path | Evidence |
| --- | --- |
| `qwen4` · MLX-LM | 4-bit text inference, streaming, function-call round trips, prefix reuse and a cross-process SSD restore on M4 Max. Claude Code and Codex CLI each passed a one-word local transport check. |
| `qwen27` · MLX-VLM · experimental | [Qwen3.8-27B](https://huggingface.co/mlx-community/Qwen3.8-27B-4bit) with an optional [MTP draft head](https://huggingface.co/mlx-community/Qwen3.8-27B-MTP-4bit). The vision tower is evaluated on the first image. For repeated edits to the last question, see [the optional edit checkpoint](docs/quickstart-en.md). |

Checkpoints are [pinned by revision and weight digest](atelier_mlx/catalog.py). Model files, client binaries and cloud credentials are excluded. The short client checks cover protocol compatibility only.

## Local data

The server binds to `127.0.0.1` and issues a temporary credential. Keep `./atelier env` output private. The metrics journal retains up to 240 requests per run and omits prompt text, answers, images and tool arguments. Use `--no-record` for memory-only metrics.

**SSD snapshots are off by default and unencrypted when enabled.** Treat them as sensitive. Keep the data directory private. Inference has no cloud fallback. Third-party clients control their own network access and logs. See [security and storage](SECURITY.md).

## Contribute

[Contributor guide](CONTRIBUTING.md) · [Report a bug](https://github.com/Yaxin9Luo/atelier-mlx/issues) · [MIT license](LICENSE)

Atelier builds on [MLX](https://github.com/ml-explore/mlx), [MLX-LM](https://github.com/ml-explore/mlx-lm) and [MLX-VLM](https://github.com/Blaizzy/mlx-vlm). Dependencies and model weights retain their own licenses.
