# Atelier MLX on Apple Silicon

[中文说明](../README.md) · [Client setup](clients.md) · [Verification](verification.md)

Atelier serves one Qwen checkpoint on a Mac and shows where latency and unified memory go. It supports local Messages, Chat Completions and stateless Responses clients, including streaming and function calls. The agent keeps control of tools. The interface is in Chinese.

## Run

Use an arm64 terminal with [uv](https://docs.astral.sh/uv/) or CPython 3.12. Run these from the checkout. The service binds to `127.0.0.1:8765`. The first explicit download is about 2.3 GB.

```sh
./install.sh text
./atelier fetch qwen4
./atelier doctor
./atelier serve qwen4 --open --idle 600
```

From a second terminal in the same directory, run `./atelier ask 'How does a prefix cache work?'`. Stop with Ctrl+C. The idle timer counts inference traffic only. Visit `http://127.0.0.1:8765/` for the live dashboard. For a synthetic preview without weights, use `./atelier demo --open` with Python 3.11 or newer.

For the Qwen3.8-27B vision and MTP path, stop the 4B instance, run `./install.sh vision`, then `./atelier fetch qwen27` and `./atelier serve qwen27 --open --idle 600`. Allow about 16.3 GB for this separate download. For existing trusted MLX files, skip `fetch` and point `./atelier link NAME DIRECTORY [--draft MTP_DIRECTORY]` at local copies.

The small preset is Qwen3-4B-Instruct-2507. The new standalone service was tested end to end with that checkpoint. The hybrid tests use a tiny random model and actual MLX kernels. Full 27B timing, long-context stability and agent task quality still need a separate run.

## Measure

With the server stopped, `./atelier bench qwen4 --repeat 3 --open` compares two kinds of prefix reuse with empty caches. It excludes model loading and a warm-up. Identical generated token IDs are required for timing ratios. `./atelier tune qwen4` separately calibrates prefill chunks on short synthetic prompts. With a draft head, `tune` compares verification widths instead. Use `--no-profile` on the next launch to ignore the result.

`./atelier runs` and `./atelier report latest --open` produce offline replay without a resident model. The journal keeps at most 240 metric records per run. The monitor omits prompt text, outputs, images, tool arguments and private reasoning.

## Boundaries

- There is one accelerator worker and a bounded queue. `--queue` controls wait slots. Different `X-Atelier-Session` values do not share the active prompt cache. This is a single-user service.
- The default data root is `~/Library/Application Support/AtelierMLX`. Set `ATELIER_HOME` to an owned, private directory to change it. `env` emits a transient local credential. Avoid printing or logging it.
- Use `--no-record` to keep counters in memory. SSD snapshots are off by default. `--ssd-mib` enables **unencrypted, sensitive activations**. Use `./atelier cache` to inspect and `./atelier cache clear --yes` to clear all snapshots while idle.
- Explicit install and download steps can contact package and model hosts. The inference process has no remote fallback. A third-party agent may have independent network, permission and retention settings. Test client transport with `.venv/bin/python scripts/check_clients.py` using a deterministic local fixture on macOS.

See [release notes](release.md) for the distribution boundary. Checkpoint files, private runs and credentials live outside this repository.
