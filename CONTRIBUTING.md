# Contributing to Atelier MLX

A report with the smallest synthetic input that reproduces a problem is especially useful. Please remove local paths, credentials, prompts, tool payloads and any model state. For sensitive issues, see [security guidance](SECURITY.md).

## Test without a model

Run from the repository root with Python 3.11+.

```sh
python3 -m unittest discover -v
python3 -m benchmarks.replay
```

The core tests and replay need no MLX installation. For linting and dashboard checks, install the development extras with [uv](https://docs.astral.sh/uv/) or Python 3.12.

```sh
./install.sh dev
.venv/bin/ruff check
.venv/bin/ruff format --check
.venv/bin/python scripts/check_board.py
```

The dashboard check needs an installed Playwright Chromium or `ATELIER_BROWSER` pointing to a local Chromium executable. The install script makes a regular installation in `.venv`. The `./atelier` launcher reads the checkout. Reinstall after edits when testing the installed entry point.

## Exercise the change

- **Cache or decoding.** Compare a cold reference with a matching warm request using greedy output IDs. Include a branch change, a session change and a missed prefix. For hybrid state, test both text and changed images. `scripts/check_hybrid.py` uses tiny models with the vision extras on Apple silicon.
- **Serving or clients.** Cover invalid input, cancellation and streaming where relevant. `scripts/check_clients.py` uses installed clients with a local fixture on macOS. A real checkpoint and an explicit port are a separate opt-in test.
- **Performance.** Include hardware, runtime versions, model revision, sampling, effective context, input overlap and output length. Keep the failed runs. Follow the [paired method](benchmarks/README.md) and distinguish engine time, first token and decode throughput.
- **Documentation.** Keep [English](README.md) and [简体中文](README.zh-CN.md) entry points consistent. Use synthetic data for screenshots and verify the steps on a fresh checkout.

Describe the behavior before and after the change, commands run, and checks that could not be performed. Keep model files, local reports, builds and dependency environments out of the patch.
