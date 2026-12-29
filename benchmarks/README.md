# Reproducing the 4B prefix benchmark

For tool-use throughput, client compaction, multi-project KV reuse and restart probes, see the [27B agent experiments](agent27.md). Recheck the counters without weights with `python3 -m benchmarks.agent_replay`.

[Project](../README.md) · [中文验收记录](../docs/verification.md) · [Measurements](m4-max-qwen3-4b.csv) · [Configuration](config.json) · [Benchmark code](../atelier_mlx/bench.py)

The question is narrow. How much engine time does a resident 4-bit Qwen3 4B save when 2,184 or more of 2,198 input positions can be reused? The two paths use **the same engine and model**. The control clears the prompt state before processing the same request.

## Recompute from the included measurements

Run these commands from the repository root with Python 3.11 or newer. No model, MLX installation, network or running server is needed.

```sh
python3 -m benchmarks.replay
python3 -m benchmarks.replay --open
```

The first command prints both comparisons. The second also exports the interactive dashboard. Use `--out /path/to/new-file.html` to choose a new file. The replay uses the same [aggregation code](../atelier_mlx/bench.py) as a fresh run. No wall-clock timestamps or original session IDs are included.

| Request type | Input reused | Median first token | Median engine time | Median paired ratio | Exact pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Exact replay | 2,197 / 2,198 | 1.715 → 0.016 s | 2.560 → 0.856 s | 2.98× | 3/3 |
| Changed suffix | 2,184 / 2,198 | 1.844 → 0.045 s | 2.698 → 0.885 s | 3.03× | 3/3 |

## Run on a Mac

Start with the [text install](../docs/quickstart-en.md) and the `qwen4` preset. Stop the local server before running the benchmark. The benchmark takes the device lock and releases the model before opening the report.

```sh
./atelier doctor
./atelier bench qwen4 --repeat 3 --open
```

The recorded run used Apple M4 Max with 36 GiB of unified memory, macOS 27.3, CPython 3.12.8, MLX 0.33.0, MLX-LM 0.32.2 and Transformers 5.27.1. The [preset](../atelier_mlx/catalog.py) pins Qwen3-4B-Instruct-2507-4bit. The effective prefill chunk was 512, the context limit was 32,768, and SSD snapshots were off. The run used greedy decoding, seed 140 and a 96-token output cap. All 12 measured requests reached that cap.

### What each lap does

Two prompts share a synthetic 144-row table and ask for 25 rows starting at either 017 or 058. The assignment of A and B swaps on every lap. There is one untimed warm-up before the three laps.

| Order | CSV scenario | Request | State at entry | Compared with |
| ---: | --- | --- | --- | --- |
| 1 | `cold` | A | Cleared | 2 |
| 2 | `repeat` | A | Reuse after 1 | 1 |
| 3 | `suffix` | B | Reuse after 2 | 4 |
| 4 | `control` | B | Cleared | 3 |

An exact replay recomputes the last input position to obtain next-token logits. The changed-suffix comparison uses a fresh B as its control. Comparing B to the first A would change the task as well as the cache state.

### How to read the CSV

- `lap` and `scenario` identify each window. `input`, `reused` and `output` count model positions. The dashboard's 49.8% reuse is 13,143 / 26,376 across **all** windows including the cold controls.
- `ttft_s` measures time from engine entry to the first model token. `visible_s` measures time to the first visible text callback. `decode_s` covers subsequent decoding. `decode_tps` divides the remaining 95 tokens by that interval. `peak_mib` is MLX peak allocation.
- `seconds` covers the whole measured generation. Loading, warm-up, client rendering, queueing and network transport are excluded. Durations are rounded independently.
- `exact` records token-for-token agreement on the reuse row of a pair. Empty cells denote reference rows. The engine compares IDs in memory. The CSV permits arithmetic checks. To verify the token agreement independently, rerun the benchmark.

For each lap, divide the reference duration by the matched reuse duration. Report the **median of those ratios**. For example, the changed suffix gives `median(2.53501/0.88471, 2.69783/0.89117, 2.78097/0.88533) = 3.02729`. The table's two time columns use separate medians, so dividing the displayed times gives a different result. A mismatch, a short or unequal output, a nonempty control cache or a missed prefix suppresses the corresponding ratio.

## Limits

The six pairs repeat two highly overlapping inputs on one machine. Their order is fixed within a lap. They measure the value of skipped prefill under these conditions. They do not estimate an average agent workload, a decode speedup, a comparison with another server, or 27B performance. The [calibration record](config.json) comes from separate short table and code trials. It kept the reference chunk size.
