# Keep the decision as well as the cache

These development checks use the same [36 GiB M4 Max](agent27.md). Recompute the numbers with `python -m benchmarks.memory_replay` from the repository root. The replay checks counters captured at collection. It cannot reconstruct text, tokens or tensors. The [serving results](serving.md) cover long requests, prompt lookup and switching clients.

## Precision under repeated compaction

[Full Qwen3-4B observations](agent/precision4.csv), greedy decoding, 4,096 total positions with 512 reserved for replies, three excerpt advances in one growing build history. The eight recalls ask about the **same target**. The eight separate edit inputs vary names, distractors, constants and log lengths in one synthetic task family. Each requires a single valid tool call that changes only the requested condition, preserving an audit function. Five of these edit inputs cause an excerpt. No patches are executed.

| Attention KV | Recall turns | Correct edits | Rejected tool batches on edits | Max KV in these turns |
|---|---:|---:|---:|---:|
| Native | 8/8 | 8/8 | 0 | 468.00 MiB |
| 8-bit, group 64 | 8/8 | 7/8 | 0 | 248.62 MiB |
| 8-bit, group 32 | 8/8 | 6/8 | 0 | 263.25 MiB |
| 4-bit, group 64 | 4/8 | 0/8 | 6 | 131.62 MiB |
| 4-bit, group 32 | 8/8 | 7/8 | 1 | 146.25 MiB |

A second run reverses format order and enables shared key reads on all packed arms. Task marks, token counts, excerpt counts and physical KV allocations agree per case across runs. The table counts each case once. The 8-bit default group misses edit 7 and the smaller 4-bit group misses edit 3. Smaller groups cost extra bytes for scale and bias. Results do not imply a universal group size, equal output text, 27B accuracy or lower total latency. The default stays native.

```sh
python -m scripts.measure_precision qwen4 --formats 4g32 4g64 8g32 8g64 16g64
python -m scripts.measure_precision qwen4 --formats 16g64 8g64 8g32 4g64 4g32 --grouped
```

## Reclaiming an interrupted project

[Paired Qwen3-4B checks](agent/branches4.csv) use the same 2,741-position primary input. Every treatment answered all seven probes correctly, including a separate scope with zero reuse.

- With a 180 MiB idle pool the primary state was too large. Keeping a prefix that fits raised reuse on **both** returns from 372 to 1,024 positions. The two returns needed 3,434 new positions instead of 4,738.
- With 190 MiB and a third client, shrinking an older entry by 72.02 MiB let the first return reuse 768 positions instead of 372. The second return stayed at 1,280. New positions across both returns fell from 3,830 to 3,434.

These are position counts. Other work on the machine makes comparisons of wall time unreliable. The older arms predate the corresponding changes. Current checks are below.

```sh
python -m scripts.measure_side qwen4 --hot-mib 180 --isolated --expect-partial
python -m scripts.measure_side qwen4 --hot-mib 190 --third
```

## Does a 4B setting transfer to 27B?

The [20 counters from the full 27B target](agent/streamed27.csv) measure the greedy prefix of a fixed, teacher-forced candidate, including its stop token. Each batch passed the states through all 64 layers, four layers at a time, with a separate eight-layer control. The peak MLX allocation stayed below 3.4 GiB on this machine. This lets a shared laptop check model behavior without keeping all weights live. It gives no serving latency measurement.

| Candidate | Native | 8-bit g64 | 4-bit g64 | 4-bit g32 |
|---|---:|---:|---:|---:|
| Early recall | 8/8 | 8/8 | 8/8 | 8/8 |
| Late recall after three cuts, six excerpts | 8/8 | 8/8 | 8/8 | **0/8** |
| First edit, replacement without leading spaces | 15/48 | 15/48 | 15/48 | 15/48 |
| First edit, including leading spaces | 50/50 | 50/50 | 50/50 | 50/50 |
| Last edit, including leading spaces | 49/49 | 49/49 | 49/49 | 49/49 |

Only decisions before the first disagreement belong to the tested greedy path. A 0 means the first decision differed, and says nothing about whether another answer would have worked. The indentation alternative was added after examining the initial mismatch. These two edits admit different correct tool strings. An eight-layer random hybrid also checks streamed decisions against ordinary greedy decoding. Keep native KV by default and verify the final files on the intended workload before selecting another precision.

```sh
python -m scripts.check_streamed qwen27
python -m scripts.check_streamed qwen27 --cases retention-8 edit-1 edit-8 --indent
python -m scripts.check_hybrid
```

## Numerical controls

[Key reads](agent/keyreads.csv) include 232 synthetic MLX checks across two query layouts, two group sizes, two KV precisions and multiple lengths. The optimized single-query path matched both the key scores and the final attention output exactly. It retains MLX's original softmax and value reductions. Timings include microbenchmarks of the attention call only. [One real 4B editing task](agent/attention4.csv) passed on both paths across two cold and retry pairs per path. An earlier fused online-softmax prototype failed both edits in its single comparison despite passing recall. That prototype was removed.

[Real 27B layers](agent/layers.csv) exercise the first three recurrent layers and the first full-attention layer of the registered 27B weights. The checks compare cache tensors and hidden output against a cold reference with matched partitions for rewind, handoff and SSD restore. The two group sizes on the shared-read path passed 260 comparisons in total. This four-layer test does not generate answers.

[End-of-turn probes](agent/terminal.csv) exercise the actual MTP transaction with a forced proposal on a tiny random hybrid. In 6 of 18 pairs speculation would continue beyond the first emitted stop. Clipping that commit retained eight more visible positions in those six pairs. Both responses matched their controls in all 36 runs. This intentionally constructed frequency says nothing about incidence on real workloads.

```sh
python -m scripts.check_packed --kv-group 32 --laps 5
python -m scripts.check_packed --kv-group 64 --laps 5
python -m scripts.check_layers qwen27 --grouped --kv-group 32
python -m scripts.check_layers qwen27 --grouped --kv-group 64
python -m scripts.check_terminal
```

### Shared value loads and paired verification

The next revision of `--grouped-kv` also shares each read of eight value channels across the four or six queries that use it. The kernel keeps MLX's split boundaries, summation order and intermediate precision. It leaves softmax with MLX. Two-row verification keeps the multi-row dot product. Splitting it into two single queries changed rounding. Other shapes and mask types keep the installed backend. These choices assume the [pinned MLX 0.33 dispatcher](https://github.com/ml-explore/mlx/blob/v0.33.0/mlx/backend/metal/quantized.cpp).

[560 comparisons](agent/valuereads.csv) cover 512 through 131,072 positions, including both sides of 1,024 and 8,192. Key scores, independent signed value contractions and complete attention outputs matched exactly. For each row count and geometry, the median of the 12 paired ratios uses two group sizes, two precisions and three timed lengths. The timed subset uses bfloat16 queries, nine timed laps per path and alternating order.

| Decode geometry | One query row | Two rows with a causal mask |
|---|---:|---:|
| 24 heads × 256 channels | 2.10× | 1.63× |
| 32 heads × 128 channels | 1.18× | 1.10× |

Those ratios cover the attention call. On [one 4B file edit](agent/valueedit4.csv) with 8-bit KV, aggregate decode rose from 98.70 to 103.96 tokens/s. Two alternating pairs each included a cold prompt and two exact retries. All 12 tool calls matched and passed the file check. Other applications shared the machine. This is a smoke test, with no claim about other tasks or 27B throughput. The option is disabled by default.

```sh
for group in 32 64; do
  for rows in 1 2; do
    python -m scripts.check_packed --kv-group "$group" --rows "$rows" --laps 9
  done
done
python -m scripts.measure_packed qwen4 --case small --bits 8 --lines 158 --rounds 2 --retry 2
```
