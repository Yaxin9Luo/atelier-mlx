# Qwen3.8-27B on a resident M4 Max

[Project](../README.md) · [20 measured calls](m4-max-qwen3.8-27b-prefix.csv) · [Original engine](https://github.com/Yaxin9Luo/atelier-mlx/tree/6fc95324ceb9c3b6793d552791aecc9d267abee8) · [Cache implementation](../atelier_mlx/backends/vision.py)

**Question.** How much faster does the same model answer a retry after saving a recurrent checkpoint immediately before the final input token?

## Results

Apple M4 Max with 36 GiB of unified memory. One local 4-bit Qwen3.8-27B with its MTP drafter, block width 3, prefill limit 768, 32,768 context, no SSD and no optional fine-grained edit checkpoint. Both paths used the same resident weights. Each input had 2,203 positions. Each response contained 48 generated tokens.

| Request | Calls per path | Input positions reused, original → updated | Median first token | Median engine time |
| --- | ---: | ---: | ---: | ---: |
| Exact retry | 6 | 2,075 → 2,202 | 1.093 → 0.059 s | 2.678 → 1.726 s |
| Change the last instruction once | 2 | 2,075 → 2,075 | 1.078 → 1.132 s | 2.802 → 2.478 s |
| Empty prompt cache | 2 | 0 → 0 | 15.956 → 16.370 s | 17.310 → 17.759 s |

On the six retry pairs, the median of the paired first-token ratios was **18.58×**. The median of the paired whole-request ratios was **1.57×**. The engine samples and generates the entire answer again. Median decode rates for these retries were 29.01 and 28.21 tokens/s. The small cold and suffix samples give no evidence of faster first tokens in those conditions.

The cache payload estimate for the retry fell from 648.44 to 584.44 MiB. This counts the full-attention storage and unique recurrent arrays in the bank. MLX workspaces, image weights and operating system allocations are separate. A useful extra checkpoint on a different workload can increase this estimate.

## How the comparison was made

- On 2026-12-29 the environment used Python 3.12.8, MLX 0.33.0, MLX-LM 0.32.2 and MLX-VLM 0.8.6. The target and drafter came from the local [preset](../atelier_mlx/catalog.py). No hosted service was involved.
- A short private initialization turn was discarded. A local driver compared the engine, hybrid cache and vision generation paths from `6fc9532` with the updated paths, reusing one model allocation. All prompt and image state was cleared between arms. This isolates the runtime change and excludes loading, HTTP and queue latency.
- The input was [`synthetic(i)`](../atelier_mlx/bench.py), the same public 144-row table with starting row 017 or 058. The user message used non-thinking mode, temperature 0, seed 8482, top-p 0.91 and a 48-token output cap.
- Lap one ran the original path then the updated path. Lap two reversed that order and swapped the two starting rows. Each arm started empty, repeated its first prompt three times, then changed just the final instruction. No prompt state crossed arms. The first output for each distinct prompt was the in-memory reference. The remaining 18 calls matched all 48 IDs, including every cross-path pair. The CSV retains the equality flag and numeric measurements only.
- The machine reported normal memory pressure at each measured request boundary and zero additional system swapouts during the run. A prior attempt interrupted by the swap guard is excluded in full. These are related prompts on one shared machine, so the results measure an engineering case, not a population estimate.

## Run a fresh comparison

With the model registered, stop any local worker and run `./atelier bench qwen27 --repeat 2 --no-profile --open`. This built-in check compares retries and edits with empty prompt caches **within the installed version**. It uses 96-token outputs, a workload warm-up and one retry per lap. Expect different ratios from the 48-token before/after comparison above.

The numeric regression check needs only the standard library. Run `python3 -m unittest tests.test_published_benchmarks` from the repository root. It checks pairing and recomputes the reported ratios. Independent token verification requires the model. The private driver and token streams are excluded.
