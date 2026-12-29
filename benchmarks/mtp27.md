# 27B decode measurements from the prototype

[Project](../README.md) · [Timing pairs](mtp27-historical.csv) · [Current 4B benchmark](README.md) · [Verifier adapter](../atelier_mlx/backends/target_math.py)

**Historical evidence only.** These measurements predate the standalone server. They describe the experiment that led to its multi-token prediction (MTP) adapter. They measure generation after the first token. The [4B experiment](README.md) measures a different part of the request on another model. The two speedups cannot be multiplied.

## What changed

The prototype used one target checkpoint and varied the verification block width. Width 1 is standard autoregressive generation. At widths 2 and 3, a draft head proposes further tokens and the target verifies the block. Greater width can amortize a pass through the target, but rejected proposals cost work.

Early replays exposed two failure modes.

1. A cached suffix needs the correct absolute positions through the verifier. The first implementation retained only the tail of the position table. Its timings are excluded.
2. With positions corrected, the stock verifier still disagreed with the target on some runs. In the pinned backend, the Gated DeltaNet query/key normalization applied epsilon at different scales. The [adapter](../atelier_mlx/backends/target_math.py) calls the target layer's own normalization. This change is local to the inference process and leaves the model files untouched.

With corrected positions alone, both MTP widths disagreed with the single-step reference on the 5,029-token input at both temperatures and on the 7,077-token input at temperature 0.5. The earlier 54,272-token plan has no completed windows. We do not count these runs as wins.

## What was measured after both fixes

Median **decode tokens per second** on a 36 GiB M4 Max. There are two timed windows per cell. Ratios use unrounded medians.

| Input positions | Temperature | Output tokens | Single step | MTP 2 | MTP 3 | MTP 3 / single |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5,029 | 0 | 96 | 17.48 | **24.92** | 24.63 | 1.41× |
| 5,029 | 0.5 | 96 | 16.10 | 21.84 | **23.48** | 1.46× |
| 7,077 | 0 | 128 | 20.24 | 30.56 | **32.05** | 1.58× |
| 7,077 | 0.5 | 128 | 19.69 | 28.57 | **29.00** | 1.47× |
| 54,272 | 0.5 | 128 | 13.94 | 18.38 | **20.07** | 1.44× |

At 5,029 positions with greedy sampling, width 2 finished slightly ahead of width 3. A wider block does not always win. At 54,272 positions the absolute rate was lower even though the relative gain held up.

### Protocol and checks

- **Target and draft.** [Qwen3.8-27B-4bit](https://huggingface.co/mlx-community/Qwen3.8-27B-4bit) and [Qwen3.8-27B-MTP-4bit](https://huggingface.co/mlx-community/Qwen3.8-27B-MTP-4bit) at the revisions in the [catalog](../atelier_mlx/catalog.py). The experiment used MLX-VLM 0.8.6. The historical manifests match the two model revisions, draft weight digest and seven relevant MLX-VLM source files. The standalone adapter also restores the original verifier on cleanup.
- **Inputs.** A frozen prompt of 5,029 positions, that prompt with 2,048 additional code positions, and a synthetic long extension padded with repeated code to 54,272 positions. These related inputs do not represent three independent tasks. No images were required.
- **Timing.** One shared cache up to the last 128 input positions, prefill chunks of 768, fixed output counts even past EOS. After short warm-ups, the width order was `1 2 3 3 2 1` per input and temperature. Seed 8482, top-p 0.91, top-k disabled. Decode rate equals `(output tokens − 1) / (elapsed seconds − first-token seconds)`. It excludes first-token cost, prompt construction, model loading, HTTP and tool execution.
- **Agreement.** Within each input and temperature, all six timed windows had matching output sequence digests and full-length token agreement with the first single-step reference. That is a check at one seed. It cannot establish distributional equivalence or quality on other tasks.
- **Audit.** The [numeric table](mtp27-historical.csv) contains two rates per cell in execution order, a match flag, their median and the ratio to single-step. The private original inputs, output IDs, local trace files and their hashes are excluded. Exact replay of the old workload is unavailable. The historical manifests did not pin every host detail, including the OS build.

### What the current checkout covers

`scripts/check_hybrid.py` checks the mechanics on small randomly initialized models. `./atelier tune qwen27` performs a separate local calibration with synthetic inputs when a user has installed the vision runtime and registered the full checkpoint and draft. It does not reconstruct the historical inputs or validate the figures above. The [standalone 27B test](prefix27.md) compares two prefix cache implementations with the same MTP settings.
