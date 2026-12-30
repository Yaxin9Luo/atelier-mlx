# Agent workloads on a 36 GiB M4 Max

The largest latency savings here come from keeping an exact branch across a detour. The biggest cost in the native CLI stress test was generating summaries. Both effects are easy to miss in a tokens-per-second benchmark.

These are local development probes on one Mac. The primary target was a 4-bit Qwen3.8-27B with its MTP head. The smaller control was Qwen3-4B at 4 bits. The runtime used MLX 0.33.0, MLX-LM 0.32.2 and MLX-VLM 0.8.6. No external inference service scored the tasks. Other applications were running, and CPU/GPU contention varied. Treat the absolute times as observations. No confidence intervals or benchmark-wide coding claims are intended.

Run the arithmetic checks from the repository root with `python3 -m benchmarks.agent_replay`. The [measurements](agent/) contain only selected counters and flags. The replay verifies pair structure and arithmetic. Equality flags came from comparisons of token IDs during generation and cannot independently reconstruct those IDs.

## Can an agent finish after context replacement?

Open `python3 -m benchmarks.replay27 --open` to inspect [60 measured requests](agent/requests27.csv) from the first three conditions below and the two short detours with and without 320 MiB of RAM. Use `--out run.html` to export a self-contained file. The replay checks each task's phase totals or switch result against the corresponding CSV. The four-file task has a client-side handoff marker. Its recorded tool excerpt count stayed at zero. A predicted overflow in the control stopped the client before another generation, so the table of successful HTTP requests by itself cannot tell you if the task finished.

A four-file task with a 2,304-position budget forces a decision early. The client reads the task rules and source, invokes edits, runs checks and validates the patch shape. Generation is capped at 384 tokens per request. The test client holds immutable instructions and file and verification records outside the model. A cut retires prior conversation, keeping a checkable handoff. It does not fine-tune the model.

| 27B client strategy | Phases passed | Cuts | Requests | New input positions | Output tokens | Wall time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Keep the full conversation | 3/4 | 0 | 14 | 1,577 | 642 | 36.13 s, incomplete |
| Handoff after each phase | 4/4 | 3 | 16 | 2,054 | 691 | 44.78 s |
| Handoff on a projected overflow | 4/4 | 1 | 16 | 1,764 | 698 | 42.64 s |
| Three handoffs, reopen the manifest in a fresh scope | 4/4 | 3 | 16 | 2,506 | 682 | 54.79 s |

The first run exhausted its window before the last test. The middle two used the same server flags and no client restart. Adaptive handoff recomputed 14.1% fewer positions than fixed handoff, at a slightly higher peak active cache (862 vs 814 MiB). Only one run of each, with different generated edits. The reopened manifest exercises client recovery in a new cache scope. A separate test below restarts the serving process.

The [4B controls](agent/handoff.csv) did not complete phase two. A 384-token cap could cut off a call. Raising the cap to 768 and freeing the context did not cure an invalid edit. No cache policy can certify the model's edit.

### Native Claude Code

A separate isolated test ran a real client with only Read and Edit on a four-file release. It used a 12,288-position server window, 1,536-token reply limit, a ticket to remember, and five reads plus four edits in each completed run. Tests ran outside the client. The stress condition forces an unusually low client compaction trigger. The server never rewrites the client's summary.

| Condition | File checks | Ticket retained | Only ticket returned | Summary calls | Summary time | Total |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| Native client, aligned limit | 4/4 | Yes | Yes | 0 | 0 s | 109.13 s |
| Forced early compaction | 4/4 | Yes | No | 2 | 131.59 s | 213.11 s |

The two paths batched edits differently, so the difference in total times cannot be attributed solely to compaction. A subsequent 3,072-token stress run was stopped during system memory contention. It is excluded from completed trials. The [per-turn data](agent/client.csv) and [outcomes](agent/client-result.csv) predate the new burst guard.

Open `python3 -m benchmarks.replay_native --open` and switch between the first two runs. Each one has seven model requests. The client used a 100,000-position reference to set its summary trigger. The aligned run used 8% and the stress run 3%. Both used the same 12,288-position server limit.

| Per-run accounting | Aligned | Early |
| --- | ---: | ---: |
| Aggregate decode tokens/s | 14.04 | 27.37 |
| Newly computed input positions | 3,691 | 10,249 |
| Generated tokens | 1,076 | 3,960 |
| Of which, summaries | 0 | 2,892 |
| All other generated tokens | 1,076 | 1,068 |

The higher decode rate came with a much larger workload. Requests 3 and 5 generated summaries in 56.27 s and 75.32 s respectively. The latter exhausted the reply budget. The model still returned the ticket but added text. The caller had asked for the ticket alone.

To reproduce the table from [client.csv](agent/client.csv), group rows by `variant`. Sum `input - reused` for new positions and `output` for generated tokens. Filter `action == "summary"` for summary cost. Decode throughput is the sum of `output - 1` over the sum of `decode_s`. Wall time comes from the external timer in [client-result.csv](agent/client-result.csv). It includes the client. These observations do not predict the throughput of a new session.

## Which optimizations paid off?

**Switching back to a project.** The seven-request sequence opens a long synthetic file, checks scope isolation, returns, detours into a short same-project question, resumes, retries and shrinks. The return requests reuse the identical original prompt. The 320 MiB idle pool fit a shortened branch of about 275 MiB. Active model and live cache are additional.

| 27B idle budget | First token on return | First token after short detour | Reused positions on each return |
| --- | ---: | ---: | ---: |
| Off | 13.973 s | 13.887 s | 0 / 1,837 |
| 320 MiB | 0.054 s | 0.052 s | 1,836 / 1,837 |
| 896 MiB | 0.054 s | 0.054 s | 1,836 / 1,837 |

All seven answers passed in each run. Switching to an isolated project reused zero positions. These are [warm first-token times](agent/switch.csv) for a repeated prefix. A new question that changes before the checkpoint can lose most of this gain. In the [interruption checks](agent/fork.csv), all four retained the previous state. Three passed the expected behavior. When allowed to inspect, the model chose a tool before cancellation and failed the direct-answer check. An interleaved token-count probe took 70–88 ms on these four calls.

**Predicting an edit boundary.** Two passes of eight growing prompts per setting, alternating the order, compared the same excerpt policy with and without an exact GDN checkpoint near the next edit. All 16 pairs matched tokens and answered correctly. Each pass processed 17,871 input positions. New positions fell from 12,767 to 9,802 (23.2%). Aggregate engine time fell only 1.9%, from 173.36 to 170.06 seconds. [One pass got slower](agent/boundaries.csv). Keep the extra split optional.

**Growing KV.** At a fixed prefill chunk of 512, replaying three increasing tool prompts gave the following allocated attention buffers. All 18 responses matched the expected short answer, including exact retries. Lossy formats can still change model decisions on other tasks.

| KV format | 3,912 positions | 7,485 positions | 11,058 positions | TTFT on last extension | Total active cache on last extension |
| --- | ---: | ---: | ---: | ---: | ---: |
| Native | 256 MiB | 480 MiB | 704 MiB | 23.28 s | 1,291 MiB |
| Affine 8 | 136 MiB | 255 MiB | 374 MiB | 27.55 s | 961 MiB |
| Affine 4 | 72 MiB | 135 MiB | 198 MiB | 28.11 s | 932 MiB |

At the last extension all three reused 7,357 positions. The [original 4-bit measurement](agent/kv.csv) also carried an extra live GDN state past EOS. The subsequent fix discards it by rewinding attention and recurrence to a complete checkpoint. The table preserves the original measurement. The size differences reflect allocation and per-group metadata. Quantization leaves GDN states at their original precision. Native precision remains the default.

**Process restart.** With incremental SSD checkpoints, the 27B extension wrote 1,170 extra attention rows and a complete new recurrent state, 219.95 MiB compared with 262.64 MiB for a full write. After a fresh process load, two parts restored 1,853 of 1,981 positions. A distinct scope restored zero. All three outputs matched exactly. macOS reported a warning, so the [restart observations](agent/restart.csv) support no 27B latency claim. The 4B run restored 1,848 of 1,976 positions, writing 164.54 vs 259.88 MiB. Model startup and identity hashing are extra.

**Decoding the next tool action.** On macOS 27.3 with CPython 3.12.8, the [comparison script](../scripts/measure_tools.py) used one resident target with both draft models loaded. It primed each prompt, used a 4,096-position window and requested up to 192 output tokens with greedy decoding. Three prompts in two orders produced six measurements per setting. All 30 warm requests matched the corresponding cold single-step token IDs. Compute throughput as the sum of output tokens after the first divided by the sum of decode seconds. This excludes prefill and tool execution.

| Strategy | Single | MTP 2 | MTP 3 | DFlash 2 width 5 | DFlash 2 width 8 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Aggregate tokens/s | 16.38 | 22.03 | 24.47 | 25.03 | 24.08 |

The [fixture](agent/tool-decode.csv) includes one read and two edit opportunities. Every mode chose the desired action on four of six trials. All repeated the read for the booking case. The 2.3% advantage of DFlash width 5 over MTP 3 on this set does not settle which drafter is faster in general. The DFlash 2 head also required roughly 0.8 GiB more weight storage than the MTP head in this installation.

## Can the client keep rotating?

This [CPU-only replay](agent/windows.csv) uses the installed tokenizer. Each phase submits a pair of simulated build reports in reverse completion order. It checks the contract and the latest two full results, updates one of sixteen synthetic files, then records a fixture check. At designated intervals the client restores its local manifest and clears all window and tokenizer state. Every other restoration changes an input and must invalidate previous checks. Generation, model decisions and KV execution are excluded.

| Tokenizer · total / output reserve | Phases requested | Full history | Old tool excerpts | Handoff | Both | Handoffs alone / with excerpts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 27B · 4,096 / 512 | 96 | 2 | 6 | 96 | 96 | 81 / 69 |
| 27B · 8,192 / 1,024 | 128 | 5 | 14 | 128 | 128 | 32 / 25 |
| 27B · 32,768 / 4,096 | 192 | 21 | 65 | 192 | 192 | 11 / 5 |
| 4B · 8,192 / 1,024 | 128 | 6 | 14 | 128 | 128 | 31 / 25 |

Each cell counts phases that fit before the first overflow or the end of the replay. At 8,192 positions both handoff variants recovered seven times, discarding stale reports on all three changes. At 32,768, adding excerpts cut the number of explicit handoffs from eleven to five, but also rewrote earlier results on forty requests. Summing each rendered input from its first difference with the preceding input yields 326,950 positions versus 260,002 for handoffs alone. This diagnostic ignores generated tokens, physical reuse and GDN boundaries. Treat fewer rotations as a possible benefit, and measure recomputation and task completion separately.

## Reproduce on Apple Silicon

Use the pinned vision installation and local aliases. The DFlash comparison alone requires the extra local draft. Run one device-owning command at a time from a clean shell. The native job requires an installed Claude Code client. The stress command can exit nonzero on a strict output failure.

```sh
./atelier doctor
.venv/bin/python -m scripts.measure_windows qwen4 qwen27
.venv/bin/python -m scripts.measure_windows qwen27 --context 32768 --output 4096 --restart-every 64 --phases 192
.venv/bin/python -m scripts.measure_windows qwen27 --context 4096 --output 512 --restart-every 0 --phases 96
.venv/bin/python -m scripts.measure_compaction qwen27 --repeat 2 --laps 8 --eager
.venv/bin/python -m scripts.measure_kv qwen27 --steps 3 --lines 250 --prefill 512
.venv/bin/python -m scripts.check_restart qwen27 --incremental
.venv/bin/python -m scripts.measure_tools qwen27 qwen27-dflash2
.venv/bin/python -m scripts.check_native_project qwen27
.venv/bin/python -m scripts.check_native_project qwen27 --stress
```

For the handoff comparison start a dedicated worker for each trial. Run the client from a second shell. Replace `--adaptive --no-restart` with `--no-restart` for fixed cuts, or omit both for manifest reopening. Use `--no-handoff` and omit the two optional server flags for the uncut control.

```sh
./atelier serve qwen27 --no-profile --no-record --context 2304 --max-output 512 --cache-edits --compact-tools
.venv/bin/python -m scripts.check_long_agent --adaptive --no-restart
```

For the warm return experiment, use a clean worker with a 4,096-position window and `--hot-mib 320`, then run `.venv/bin/python -m scripts.check_continuity --lines 200 --expect-hot`. Omit both `--hot-mib 320` and `--expect-hot` for the control. See the [memory guide](../docs/agent-memory.md) for client-specific controls and privacy limits.
