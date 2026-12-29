# What does a local coding client actually save?

These are development checks on the same [M4 Max 36 GiB setup](agent27.md). Keep the Qwen3-4B controls separate from Qwen3.8-27B. No cloud inference or paid judge. System load varied. Recalculate the tables with `python3 -m benchmarks.serving_replay`. The [CSV files](agent/) deliberately omit user data, generated code, model answers and raw token IDs. Replay checks the counters, pairing and recorded verdicts. To recheck model behavior, run the corresponding scripts on a Mac with registered weights.

## When to change the history

The first test uses real tokenizers and **scripted** pairs of tool calls. The client records file digests and hands work to a new transcript when the projected next step needs more space. The optional excerpt policy keeps the latest group and shortens earlier text results. The original schedule took any reduction near 80% usage. The guarded policy waits until the saving covers both the 20% reserve and the suffix that would change. It still tries smaller reductions under the hard limit. See [memory policy](../docs/agent-memory.md).

| Client + server | Phases fitted | Client handoffs | Server cut advances | Changed suffix positions |
| --- | ---: | ---: | ---: | ---: |
| Structured handoff only | 2,080 | 371 | 0 | 1,916,471 |
| Handoff + eager excerpts | 2,080 | 316 | 351 | 2,443,148 |
| Handoff + guarded excerpts | 2,080 | 346 | 51 | 2,071,789 |

The guarded policy lowered the changed suffix total by 15.2% relative to eager rewriting, with 30 extra handoffs. It won this comparison on all 15 configurations. Handoffs alone had the smallest suffix total. When the client can own accurate task state, start there. Excerpts are opt-in because they can hide important old observations.

A suffix counts positions after the common input prefix. It does not model rollback boundaries, generated rows, summary quality, GPU time or coding accuracy. The rule was developed with some of these synthetic patterns. No held-out benchmark claim. [rewrite.csv](agent/rewrite.csv) includes every configuration, explicit restart and file drift counts. The 4K test excludes bursts that can exceed the window even with a fresh history.

```bash
for shape in normal slim mixed burst
do
  python -m scripts.measure_windows qwen4 qwen27 --compare-cuts --shape "$shape"
  python -m scripts.measure_windows qwen27 --compare-cuts --shape "$shape" \
    --context 32768 --output 4096 --phases 192 --restart-every 64
  if [ "$shape" != burst ]; then
    python -m scripts.measure_windows qwen27 --compare-cuts --shape "$shape" \
      --context 4096 --output 512 --phases 96 --restart-every 0
  fi
done
```

On a separate **real 4B forward pass** (`python -m scripts.measure_compaction qwen4 --compare-cuts --repeat 1` and again with `--repeat 2`) all eight answers in each lap matched the task and paired token IDs. The [observed](agent/physical4.csv) cut count fell from five to three per lap. Fresh prefill positions fell only from 9,311 to 9,217 (1.0%). Peak MLX memory rose from 3,066 to 3,232 MiB. Elapsed seconds (eager / guarded) were 15.28 / 13.09, 8.07 / 8.32, then 8.59 / 8.53 with reversed order. This does not establish a latency advantage. Larger live histories can cost more memory. The earlier hybrid boundary experiment used the eager schedule, reproducible with `--eager`.

## Revisiting work on Qwen3-4B

- **A → B → A.** One branch overlapped just 273 of 1,854 positions. With optional disk history the engine restored 1,726 from a two-file chain. First token took 2.543 s with the short live prefix, 0.369 s with disk recovery (0.178 s disk time), 0.018 s on a full warm retry. The two earlier writes took 0.152 s and 0.200 s. A different scope reused zero. [Return counters](agent/return4.csv) · `python -m scripts.check_return qwen4`.
- **Disconnect.** A late retry with `--resume-input` reused 1,594 of 1,595 input positions, reaching the first token in 0.028 s vs 2.378 s with the default discard. Changing the last instruction reused 2,409 of 2,423. Early cancellation only captured 256 or 512 positions and one packed trial was slower than cold. All eight [checks](agent/interrupt4.csv) preserved the reply in the retry control and kept scopes separate. Run `python -m scripts.check_interrupt` against a local instance and repeat with `--edit` or `--early`. Enable input retention only for trusted single-user sessions.
- **Growth.** Reserving large known appends layer by layer lowered the 8,723-position append peak from 3,891 MiB in both laps to 3,794 and 3,823 MiB. Timings varied. All 16 outputs matched. [Growth](agent/growth4.csv) · `python -m scripts.measure_growth qwen4`.

## Count a large history before loading weights

In CPU standby the server can receive a complete tool history before deciding which results fit. For supported text-only requests with at least 65,536 message characters, the counter now uses the same tokenizer boundaries as admission. Its temporary index dies with the request. No token IDs move from a count into a generation. Small probes keep the single-call path.

Each [process](agent/standby_count.csv) used one arm, warmed on a small request, then counted a 48-log history five times. We reversed the order in series B. The process high water mark includes imports and tokenizer startup. The later cross-check found identical rendered IDs, counters and cuts. Both retained the most recent log and shortened 47. For 27B that took the count from 175,270 positions to 13,672. For 4B it took 174,383 to 12,737. No full history went into a model.

| Tokenizer | Series | Single call peak RSS | Split peak RSS | Single / split median |
|---|---|---:|---:|---:|
| 27B | A | 474.53 MiB | 419.89 MiB | 462 / 429 ms |
| 27B | B | 457.20 MiB | 422.03 MiB | 183 / 262 ms |
| 4B | A | 389.36 MiB | 342.44 MiB | 346 / 345 ms |
| 4B | B | 383.66 MiB | 338.84 MiB | 407 / 365 ms |

The smaller peak repeated. The latency difference reversed for 27B as machine load changed. Reproduce each cell in a new process using `python -m scripts.measure_preflight qwen27 full` and `python -m scripts.measure_preflight qwen27 split`. Use `qwen4` for the smaller control.

## Native file repairs with independent checks

Claude Code 2.1.358 used Read and Edit on fresh, isolated copies of two files per task. The model saw the issue description, test name and paths. It could read the tests. The external check compared the whole module's parsed structure against a trusted reference and checked the test file, tool receipts and transport. No generated program was executed. This strict check can miss equivalent fixes. One fixture recreates the old SSD endpoint error. The other two are controlled defects.

Qwen3-4B, 16,384 positions, 768 output cap, native KV, CPU standby before each trial, no server excerpts. Three passes on the **same** three defects, including the two diagnostic passes. The first pass used separate launches for the first case and the other two. Across [nine trials](agent/repairs4.csv), 31/31 inference requests returned normally and one generation reached its token limit. Eight files changed. **Zero of the nine matched the reference.** A successful edit receipt says nothing about correctness. These fixtures are too small to infer a general repair rate.

The last pass provided concrete counterexamples to the three edits when inspecting the arithmetic.

| Defect | Input or setup | Observed calculation | Expected |
|---|---|---:|---:|
| Volatile tail | 1,562 input tokens, cursor 1,561, alignment 512 | Aligned the intermediate value but returned 1,536 from the old cursor | 1,024 |
| Extra page | 256 positions, 64 KiB per row, prior capacity 256 | Added 1 MiB to the estimate | Add 16 MiB |
| Fork inside a page | 608 shared, 419 previously prefilled, current 700, step 128 | Reused 512 | Reuse 384 |

Use `python3 -m scripts.check_native_repair --check-only` to confirm each original test distinguishes the controlled mutation. To reproduce one live pass use `.venv/bin/python -m scripts.check_native_repair qwen4 --standby`. Fresh directories and model sampling can change outputs. Only counters are retained. [Verification and limitations](../docs/verification.md)

### What was in the read results?

A separate [diagnostic series](agent/repair_evidence.csv) used just the extra-page defect. Native Claude Code could read and edit individual files in a temporary directory. These are development probes with different requests and background load. Keep them separate from the nine original 4B trials. All used native KV, 16,384 total positions, a 768-token reply cap, standby and no excerpts.

The first 27B attempt returned 118,309 cached positions out of 125,526 across 17 completed forwards. It issued 21 reads and zero edits in 151.56 seconds. There were unsuccessful reads, including a missing file. An extra test-only memory guard interrupted the next request when estimated room dropped to 3,501 MiB, below its 3,584 MiB floor. It was also close to the 18-forward test limit. This was an **interrupted trial**. There was no exact-repeat instrumentation then.

Two [later 27B attempts](agent/interrupted27.csv) requested full reads. In the isolated fixture both needed lines were returned before forward 2. After the two initial reads the model requested three dependencies. By forward 9 the history contained nine tool errors and there had been no edit. The paths changed so an identical-round stop would miss the sequence. Adding package sources delivered both lines again, but that run stopped during the second prefill. This comparison is **inconclusive**. In the latter window macOS recorded 1,463 MiB of additional system-wide swap-out between the first load sample and the stop. We cannot attribute all of it to this worker. Both interruptions preceded the in-chunk guard below.

On 4B, two initial controls recorded file reads only. In five later observations we also checked whether the failing assertion and faulty assignment appeared in the correct file's successful tool response before the first attempted edit, or by the end for a run with no edit.

| 4B request | Trials | Fault returned | Assertion returned | Both | Exact repair |
|---|---:|---:|---:|---:|---:|
| File and test names | 2 | 2 | 0 | 0 | 0 |
| Also supply the failing test line number | 2 | 0 | 2 | 0 | 0 |
| Ask to read both small files in full | 1 | 1 | 1 | 1 | 0 |

Each pair includes one isolated fixture and one with additional package sources. No repeat limit fired. The controls changed the user request or the available files. A complete read did deliver both lines, but it did not produce a reference match. These counts cannot establish why the larger model stalled or whether localization helps other repositories.

In a [separate 4B pass](agent/diagnostics4.csv), the user request included a failing assertion and its numerical difference obtained by actually running each known broken fixture. The source package was available for reading. Each of the three sessions read the affected source line, edited the right file and returned in three forwards. The tests and dependencies remained intact and all three edited files parsed. None matched the trusted reference AST. The inline assertion is not a test-file read, and the model's patches were never executed. This is a negative result under a strict metric, not evidence that every edit failed a functional test.

```sh
python -m scripts.check_native_repair qwen4 --standby --trace-counts --failure-report --dependencies \
  --max-identical-rounds 3 --max-failed-rounds 3 --reserve-mib 5632
```

To exercise the line check run `.venv/bin/python -m scripts.check_native_repair qwen4 --cases budget --standby --max-identical-rounds 3 --trace-counts`. Add `--dependencies` for the package fixture. Try `--test-line` or `--full-read` independently. The report retains only counters and closed categories. Never execute the proposed edits to reproduce this check.

### When native compaction loses the task

Run `python3 -m benchmarks.replay_native --open` from the checkout for an offline replay. The two 27B runs contain 14 requests, the ten 4B runs 118. Click a point to inspect a request. Vertical markers show a client summary or a new session. The chart uses engine time. The run note uses wall time including the client. The 4B records give total time and time to first token, so their decode interval is the difference. They lack per-request cache sizes. Summary detection uses the wording of the test client's request after a tool result. Ticket flags indicate literal presence. Neither signal is inferred for live traffic.

We gave local **4B** the [four-file release](agent27.md#native-claude-code) through Claude Code with Read and Edit only. A separate test process checked the comparison operators and ticket. Each row is one fresh, sandboxed session on the same Mac. The enforced context includes a 1,536-token reply cap. The client hint uses a 100,000-position reference. It does not change the server limit.

| Window | Client hint | Summaries | Summary seconds | New input | Files passed | Exact ticket | Total seconds |
| ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| 12,288 | 8% | 0 | 0 | 3,397 | 2/4 | Yes | 9.619 |
| 6,144 | 3% | 3 | 48.803 | 10,289 | 2/4 | No | 61.495 |
| 6,144 | 4% | 1 | 17.100 | 6,102 | 2/4 | Yes | 29.013 |
| 6,144 | 5% | 0 | 0 | 3,397 | 2/4 | Yes | 13.650 |
| 6,144, excerpts enabled | 5% | 0 | 0 | 3,391 | 2/4 | Yes | 9.916 |

In the 3% run the ticket was present on request 7, the first summary, and absent on requests 8–11. Request 9 hit the output cap. No server cut took place in any of these sessions. The 5% hint is a diagnostic **above** the 4,608-position input budget. It worked here only because the fixture ended early. A larger tool result can be rejected before that trigger. Runtime differences between these two 5% runs cannot be credited to excerpts.

### Can a new client finish after a failed release?

We checked the edited directory using only the fixture's public tests to decide whether to make one additional request. The second client had a fresh history and the same service, session label and working directory. It could reuse an exact prefix. The decision and follow-up message were fixed before evaluating hidden cases. All runs used a 12,288-position context. Costs include both clients, when applicable, and the checks. The test script exits nonzero on incomplete work even if the client returned a well-formed ticket.

| Additional request | Model forwards | Fresh input | Files passed, before → after | Total seconds |
| --- | ---: | ---: | ---: | ---: |
| None | 9 | 3,397 | 2 → 2 | 9.619 |
| Repeat original instruction | 22 | 6,706 | 2 → 2 | 29.828 |
| Reopen the rules and failed files from a checkpoint | 12 | 4,960 | 2 → 3 | 19.218 |
| Also show the public assertions | 12 | 5,007 | 2 → 3 | 21.994 |
| Attach the `handoff brief` note to the task | 12 | 4,982 | 2 → 3 | 43.850 |
| Same note, request a minimal literal edit | 12 | 5,027 | 2 → 3 | 54.660 |

Shipping and quota passed initially. All four targeted requests repaired renewal while booking still failed. In the brief run the first booking edit changed the comparison but failed the final check. The next edit violated the permitted syntax structure. Asking for the smallest complete expression preserved the permitted structure but did not fix the comparison. It produced 2,308 output tokens across both clients, up from 1,066, and failed the ticket-only format. The same local formatter as `handoff brief` supplied the note from a live manifest. The benchmark also supplied its own task constraints and filenames, with no generated summary. The CLI's on-disk verification has separate tests.

Returning the ticket alone did not imply completion. These are separate development runs with different temporary directories and background load. The first pass reached the same file outcomes. Its exact tokens could differ. In the brief run even the initial client took 23.84 seconds. Fewer processed tokens need not mean a faster run under contention. None of these runs measures 27B performance.

The [session counters](agent/native4.csv) encode passed files in a bit mask with shipping = 1, booking = 2, quota = 4 and renewal = 8. The [request counters](agent/native4_turns.csv) include input, actual reuse and summary costs. The replay checks their arithmetic.

```sh
# One arm per invocation. Change the client percentage or the follow-up policy.
python -m scripts.check_native_project qwen4 --reserve-mib 5632 --context 6144 --client-percent 4
python -m scripts.check_native_project qwen4 --reserve-mib 5632 --on-failure handoff
python -m scripts.check_native_project qwen4 --reserve-mib 5632 --on-failure brief
```

### Making a long prefill interruptible

With a positive `--reserve-mib`, the hybrid worker evaluates the cache graph in groups of four layers for chunks of 512 positions or more and eight layers for shorter chunks. It samples memory between groups. Only a completed token chunk becomes a reusable cursor. The same token boundaries and projections are used. Changes in other applications can still outpace sampling.

In the [27B layer comparison](agent/prefill_groups.csv) each section of 16 layers received identical activations in both forward and reverse arm order. Hidden outputs were passed between sections. The 72 measured calls checked 2,376 hidden and cache tensors against the reference without a mismatch. Columns show the **median longest uninterrupted interval** within a section and the change in aggregate cache-evaluation time for the selected grouping. They exclude model load, output materialization for the next section and final generation.

| Positions per chunk | One evaluation | Groups of eight | Groups of four | Selected grouping cost |
|---:|---:|---:|---:|---:|
| 128 | 165.51 ms | 88.19 ms | 44.72 ms | +1.3% |
| 512 | 1,278.10 ms | 699.75 ms | 353.90 ms | −0.5% |
| 768 | 1,060.03 ms | 561.80 ms | 285.50 ms | +2.0% |

The 512-position run overlapped heavier activity, with individual four-layer intervals up to 620 ms. Compare the arms **within** a run. The small time differences are not evidence of a throughput improvement. All three runs reported zero additional system swap-out. To reproduce, run `python -m scripts.check_prefill_groups qwen27 --length 768` and repeat with 512 and 128.

On the small hybrid test model, cancellation at three points for each KV precision left no usable partial cursor. The next cold runs matched the uninterrupted outputs. On the actual 4B server, lowering the observed allowance in a controlled test interrupted the job after 512 of 1,562 input positions. It took 0.071 s to reach standby in this run and the MLX allocator reported zero active MiB. CPU counts still worked. A separate manual retry reused zero positions and answered correctly. See `python -m scripts.check_active_reserve qwen4 --retry`.

### Consecutive tool calls

Claude Code ran six local sessions with a scripted responder and temporary files. It requested six reads followed by a final answer. With `--max-identical-rounds 3`, three identical exchanges stopped the next generation before model startup or queue admission. The client exited with an error. It retried each denial twice, so the gateway counted **three rejected HTTP attempts per stopped session**. No real model was loaded.

| Read target and result | Limit | Generations | Longest identical run seen by the responder | Client exit |
| --- | ---: | ---: | ---: | ---: |
| Same missing file | Off | 7 | 6 | 0 |
| Same missing file | 3 | 3 | 2 | 1 |
| Same file, same bytes | Off | 7 | 6 | 0 |
| Same file, same bytes | 3 | 3 | 2 | 1 |
| Same file, changing bytes | 3 | 7 | 0 | 0 |
| Different paths, same bytes | 3 | 7 | 0 | 0 |

The request containing the third completed round never reaches the responder. The optional limit can also stop intentional polling, so it defaults to off. The measurement only tests client behavior. [Raw counts](agent/rounds.csv) · `.venv/bin/python -m scripts.check_repeats` · [configuration](../docs/agent-memory.md#判断工具调用有没有进展)

The same script exercises [three additional controls](agent/failure_stops.csv) with a different path on every read. With only the identical-round limit, six missing files led to seven scripted responses. Adding `--max-failed-rounds 3` ended the CLI after three responses. The CLI sent three rejected HTTP attempts, none of which invoked the responder. When the third and sixth reads succeeded, the CLI finished all seven responses despite four errors. These are real client reads against scripted tool choices. There are no generated repairs in this control.

## Copying and editing are different outcomes

[Prompt lookup](agent/lookup4.csv) on Qwen3-4B, greedy warm decode, two laps per case, throughput computed as total tokens after the first divided by total decode seconds.

| Request | Normal tok/s | Lookup 8 | Lookup 16 |
| --- | ---: | ---: | ---: |
| Direct source rewrite | 125.77 | 177.32 | 180.19 |
| Full-file JSON tool call | 124.02 | 151.92 | 150.61 |
| Small edit | 123.65 | 123.86 | 124.02 |
| Generate new code | 127.30 | 127.96 | 128.49 |

Thirty paired rows including six sampled checks preserved target tokens and tool payloads. For full-file JSON the code parsed but the strict reference formatting check failed in every arm. Lookup copies candidate tokens, it cannot correct the target model. Low-overlap tasks had little to copy. Use `python -m scripts.measure_lookup qwen4` and `python -m scripts.measure_lookup qwen4 --temperature 0.5 --top-p 0.9 --case rewrite full --laps 1`.

In a separate [four-phase coding trial](agent/phases4.csv), none of seven 4B variations completed all phases. Requiring a read of current bytes before writing prevented stale edits, but even the version with actionable tool errors completed only three. One run skipped the policy while passing the public code checks, which still counts as failure. The rows record historical changes to wording, guardrails and feedback, including a rejected extra reminder. They are diagnostics, not independent samples. For the current version, serve with `--context 4096 --max-output 768 --compact-tools`, then run `python -m scripts.check_long_agent --max-tokens 768 --no-restart --focused --verify-reads`. The client owns these decisions. The server neither edits files nor bypasses read checks.

### What happens when the baseline already uses MTP?

The [27B rewrite](agent/lookup27.csv) uses the same single-comparison change as the 4B fixture. Each arm shares 173 of 174 input positions. The reference uses the local MTP head with a block size of three. The experimental arms can also propose copies, falling back to MTP on a miss. All 13 measured outputs matched their respective warm reference in all 127 token IDs and passed the strict file check. Width counts the current token plus proposed tokens.

| Series | MTP only | Lookup 5 | Lookup 8 | Lookup 16 |
| --- | ---: | ---: | ---: | ---: |
| Pilot, one lap, tok/s | 42.39 | — | 31.06 | 15.50 |
| Two opposite orders, tok/s | 33.54 | — | 29.41 | 16.20 |
| Peak MLX MiB in those two laps | 15,735.6 | — | 16,455.1 | 17,608.4 |
| Separate short-width pair, tok/s | 40.74 | 39.30 | — | — |

The wide setting accepted 180 of 210 copy proposals over two laps. Verifying those proposals still cost more than using MTP alone. The extra 1,872.8 MiB at width 16 is consistent with thirteen additional steps of recurrent history at roughly 144 MiB per step. This is temporary verification state, separate from the attention cache for the growing conversation. The short-width run had a peak of 16,023.6 MiB. A prior short-width attempt stopped at a system memory warning before producing a timed row. The completed runs recorded normal pressure and no additional swap. Compare methods within each pair because other applications varied across runs.

To reproduce the two paired runs, use `python -m scripts.measure_lookup qwen27 --case rewrite --width 8 16` and `python -m scripts.measure_lookup qwen27 --case rewrite --width 5`. The server defaults to MTP without prompt copying on this model. The result is specific to a source rewrite, with no evidence of more successful edits from longer proposals.

### Separating transient verification state from history

The optional `--tiled-verify` path addresses two costs on a single text request. For compatible 4-bit affine projections, neighbouring Metal threadgroups reuse the same rows of weights across short time tiles. Each unpadded GDN layer keeps its starting state, final state and the small transition inputs. A partial acceptance replays only the accepted prefix of the recurrence. An abort restores the original state. Full acceptance keeps the final matrix. Convolution and attention rollback still use MLX-VLM. No extra text, changed checkpoint or external draft model is required.

[All 64 layers](agent/tiled_checks.csv) were read in groups of four to fit beside other applications. For each KV precision the original and tiled verifiers received the same 132-position prefix and 15 blocks, including two aborts. Both retained 72 positions. In total, 8,960 hidden and cache tensors and 45 output projections matched exactly. This tests equality within each precision. It does not establish that 4-bit attention preserves the answers of 16-bit attention.

The [first-group timing test](agent/tiled_first.csv) keeps the first three recurrent layers and one attention layer loaded. It uses 20 alternating pairs per width, then repeats the sweep with the order reversed. Each pair gets the same new inputs and the same retained length. The timer ends after committing and materializing the cache. Extra memory is the peak above active MLX arrays just before that call.

| Verification width | Pass 1 median ms, original → tiled | Pass 2 median ms, original → tiled | Faster tiled calls | Pass 1 extra MiB, original → tiled |
| ---: | ---: | ---: | ---: | ---: |
| 3 | 3.71 → 3.61 | 4.54 → 4.72 | 20/40 | 30.47 → 12.47 |
| 5 | 6.72 → 5.22 | 8.28 → 6.50 | 40/40 | 50.64 → 14.64 |
| 8 | 9.62 → 7.79 | 12.72 → 10.29 | 40/40 | 80.23 → 17.24 |
| 11 | 26.74 → 10.20 | 43.51 → 17.27 | 40/40 | 109.04 → 20.61 |
| 16 | 38.00 → 14.66 | 43.92 → 16.78 | 40/40 | 160.85 → 28.05 |

At width three the direction of the timing change reverses. The smaller temporary allocation is the more consistent benefit. These timings exclude the other 60 layers, draft proposals, output projection, token sampling, tool execution and prefill. To reproduce on an otherwise idle Mac with the pinned vision runtime installed, use

```bash
python -m scripts.check_tiled
for bits in 16 8 4
do
  python -m scripts.check_tiled qwen27 --bits "$bits"
done
python -m scripts.check_tiled qwen27 --time-first-group
python -m scripts.check_tiled qwen27 --time-first-group --reverse
```

### Full 27B decode after tiling

[The full-model pairs](agent/tiled27.csv) use MTP 3, a 1,024-position context, native attention storage and greedy sampling. Each run first obtains an untimed reference, then replays the same prompt with all but one input position reused. All 20 measured generations matched their own reference token for token. Timing starts at the request. The rate excludes the first token, while elapsed seconds include it.

| Request, two opposite orders | Normal MTP → tiled + lookup 5, tok/s | Mean seconds | Peak MLX MiB | Accepted copy tokens |
| --- | ---: | ---: | ---: | ---: |
| Return a file with one comparison changed, 127 tokens | 26.66 → 34.19 | 4.785 → 3.746 | 15,735.6 → 15,335.1 | 154 / 160 |
| Emit a targeted edit call, 72 tokens | 39.49 → 40.20 | 1.852 → 1.822 | 15,767.7 → 15,367.5 | 4 / 8 |
| Start a new function, capped at 96 tokens | 26.92 → 22.30 | 3.590 → 4.326 | 15,572.3 → 15,172.9 | 0 / 0 |

Both file tasks passed their exact edit checks. The new function was truncated by design and has **no quality score**. Its control varied from 33.68 to 22.41 tok/s between laps. The tiled arms at widths 8 and 16 on the rewrite reached 33.60 and 31.68 tok/s. A separate one-lap pilot on that file measured 30.22 for ordinary MTP, 31.54 for tiled MTP, 29.03 for ordinary lookup 5 and 38.62 for tiled lookup 5. These small interleaved runs support trying `--tiled-verify --lookup 5` on repeated copy-heavy outputs. They give no basis for enabling the pair on every coding turn.

The four complete runs recorded normal memory pressure and zero additional swap. Three partial series, including attempts at the full-file tool call, stopped without a stable pair and are excluded. Do not compare absolute speeds with the earlier standalone lookup series. Application load varied and these tests omit the client, filesystem and cold start.

```bash
python -m scripts.measure_lookup qwen27 --context 1024 --case rewrite --width 5 --paired-tiles --laps 1
python -m scripts.measure_lookup qwen27 --context 1024 --case rewrite --width 5 8 16 --tiled-copies --laps 2
python -m scripts.measure_lookup qwen27 --context 1024 --case small --width 5 --tiled-copies --laps 2
python -m scripts.measure_lookup qwen27 --context 1024 --case code --width 5 --tiled-copies --laps 2
```

## A tool log can move before the next client summary

Run `python -m scripts.measure_roots qwen27 --tokenize-only` for the real tokenizer and `python -m scripts.check_layers qwen27` for a small offline check with the **first four of 64** actual 27B decoder layers. The latter evaluates an embedding, three gated recurrent layers and one full-attention layer. Its outputs only test correctness of the rollback path. There is no full-model answer or decode rate.

In this fixture a fresh handoff preserves 766 positions. A rewritten log preserves 841, and the prefill retry can restore 2,763. At each precision, the check compares five restored states against cold recomputation with identical partitions, including the last hidden vector. Native KV passed 45 tensor comparisons and packed 8/4-bit each passed 65. Peak MLX allocations for this check were 2,190, 2,093 and 2,081 MiB. Packing keeps all GDN arrays at their original precision. A packed cache need not reproduce native outputs. The dedicated temporary directory is removed on exit.

On a machine with room for the full target, `python -m scripts.measure_roots qwen27` compares the old one-anchor policy to the dual policy. It checks both log cuts and handoffs, exact retry, policy changes and scope isolation. It stops on an output mismatch. For the RAM bound and SSD trade-off see [the memory guide](../docs/agent-memory.md).

### When an explicit handoff changes the answer

A separate [paired client test](agent/layout4.csv) holds Qwen3-4B, the system message, tool catalog, goals, phase checks, eight-call limit and 768-token output cap fixed. One variant uses a synthetic assistant turn for the host's checkpoint. The other packs the same contract, status and current instruction into one caller message. The last real tool exchange, if needed, remains separate. The server never changes roles. A restart reopens the manifest in a new scope before phase three. It does not reload the model.

| File order | Client restart | Assistant turn, phases passed | Single request, phases passed | Output tokens in each run |
|---|---|---:|---:|---:|
| Original | No | 3/4 | 4/4 | 2,407 → 1,674 |
| Original | Yes | 3/4 | 4/4 | 2,267 → 1,696 |
| Reversed | No | 2/4 | 2/4 | 1,384 → 1,314 |
| Reversed | Yes | 2/4 | 2/4 | 1,429 → 1,190 |

Runs stop at the first failure. The reverse runs never attempted the fourth task. The original layout with a restart reached passing public tests on its last turn but did not finish within the limit. Both reversed layouts stopped after a failed edit on booking. In one additional reversed, restarted trial the client asked once for a correction after a failed check. Output grew from 1,190 to 2,180 tokens and the second attempt hit the cap. This diagnostic remains off by default. One run per cell on the same four small files is insufficient to recommend a default for other projects or models.

Use `--context 4096 --max-output 768 --compact-tools` on the 4B server. Run each condition on its own clean service. Omit `--single-request` for the assistant checkpoint, add `--no-restart` to keep the scope constant, and add `--reverse` for the second order. Only the extra diagnostic uses `--follow-up`.

```sh
python -m scripts.check_long_agent --max-tokens 768 --focused --verify-reads --single-request
```

## Same prompt, different patch

Qwen3-4B, 4-bit weights, native KV, greedy decoding. A release edit starts with
420 input tokens. All runs ask to read the same two files in the same 42
generated tokens, then receive **identical 601-token inputs**. We compare the
proposed patch to the file contract and hidden checks. The cold control clears
all model state immediately before the 601-token request. No automated repair
or second sampling is used. [Per-run evidence](agent/align4.csv).

| Reuse policy | Started empty | After another file | Cold second request | Positions reused after another file, first / second |
| --- | --- | --- | --- | ---: |
| Default, 512 | Pass | Shape violation | Shape violation | 408 / 419 |
| Aligned, 512 | Shape violation | Shape violation | Shape violation | 0 / 0 |
| Aligned, 256 | Shape violation | Shape violation | Shape violation | 256 / 256 |
| Aligned, 128 | Output limit | Output limit | Output limit | 384 / 384 |

The first two default patches share their first 131 tokens. The preceding
420-token request has identical K/V values over the shared first 408 rows in
all 72 tensors. All 72 differ over the next 11. A fresh state split at 408
reproduces the failure. Rebuilding the 419 rows together reproduces the pass.
Comparing the final 11 rows before any attention lookup, embeddings and the
first normalized inputs are identical, but all three Q/K/V projections already
differ. This locates a source of numerical sensitivity. It does not isolate
the cause of every lost edit.

The optional flag controls this source of variation. It can cost substantial
prefill work and gives no task success guarantee. In a separate
[cache exercise](agent/paths4.csv), all 44 replay paths matched their own
cold references at every **2,421** prefill positions and both output tokens.
There were 11 paths each at 512 with native, 8-bit and 4-bit KV, and at 128
with 8-bit KV. The checks include RAM return, isolation, an edit, cancellation
in each phase and a two-part SSD recovery. Precision is held fixed within
each comparison. At 512, editing a row repeated 16 shared positions and
shortening the log repeated 369. Exact retries repeated none.

```sh
python -m scripts.check_alignment qwen4
for step in 128 256 512; do
  python -m scripts.check_alignment qwen4 --aligned "$step"
done
for bits in 16 8 4; do
  python -m scripts.check_alignment qwen4 --aligned 512 --sweep --kv-bits "$bits"
done
python -m scripts.check_alignment qwen4 --aligned 128 --sweep --kv-bits 8
```

## Edits inside one file

CPU only. We put a 3,000-row synthetic code manifest in a single message. The control caches at message boundaries. The new path checks the exact tokenizer configuration, splits large messages at isolated newlines, caches lexical blocks and indexes intact messages. Six interleaved repetitions per input. Elapsed is the median for rendering, tokenization and commit in milliseconds. All token IDs matched the original full-template path, including 128 randomized boundary tests per tokenizer. The fixtures exceed typical serving windows and were never submitted to a model.

| 27B tokenizer | Message ms | Indexed ms | Common prefix | Lexical positions reused |
| --- | ---: | ---: | ---: | ---: |
| Unchanged | 0.757 | 0.756 | 92,980 | 92,980 |
| Insert near top | 75.604 | 3.943 | 14 | 89,975 |
| Replace middle row | 82.190 | 6.919 | 46,503 | 86,965 |
| Drop 25 rows | 84.381 | 15.763 | 46,487 | 75,527 |
| Move two halves | 87.345 | 19.241 | 15 | 72,701 |

An unchanged suffix can save tokenization, even when causal model state cannot be reused. The first implementation rescanned identical messages and added ~0.56 ms on the 27B retry. The final version keeps an ordered list of block hashes so an unchanged file skips that scan. System load varied across trials. Compare only paired measurements. [All 4B and 27B rows](agent/files.csv) · run `python -m scripts.measure_file_edits qwen4 qwen27 --rows 3000 --repeats 6 --fuzz 128` for the indexed comparison.
