# Keep the decision as well as the cache

These development checks use the same [36 GiB M4 Max](agent27.md). Recompute the numbers with `python -m benchmarks.memory_replay` from the repository root. The replay checks counters captured at collection. It cannot reconstruct text, tokens or tensors. The [serving results](serving.md) cover long requests, prompt lookup and switching clients.

## Changing decisions in repeated tool logs

In eight constructed build histories a warning, an obsolete decision or an old test report can precede a final target and suite status. Each history contains eight tool exchanges. The two excerpt policies replay successive requests in a 4,096-token window and make three cuts, shortening six older results. We decode the last question once from a cold cache per arm, without relying on earlier answers. A separate 16,384-token window fits the uncut reference.

| History supplied | Both lines present | 4B exact answers | 4B total input | 27B total input |
|---|---:|---:|---:|---:|
| Whole log | 8/8 | 5/8 | 63,454 | 65,451 |
| First diagnostic line | 0/8 | 0/8 | 26,150 | 28,188 |
| Last labeled decision and test line | 8/8 | 7/8 | 26,222 | 28,275 |

The last two columns sum eight final prompts. [4B runs](agent/receipts4.csv) score exact answers including case and punctuation. [27B input counts](agent/loglayout27.csv) use its tokenizer. The failed 4B revision in Chinese still contained both correct lines. These cases stress one particular failure. Shortening arbitrary logs can discard critical information and remains opt-in. Where the result matters, inspect the original source and rerun the relevant checks.

For a repeated request, the service can now reconstruct excerpts from ranges in the supplied text. It verifies the complete earlier prefix first. The [CPU-only experiment](agent/rangeindex.csv) compares two ways of rebuilding 18 old results. It checks every character, excludes tokenization and inference, and times 11 alternating pairs. Background activity varied on this Mac. These times do not measure model latency.

```sh
python -m scripts.measure_receipts qwen4
python -m scripts.measure_receipts qwen27 --render-only
python -m scripts.measure_receipts qwen27 --indexes
```

### Does the 27B decoder follow that evidence?

For each shortened input, we tested the exact answer and stop token through all 64 layers using native KV. Each next-token argmax must agree through EOS. [The path checks](agent/logpaths27.csv) matched 0 of 8 for the first diagnostic and 7 of 8 for the selected lines. After the first disagreement a forced sequence no longer tells us what the model would actually say. Different tokenizations can also produce identical text.

On the remaining mixed-language case, [a separate greedy decode](agent/bilingual27.csv) supplied only the prompt and the model's own prior tokens. The selected version contained both expected strings. The earlier version contained only the status. Both stopped on their own and **both failed exact text comparison**. Substring presence alone does not establish a correct decision.

These probes use one local model and no draft head. Four layers at a time stay live, with a check against an unsliced eight-layer prefix. The free decode reopens the weights for each step to keep allocation bounded. It is an offline correctness check with heavy disk reads. A small hybrid separately compares eight steps of this procedure with in-memory greedy decoding for four KV formats. The failed first attempt at cohort 1 hit the system swap guard before any complete result. The two complete cohorts and the short decode recorded zero additional swap-outs.

```sh
python -m scripts.check_hybrid
python -m scripts.check_streamed qwen27 --receipt-batch 0
python -m scripts.check_streamed qwen27 --receipt-batch 1
python -m scripts.check_streamed qwen27 --free-log bilingual
```

### Source fields across tool cuts

An unmarked `replica_port = 47293` and a labeled project decision occur in the first file. Claude Code 2.1.358 reads 8 or 24 temporary files using its real Read tool. The local Qwen3.8-27B tokenizer measures every input, including requests for summaries. The client gets 32,768 positions with 4,096 reserved. A scripted responder copies only visible evidence into its summaries. This is an optimistic test of **input retention**. No inference or timing is involved.

| 24 reads | Peak input | Requests over budget | Client summaries | Server cuts | Both facts in last input |
| --- | ---: | ---: | ---: | ---: | --- |
| Full replay | 197,002 | 21 | 0 | 0 | Yes, beyond budget |
| Earlier client summary | 27,233 | 0 | 9 | 0 | Yes |
| Tool excerpts | 22,676 | 0 | 0 | 11 | Missing port |
| Excerpts with `--keep-symbols` | 22,666 | 0 | 0 | 11 | Yes |
| Client and excerpts | 18,849 | 0 | 9 | 4 | Yes |
| Client and both options | 18,843 | 0 | 9 | 4 | Yes |

The [8-file and 24-file controls](agent/symbol_cli.csv) both lost the port in the excerpts-only arm. Counting an oversized request means continuing in a fixture where a real service would reject it. Path spelling varies between temporary directories, so the small peak differences between adjacent controls carry no speed or compression claim. The changed suffix total in the 24-file run with symbol retention alone was 201,528 positions, above the uncut 197,002. Smaller peak context need not mean less prefill work. The server can preserve a named fragment in a tool result it receives, but cannot undo a lossy client summary.

```sh
python -m scripts.check_native_compact qwen27 --compare-tools --parts 8
python -m scripts.check_native_compact qwen27 --compare-tools --parts 24
```

### What happens when the server actually refuses a large request?

In this [20-run replay](agent/enforced_windows.csv) the local gateway returns HTTP 400 whenever the tokenized input plus 4,096 output positions exceeds 32,768. Each cell shows **files fully admitted / refusals**. A file counts only if every generated row reached at least one accepted input, including the row with the port and the row with the decision. The harness also checks CLI completion and the last input for both facts. A refusal can be recovered by the client.

| Files × rows | Client defaults | Earlier summary | Named excerpts | Earlier + named | Named + second trim |
| --- | ---: | ---: | ---: | ---: | ---: |
| 24 × 380 | 24 / 7 | 24 / 0 | 24 / 0 | 24 / 0 | 24 / 0 |
| 64 × 380 | 64 / 21 | 64 / 0 | 64 / 0 | 64 / 0 | 64 / 0 |
| 24 × 720 | 4 / 4 | 6 / 4 | 24 / 0 | 6 / 0 | 24 / 0 |
| 64 × 720 | 4 / 4 | 6 / 4 | 64 / 2 | 6 / 0 | 64 / 0 |

The earlier trigger uses the local `--agent-context` hint. Named excerpts use `--compact-tools --keep-symbols`. The last column adds `--trim-excerpts` with the default client trigger. On the longer files the earlier trigger alone led to four refusals of summary requests. The combined earlier + named arm stopped after six files with exit code 1 despite zero refusals. Counting only HTTP errors would miss these failures.

The second trim fired once on the largest trace, shortening 49 old excerpts by 3,518 positions in total. The peak admitted input was 28,559 of 28,672. All 46,080 rows were seen across 65 accepted requests. Retention of individual rows in the last prompt is neither required nor expected. Compared with named excerpts alone, cumulative changed suffixes went from 1,034,851 to 1,025,014 positions. Much of the work is still reading new logs. The other three workloads never triggered the additional shortening.

These are real Claude Code 2.1.358 file reads and Qwen3.8-27B token counts with a scripted responder. The script requests the next file and carries visible facts into summaries. It cannot measure model recall, autonomous tool choices or speed. Temporary paths and client versions can affect the counts.

```sh
python -m scripts.check_native_compact qwen27 --enforce --parts 64 --rows 720
```

### Coordinating the client with server excerpts

We varied the native summary trigger **with all three server excerpt options enabled**. A value of 40 sets the client's override to 40% of its 100,000 reference. That hint does not change the maximum accepted input of 28,672. Each cell shows **successful summary responses / HTTP context refusals**. Failed exits are marked separately.

| Read sequence | Unset | 22 | 36 | 40 |
| --- | ---: | ---: | ---: | ---: |
| 64 × 720 rows | 0 / 0 | 3 / 0, exited at file 6 | 3 / 0 | 1 / 0 |
| 96 files, 64 to 720 rows | 1 / 1 | 36 / 0 | 12 / 0 | 1 / 0 |
| 80 files, bursts up to 980 rows | 1 / 1 | 31 / 0 | 7 / 0 | 7 / 0 |

The [14 runs](agent/client_timing.csv) include 32 and 44 on the uniform file sequence, with 19 and 1 summaries respectively. The unset uniform case reuses the same run as the last column above. We then tested 36 and 40 against the two variable file sequences. All completed trials admitted every source row at least once and retained both requested fields in the last input. On the mixed sequence, 40 had only 325 positions to spare at its peak. At 36 the margin was 3,184. No universal trigger follows from these cases.

These runs used the same scripted summaries and real client reads as above. They do not include a model-generated summary's time, quality or variable length. The mixed trace at 40 still changed 807,020 suffix positions across the session. A reduction in summary count does not establish a proportional speedup. The optional client override leaves the default behavior unchanged.

```sh
python -m scripts.check_native_compact qwen27 --cadence large
python -m scripts.check_native_compact qwen27 --cadence mixed
python -m scripts.check_native_compact qwen27 --cadence burst
```

### Can the model read a retained value?

Eight constructed histories ask for the last value of a setting from the first tool result. Six have unmarked assignments or calls, one uses prose only, and one has a labeled decision. Each contains an earlier value or a similar name. The final request is decoded once per arm in a fresh Qwen3-4B cache. Scores require the exact digits, with no tool calls. The [final inputs and answer flags](agent/symbol_answers.csv) record both tokenizers and the actual 4B generations.

| Supplied input | Correct source fragment visible | 4B exact | 4B positions | 27B positions |
| --- | ---: | ---: | ---: | ---: |
| Whole log | 8/8 | 6/8 | 63,446 | 65,419 |
| Tool excerpts | 1/8 | 1/8 | 25,998 | 28,015 |
| Excerpts plus requested names | 7/8 | 7/8 | 26,056 | 28,081 |

Position totals sum the eight final prompts per arm. The two short arms used three cuts over eight requests and preserved the same last two tool results. Name matching kept six additional values for 58 extra positions on 4B and 66 on 27B. Both excerpt policies dropped the prose-only fact. The whole log included both the old and the current settings. The 4B model missed the CLI option and the marked decision on that arm. These development probes isolate a specific risk of excerpting, with no inference about overall coding success.

Qwen3.8-27B passed the [exact path check](agent/symbol_paths27.csv) on 1/8 ordinary excerpts and 7/8 with name matching. For each fixed three-digit answer we checked the top next-token choice at every position through EOS, stopping credit at the first disagreement. The two cohorts traversed all 64 layers in groups of four, with a resident eight-layer control. Both reported a peak MLX allocation of 3,413 MiB and zero new system swap-outs. This protocol cannot score alternate answers or predict serving throughput. There was no full-history 27B generation in this test.

```sh
python -m scripts.measure_receipts qwen4 --symbols
python -m scripts.measure_receipts qwen27 --symbols --render-only
python -m scripts.check_streamed qwen27 --symbol-batch 0
python -m scripts.check_streamed qwen27 --symbol-batch 1
```

### Keeping a cited line

The opening request specified a path and a line number. Only an older, numbered `Read` response for the corresponding file is eligible. The planner matches the actual path, offset and line numbers, then copies the literal range. A line that was never returned is unavailable. Enabling this uses the existing `--compact-tools --keep-symbols` option. File locations and symbol matches share the two-span limit.

**Client replay.** A real Claude Code client read 64 synthetic files of 720 lines each. The responder issued scripted reads. Two independent planners processed each exact input with the same tokenizer. One selected ordinary excerpts, the other also looked up `part-0.txt:123`. The request omitted the setting name so the comparison did not trigger identifier selection. After shortening, the specified line remained present on all 63 subsequent turns with location matching and on none with ordinary excerpts. This tracks **one location across a session**, not 63 distinct tasks.

| Tokenizer | Highest input length | Shortened again | Additional positions per affected request | Client summaries | Rejected requests |
|---|---:|---:|---:|---:|---:|
| Qwen3-4B | 28,594 | 57 excerpts | 21 | 0 | 0 |
| Qwen3.8-27B | 28,606 | 49 excerpts | 23 | 0 | 0 |

Both saw all 46,080 source rows at least once. These are input lengths. In a continued session the additional positions can remain cached. [Short and long transcripts](agent/locations_native.csv) · `python -m scripts.check_native_compact qwen27 --locations --enforce --parts 64 --rows 720`. Replace the alias with `qwen4` or remove the last two options for eight smaller files.

**Model answers.** Four constructed questions in English and Chinese asked for a number at a particular line in Python, JavaScript, an environment file or YAML. A different number near the end of each source survived every rendering. Each shortened history went through three cuts. On the 4B checkpoint, four full inputs totaling 32,351 positions yielded four exact answers. Ordinary excerpts used 13,262 positions and yielded zero. Location-aware excerpts used 13,314 and yielded four. The 52-position difference is the sum over four final prompts. These checks do not infer patch quality or retention of other details. [Per-case rows](agent/locations.csv) · `python -m scripts.measure_receipts qwen4 --locations`.

The [27B path check](agent/locations_paths27.csv) uses all 64 decoder layers. With ordinary excerpts, the first greedy token differed on all four questions. Preserving the cited line cost 14 positions per input and matched all four digits-and-stop sequences exactly. This test scores fixed candidates through the first disagreement. It cannot tell us what a failed response would have been. Reproduce with `python -m scripts.check_streamed qwen27 --locations`.

A second [27B run generated every answer](agent/locations_free27.csv) without supplying any expected output token. The first check was the Chinese JavaScript question. We extended that check to the three remaining cases. Ordinary excerpts scored 0/4 and the cited lines scored 4/4, for 14,258 and 14,314 total prompt positions respectively. Both methods reached EOS in all four pairs. These repeat the same questions. Reopening the weights per token keeps the live MLX footprint low and makes these times unsuitable for estimating serving speed. There is no 27B full-history generation arm here.

```sh
for name in js-line python-line env-line yaml-line
do
  python -m scripts.check_streamed qwen27 --free-log "$name"
done
```

### Later file citations

What if the user names the line **after** compaction? The first request warms a fixed synthetic history. The follow-up changes only the final question, and the third request repeats it exactly. Both arms use `--compact-tools --keep-symbols`. Only the second enables `--follow-lines`. The current client request still includes the full original file. The optional view copies text into the original tool result only.

| Model and tool history | Exact answers, off → on | Extra prompt positions per question | Total fresh positions, off → on | Mean first token in seconds, off → on |
|---|---:|---:|---:|---:|
| 4B, four reads | 0/4 → 4/4 | 13 | 109 → 5,727 | 0.066 → 1.664 |
| 4B, eight reads | 0/4 → 4/4 | 13 | 109 → 8,711 | 0.061 → 1.969 |
| 27B, four reads | 0/1 → 1/1 | 14 | 142 → 1,973 | 1.586 → 15.778 |

For the single 27B example the changed text started after 488 shared positions. There was no usable recurrent checkpoint there. An exact retry reused 1,972 of 1,973 positions and reached its first token in 0.102 s. The two 4B histories use the same four questions. The 27B question is also one of those four. The costs are individual development observations under varying background load. These fixtures test access to historical evidence, not the freshness of a file or ability to fix a repository. [Counters for all 54 requests](agent/follow.csv).

```sh
python -m scripts.measure_follow qwen4 --logs 4
python -m scripts.measure_follow qwen4 --logs 8
python -m scripts.measure_follow qwen27 --logs 4 --cases python-line
```

Append `--render-only` to inspect exposure and the changed suffix without loading the model. All runs above used 4,096 positions, a 512-position reply reserve, a 32-token answer cap, single-token greedy decoding and native KV. The 27B run also used `--cache-edits`.

### Anticipating a later file citation

In these deliberately sparse fixtures, the file includes one short assignment among comments and another value near the end. We tried two ways to avoid invalidating most of the prefix when a user asks about a line later.

1. [Keep the whole 60-line file](agent/pin.csv). This sped up the question but reduced exact answers. It is a negative control available only in the benchmark.
2. [Keep one or two likely source lines](agent/warm.csv) when the earlier file has few such lines. A later citation in the middle uses ordinary line selection again. All four fixtures have one predictable middle line. This is a favorable condition for the heuristic.

The baseline in **each pair** uses `--compact-tools --keep-symbols --follow-lines`. The first request warms a fixed history. The second replaces its last question with a file-and-line citation. A third identical request checks repeatability and is excluded from the timings. These are new runs on the same four 4B questions. Compare timings within a row because background load varied.

| Treatment | Tool records | Follow-up exact, baseline → treatment | Mean follow-up first token, s | Mean time including first request, s | Fresh positions across both requests, sum |
|---|---:|---:|---:|---:|---:|
| Whole file | 4 | 4/4 → 3/4 | 1.782 → 0.079 | 4.030 → 3.442 | 12,759 → 10,614 |
| Whole file | 8 | 4/4 → 2/4 | 2.664 → 0.083 | 5.764 → 4.414 | 18,727 → 13,598 |
| `--warm-lines` | 4 | 4/4 → 4/4 | 1.276 → 0.059 | 2.856 → 1.643 | 12,759 → 7,193 |
| `--warm-lines` | 8 | 4/4 → 4/4 | 2.155 → 0.080 | 4.620 → 2.549 | 18,727 → 10,177 |

Each successful prediction added 13 positions upfront. The explicit question rendered the same tokens as ordinary follow-up selection. A matching prefix still needs a usable KV boundary. Neither strategy proves the file is still current. Dense files, a different line, a corrected user request or a deleted receipt can erase the gain. A wrong guess can add work. All 32 exact retries matched their preceding generation. Each run reported normal pressure and zero additional swap.

```sh
for n in 4 8
do
  python -m scripts.measure_follow qwen4 --logs "$n" --pin --reserve-mib 5632
  python -m scripts.measure_follow qwen4 --logs "$n" --warm --reserve-mib 5632
done
```

#### What if users ask something else?

The [mixed set](agent/line_mix.csv) changes the question after the same initial acknowledgement. Eight cases include a hit, an unpredicted line, a different file, a dense package source file, a second read of the same path, an unrelated turn, two plausible assignments and an already visible line. The test resets the worker's cache between pairs, alternates which arm runs first and charges **both** requests. It verifies the initial acknowledgement before appending it. The worker can reuse some generated tokens beyond the previous input.

With four records on 4B, both policies got 8/8 questions right. The original warm policy at `bb6eb13` **increased** fresh positions from 21,202 to 21,465 and worker time from 24.605 to 24.849 s. A hit saved 1,405 positions. Asking about an already visible line cost 1,418 extra because dropping the earlier guess changed the beginning of the excerpt. These eight selected cases do not estimate how often any outcome occurs in real traffic.

When the one cited location fits completely inside a visible edge and the same read has exactly one predictable middle line, the worker now retains that line if there is room. The cited text is unchanged. This kept the prior input prefix intact and reduced the extra work on that case to 13 positions.

| 4B, separate paired runs | Exact follow-ups | Fresh positions for both requests, summed | Worker time, summed |
| --- | ---: | ---: | ---: |
| [Mixed, revised](agent/line_final.csv) | 8/8 → 8/8 | 21,202 → 20,060 | 20.002 → 19.284 s |
| [Only visible edges](agent/line_edges.csv) | 5/8 → 6/8 | 14,330 → 14,434 | 13.666 → 13.854 s |

Read each row within its own run. Background load varied between runs. The second row asks about the head or tail of each of four numbered fixtures. The script verified the complete target line in all 32 rendered tool receipts. Both arms still made errors. With no interior hits, warming always added 13 positions per pair. Leave this option off unless the workload justifies it. Neither row measures 27B.

```sh
python -m scripts.check_line_mix qwen4             # inspect token counts without loading weights
python -m scripts.check_line_mix qwen4 --generate  # requires enough room for the worker
python -m scripts.check_line_mix qwen4 --generate --edges
```

#### Does a real recurrent state survive this edit?

The [27B layer diagnostic](agent/linefork27.csv) processes the 64 real layers four at a time with native KV, the normal 768-position step and a tool checkpoint. Each pair compares three paths. First render the explicit question from scratch. Then recover the earlier request at the last bulk-prefill boundary and process only the new suffix. Finally recompute the whole question with that extra boundary from the start. All 288 hidden and cache tensor checks between resumed and boundary-matched fresh paths passed. This checks that both the attention offsets and GDN state are restored together.

| History | Later input | Shared tokens | Restored at | Fresh suffix | Greedy positions matching expected answer incl. EOS, cold and resumed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Python, 4 records | 1,973 | 1,945 | 1,831 | 142 | 4/4 and 4/4 |
| JavaScript, 8 records | 2,786 | 2,754 | 2,639 | 147 | 4/4 and 4/4 |

The initial two-token candidate also matched in both cases. These are short teacher-forced greedy checks, including every decision through the end token. The warm view and ordinary follow-up rendered exactly the same later token sequence. Reopening layers changes memory and timing. These results give no whole-server throughput or latency estimate.

```sh
python -m scripts.check_line_fork qwen27 --logs 4 --case python-line
python -m scripts.check_line_fork qwen27 --logs 8 --case js-line
```

### What survives a second shortening?

The [same eight questions with 14 logs](agent/trim_answers.csv) use a 4,096-position window, a 512-position reply reserve and an actual request for 32 output tokens. Both arms retain named fields, take nine cuts and excerpt 13 logs. The ordinary inputs still fit the small requested reply. Only the second arm leaves room for the full configured reply. Every final 4B decode starts with an empty KV stack, alternating order by question.

| After 14 logs | 4B positions | 4B exact | 4B generation total | 27B positions | 27B exact path |
| --- | ---: | ---: | ---: | ---: | ---: |
| Named excerpts | 28,792 | 7/8 | 36.016 s | 31,641 | 7/8 |
| Plus `--trim-excerpts` | 23,248 | 7/8 | 28.696 s | 26,601 | 7/8 |

The time is the sum of eight final model requests per arm, excluding planning, earlier turns and startup. This single interleaved pass gives no steady-state latency estimate. The [27B path test](agent/trim_paths27.csv) uses all 64 layers, fixed answer candidates through EOS and eight-layer agreement checks as above. Both models missed the same prose-only field in both arms. No change to the serving default follows from these synthetic examples.

```sh
python -m scripts.measure_receipts qwen4 --trim-excerpts
python -m scripts.measure_receipts qwen27 --render-only --trim-excerpts
python -m scripts.check_streamed qwen27 --trim-batch 0
python -m scripts.check_streamed qwen27 --trim-batch 1
```

### A short side question and a long client session

With [4B and a 512 MiB idle budget](agent/turnback4.csv), a client grows a log, asks an unrelated question in the same session and returns to its previous question. A single saved cut lost the earlier rendering despite a RAM hit. Keeping matching cuts restored the original 2,527 positions. Both strategies passed all ten requests each, including a final retry. Two alternating laps give a latency example, with other work active on the Mac.

| On return | Reused / input | New positions | First token, both laps |
|---|---:|---:|---:|
| One saved cut | 595 / 1,748 | 1,153 | 993 / 1,259 ms |
| Branch history | 2,526 / 2,527 | 1 | 16.5 / 17.6 ms |

The [512-phase simulation](agent/mixed512.csv) uses both tokenizers, parallel tool groups, 31 manifest reloads and 15 injected file changes per row. All six rows fit an 8,192-position window with 1,024 reserved. On 27B, client handoffs alone changed 468,014 suffix positions over 94 handoffs. Eager excerpts changed 603,179 over 63 handoffs. The guarded combination changed 472,165 over 92. The simple handoff is competitive. Suffix counts estimate work from text boundaries. No model, GPU cache, client restart latency or real test outcome is simulated.

```sh
python -m scripts.measure_receipts qwen4 --branch
python -m scripts.measure_windows qwen4 qwen27 --context 8192 --output 1024 --restart-every 16 --shape mixed --compare-cuts --phases 512
```

### Preserve tokenization on a detour

An idle branch can use spare room in its existing byte budget for the last accepted text index. Reclaim the CPU index before trimming or evicting a model checkpoint. Counts do not refresh the branch lifetime. The index belongs to the same session and is never written to disk.

The [tokenizer-only replay](agent/branch_encoding.csv) uses two real tokenizers, a synthetic Python manifest, and placeholder tensor sizes to exercise the parking policy. It alternates test order for 12 repeats over 16 cells. Full token IDs matched in every comparison. On the 19,223-position 27B retry, the median template and tokenization time after a detour was 9.701 ms with the previous active-only policy and 0.159 ms with the parked index. Moving half the file saved only 1.322 ms. Smaller changed files below the line-split threshold saw little effect. These are CPU milliseconds. They do not predict generation time, usable GPU capacity or KV reuse.

```sh
.venv/bin/python -m scripts.measure_branch_encoding qwen4 qwen27 --repeats 12
```

### Read only the missing segments

In a [two-part 4B checkpoint](agent/bridges4.csv), a restored parent supplied 767 KV rows. The child held the remaining 959. Both paths resumed at 1,726 of 1,854 positions. We alternate reading the whole chain and using the proven in-memory ancestor. The timing is for the child request alone, with the earlier parent request common to both arms. All 12 responses matched the original token IDs within their KV precision. The tiny hybrid check also verifies that the original recurrent root survives the join at each precision.

| KV | Snapshot files read | Mean restore | Mean first token |
|---|---:|---:|---:|
| Native | 242.73 → 134.87 MiB | 114 → 81 ms | 246 → 211 ms |
| 8-bit | 128.98 → 71.66 MiB | 93 → 68 ms | 240 → 208 ms |
| 4-bit | 68.30 → 37.95 MiB | 68 → 50 ms | 213 → 189 ms |

Sizes are the sum of files the server had to open and verify. Physical SSD traffic depends on the filesystem cache. The two laps are small warm-machine samples and exclude creating the checkpoint. Sharing requires the same chain and live KV stack. An unrelated session cannot qualify.

```sh
for bits in 16 8 4; do
  python -m scripts.check_return qwen4 --shared --kv-bits "$bits"
done
```

### Can a restarted worker recover the same tool excerpts?

The [cold-start test](agent/coldcuts4.csv) compares uninterrupted Qwen3-4B inference with three fresh workers per cell. All start with the same SSD files. One ignores the saved excerpt boundary, one restores it, and one uses a different session. Steps four and six are two points in the **same** synthetic build history. All ten same-session restores recovered the uninterrupted input IDs. No other-session worker got a token or boundary hit. Restoring the same input does not ensure the model produces the same answer.

| KV format | Positions read at 4 / 6 | Same output IDs as uninterrupted | Restored answer correct |
|---|---:|---:|---:|
| Native | 1,434 / 1,810 | 2/2 | 2/2 |
| 8-bit, group 64 | 1,434 / 1,810 | 2/2 | 2/2 |
| 4-bit, group 64 | 1,434 / 1,810 | 0/2 | 1/2 |
| 4-bit, group 64, aligned prefill | 1,024 / 1,536 | 2/2 | 1/2 |
| 4-bit, group 32 | 1,434 / 1,810 | 2/2 | 2/2 |

With native KV, ignoring the saved boundary changed the rendered inputs to 1,750 and 2,125 tokens. Restoring the original 2,529 and 2,905 tokens needed only 1,095 fresh positions each. Worker time to first token changed from 1.427 to 1.080 seconds and from 1.718 to 1.306 seconds. Model load is excluded. Input changes make this an operational comparison, not a controlled speedup on identical sequences.

One earlier aligned-parent trial missed the disk cache even after recovering its excerpt. Rounding a 1,561-position cursor to 1,536 overshot a 1,523-token shared prefix. The durable parent now excludes a 128-token volatile tail **before** snapping to the chunk boundary. At step four, the corrected path reuses 1,024 positions and reproduces the same **wrong** 15-token response. The unaligned restore hit the 32-token cap. This is why the replay checks input identity, generated IDs and task correctness separately. The initial failed cache probe is excluded from the post-fix table.

```sh
.venv/bin/python -m scripts.check_cold_window qwen4 --step 4
.venv/bin/python -m scripts.check_cold_window qwen4 --step 6 --kv-bits 8
.venv/bin/python -m scripts.check_cold_window qwen4 --step 4 --kv-bits 4 --kv-group 32
.venv/bin/python -m scripts.check_cold_window qwen4 --step 4 --kv-bits 4 --aligned --observe
```

Swap steps 4 and 6 to reproduce the other cuts. For the unaligned 4-bit group 64 control omit `--aligned`. Observation mode keeps the input, disk and session checks and reports model errors without hiding the unsuccessful rows.

### Returning to a changed tool result

With large logs, the last 128 tokens can lie far beyond the point where the next excerpt changes the prompt. A first SSD trial missed that fork. For a segmented cold write the service can now save the parent before the tool changes. Full attention allows a shorter view of an existing KV stack. The hybrid backend must visit that position during prefill to save its recurrent state too. If a template checkpoint already has priority it keeps its slot.

In [four 4B sessions](agent/trim_wakes4.csv) we supplied 14 logs, appended a fifteenth and retried that request. The model was unloaded after each turn. The first request shortened 11 old excerpts by 693 positions in total. All 12 answers matched the requested value and all 36 CPU counts matched. Every observed idle interval reported zero active MLX bytes. These times include queue and weight loading.

| Request | Input | SSD reuse | No SSD, first token (s) | SSD, first token (s) |
| --- | ---: | ---: | ---: | ---: |
| Cold | 2,903 | 0 | 2.596, 2.874 | 2.810, 2.832 |
| Append | 3,091 | 1,951 | 2.776, 2.774 | 1.403, 1.435 |
| Retry | 3,091 | 2,963 | 3.613, 2.760 | 0.477, 0.486 |

Session order was SSD, memory only, memory only, SSD. Two observations per arm on a shared machine give a functional check and a latency range. Initial cache creation costs time and writes sensitive activations to disk. The separate `check_layers` diagnostic compared the tool fork on the first four real 27B layers against a partition-matched cold reference. All 9 native, 13 eight-bit and 13 four-bit tensor and hidden-state comparisons matched. No 27B wake timing is inferred from that check.

```sh
python -m scripts.check_standby qwen4 --start-standby --keep-symbols --trim-excerpts
python -m scripts.check_standby qwen4 --start-standby --keep-symbols --trim-excerpts --ssd
python -m scripts.check_layers qwen27
```

### Two different points of change

Shortening an old excerpt can invalidate the checkpoint just before a newer tool result. On a text request without a reserved template, save both if the SSD quota and memory allow. We tested 14, 15, 16, 17, 18 and 19 synthetic build logs followed by a retry of 19. All requests used named excerpts, second-stage trimming and native KV. The two policies processed the same 23,183 input positions per sequence. At log 18 the earlier fork became useful.

| 4B strategy | SSD positions reused in turn order | New positions | MiB read | MiB written |
| --- | --- | ---: | ---: | ---: |
| One tool fork | 0 / 1,951 / 1,951 / 1,951 / 0 / 0 / 3,397 | 13,933 | 1,300.82 | 1,833.38 |
| Also save the earlier fork | 0 / 1,951 / 1,951 / 1,951 / 1,628 / 1,628 / 3,397 | 10,677 | 1,758.72 | 1,375.52 |

The second row saved 23.4% of the prefill work measured in positions. It read more and wrote fewer checkpoint bytes. The table counts file sizes per sequence. The operating system can serve reads from memory or delay writes.

* [One model load, alternating requests](agent/paired_forks4.csv). Each call reset the live KV, CPU index and cut history, and reopened that arm's private snapshot directory. Both orders ran, alternating the first arm by step and reversing it on the second lap. All 14 pairs had identical input and output IDs and all 28 answers were exact. Seven-request totals were **15.12 → 12.19 s** and **15.79 → 12.47 s**, a combined 20.2% saving, excluding setup. This isolates an SSD return with resident weights. A session with useful live KV behaves differently.
* [Reload weights at each turn](agent/growth_wakes4.csv). Six sessions used order A B B A A B, where A used the earlier single-fork package at `7c49b4d`. All 42 answers and 126 preflight counts matched. Active MLX allocation returned to zero between requests. Request totals including queue and reload were 16.73, 17.77, 15.56 s with A and 19.36, 23.58, 12.73 s with B. Two paired runs took longer with B. These trials do **not** establish a cold-wake time saving. The earlier 12-request trial above also used the single-fork policy.

```sh
python -m scripts.check_tool_forks qwen4
python -m scripts.check_standby qwen4 --start-standby --keep-symbols --trim-excerpts --growth --ssd
```

### Does a recovered branch still work after two more edits?

For [three synthetic 27B requests](agent/fork_layers27.csv) of 3,260, 3,465 and 3,542 positions, a retry restored 3,132 positions from a three-part chain. We continued from that live state, rewinding to 2,303 for the next log, then to 1,947 for an older excerpt change. Each rollback was compared with an independent disk read before computing the suffix. We checked every hidden position after each group and every valid attention and recurrent tensor against fresh forwards at the same partitions. Each group had three recurrent layers and one attention layer. The first eight layers also matched an unsliced reference.

| KV | Comparisons at both rewinds | After the three forwards | Matched fixed answers through EOS |
| --- | ---: | ---: | ---: |
| Native | 256 | 384 | 3/3 |
| 8-bit | 384 | 576 | 3/3 |
| 4-bit | 384 | 576 | 3/3 |

All 2,560 tensor comparisons passed. Packed formats include scale and bias tensors. Each format was checked against its own cold control, with no claim of equality across different precisions. This low-memory diagnostic traverses all 64 decoder layers four at a time. It rebuilds the chain separately for each group and scores one known answer to the same setting query at three history lengths. It measures neither full-service memory nor latency or general coding ability.

```sh
for bits in 16 8 4; do
  python -m scripts.check_fork_layers qwen27 --bits "$bits"
done
```

### Releasing weights without losing the endpoint

Six [native-KV 4B sessions](agent/standby4.csv) each made three local generations through an authenticated HTTP endpoint. The test configuration uses a one-second idle timer to force two unloads per session. The last two sessions also start with a CPU-only counter. All 18 replies matched the expected two project names. All 42 counts while idle agreed with generation. At the 12 unloads, the MLX active allocator dropped by 2,411.78–2,555.78 MiB, ending at zero. This measures MLX buffers, not system RAM or the Python process footprint.

The first four sessions alternate SSD on, off, off, on. Here are the two observations per condition, in seconds from queue entry to the first token. They include wake and service time, excluding the initial service launch and SSD namespace validation.

| First action after unloading | No SSD | SSD enabled | Positions restored |
|---|---:|---:|---:|
| Advance from step 3 to 4 | 2.442, 2.466 | 2.566, 1.675 | 1,434 / 2,529 |
| Repeat step 4 | 2.433, 2.435 | 1.136, 0.939 | 2,401 / 2,529 |

The exact retry was faster both times. The advancing request was slower once. This short series measures two operations on one synthetic log, with possible filesystem warming and other activity on the same Mac. The final cold-launch sessions exercise the CPU pre-check and on-demand model loading separately. They are excluded from the timing comparison. For commands see [verification](../docs/verification.md#cpu-计数与按需加载). Use `python -m benchmarks.memory_replay` to check all recorded rows without a model.

### Waiting until the next job fits

An unloaded worker can serve CPU counts while macOS still reports too little reclaimable memory for a new model. Check `/ready` before a generation. `/health` only confirms that the endpoint is alive. The worker refreshes the VM reading as it enters standby and keeps active swap backoff intact. The standby exercise reports any observed wait for admission after the weights were released as `recovery_s`.

With `--keep-symbols`, 22 text counts on Qwen3-4B and 24 counts on Qwen3.8-27B (including two image requests) matched the rendered reference in CPU-only standby. The ordinary control matched 14 and 16. Each group included one rejected overflow without a model load. In a separate 4B SSD check, three wakes answered the named field correctly, with nine matching counts. The second and third restored 1,411 and 2,378 of 2,506 positions.

A [full 27B wake check](agent/field_wakes27.csv) ran the local server and three real generations with named excerpts and native KV. It read the named setting correctly on all three requests and matched all nine preflight counts. The append restored 1,582 of 2,693 positions from two parts. The retry restored 2,565 of 2,693 from three. Both intervening unloads reported zero active MLX bytes. This run materialized text weights in groups of eight layers with an additional lab memory guard. A system warning and 3 MiB of machine-wide swap-out invalidate a latency comparison. Previous attempts that stopped during loading or lacked headroom supply no successful wake evidence. The command below exercises the same endpoint with the normal loader.

Three initial 27B attempts stopped early. Two encountered a temporary headroom refusal after releasing memory and one observed a 1 MiB increase in system-wide swap-outs. These do not count as completed wake cycles. During one unload the estimate rose from 12,146 to 14,586 MiB, still short of the 17,766 MiB floor.

```sh
python -m scripts.check_standby qwen27 --preflight-only --keep-symbols
python -m scripts.check_standby qwen4 --start-standby --keep-symbols --ssd
python -m scripts.check_standby qwen27 --start-standby --keep-symbols --ssd
```

### Giving an idle Mac its reserve back

`python -m scripts.check_reserve qwen4 --parked --yield-idle` runs the model and a loopback client. The probe lowers only the admission reader’s estimate to 1,023 MiB for a 1,024 MiB reserve. It allocates no pressure buffers. The real system watchdog remains enabled. In this trial the idle worker released 2,663.78 MiB of live MLX buffers in 1.302 seconds, ahead of its 60 s timeout. Live allocations fell to zero. This is an allocator reading, not process RSS.

The CPU counter stayed available. A generation failed admission without a load. On restored headroom, one new load produced the seventh correct answer from scratch. The three returns before unload all reused 1,561 of 1,562 input positions. The first request after unload reused zero. [Measurements](agent/yield_idle.csv)

The same check on **Qwen3.8-27B** returned 1,733/1,734 positions on each of three returns, then released 16,073.94 MiB of live buffers. The allocator reported 0 MiB after unload. All seven responses passed, including the last one from a cold start. The Mac reached pressure level 2 with zero new swap-out, so the recorded release interval is a functional observation only.

This came after two unsuccessful attempts. On the first, a test-only guard stopped the second load after a system-wide 348 MiB of swap-out. The first revision of the server guard then refused a wake with a transient warning after paging in the decoder. With a reserve, warnings during layer loading now return the worker to standby, while an isolated primer can still settle after all groups have loaded. A shortfall against the reserve plus request, a swap pause or a disconnected trigger can also end the wake. A fatal watchdog event still stops the service.

In a separate [loopback check](agent/wake_warning.csv) we injected a warning into the load callback after eight of 64 real decoder layers. The server returned 429 to the triggering request, cleared the 1,633.56 MiB of partial allocations and served matching CPU counts before and after. No model forward ran. Real VM pressure remained normal. No automatic retry.

```sh
python -m scripts.check_load qwen27 --wake-warning
python -m scripts.check_reserve qwen27 --parked --yield-idle
```

### Reusing CPU objects on wake

In a separate [4B comparison](agent/wake4.csv), the endpoint started without weights in all eight sessions. Session order was reuse, reuse, fresh, fresh, fresh, fresh, reuse, reuse. Sessions 2, 3, 6 and 7 enabled the same SSD policy. Each session used the same three turns as above. All 24 answers and 72 preflight counts matched. Every unload checked before the next turn ended at zero MLX active bytes.

| CPU assets on each wake | Median model startup | Median wait before generation | Queue to first token on SSD retry |
|---|---:|---:|---:|
| Reload tokenizer | 462.0 ms | 489.5 ms | 0.909, 0.873 s |
| Reuse tokenizer | 137.5 ms | 165.6 ms | 0.541, 0.549 s |

Startup is included in wait. Both timings cover 12 wakes per policy. The last column covers only two retries per policy, each restoring 2,401 of 2,529 input positions. The OS may still have file pages cached. No model was resident between turns. These measurements exclude service launch and do not measure steady decode. Pass `--reload-tokenizer` to the standalone `scripts.check_standby` test with `--start-standby` to reproduce the fresh control.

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

### Which prefill changes matter on the hybrid model?

We repeated eight valid, indented edit actions across all 64 layers of the
4-bit Qwen3.8-27B checkpoint at native KV precision. Each arm starts empty
with the same prompt and candidate IDs. The first arm processes chunks of
512 followed by 127 rows before the last input token. The second splits
those 127 into 116 and 11 as a late edit checkpoint might. The third reduces
the large chunks to 256, as under memory pressure. The final input and each
following candidate token are evaluated individually.

The normalized hidden vectors changed in **both alternative partitions on
all eight examples**. All 404 greedy choices including stops matched the
indented candidate in each arm. Four alternate replacements without leading
spaces disagreed at token 16 on all three paths. Later positions on those
alternatives use a forced prefix, so they do not establish what the model
would generate. [All 36 observations](agent/shapes27.csv) include an
eight-layer forward control. This is a limited text diagnostic with fresh
state, no MTP and no serving latency claim. The [4B counterexample](serving.md#same-prompt-different-patch)
is a reason to verify on the target model.

```sh
python -m scripts.check_streamed qwen27 --shapes --cases edit-1 edit-2 edit-3 edit-4
python -m scripts.check_streamed qwen27 --shapes --indent --cases edit-1 edit-2 edit-3 edit-4
python -m scripts.check_streamed qwen27 --shapes --indent --cases edit-5 edit-6 edit-7 edit-8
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
