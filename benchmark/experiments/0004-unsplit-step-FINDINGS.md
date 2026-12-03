# 0004: un-split step FINDINGS

Spec: `0004-unsplit-step-SPEC.md`. Runners: `0004-arm-e.sh` (session 1) and
`0004-session2.sh` (session 2), both box-resident (OPS-AGENT THE RULE 5). Trace reader:
`0004-noop-anatomy.py`; census and U reads via `vllm-pp-trace-analyze`. Session 5 adds
`0004-session5.sh` and `0004-session5-analyze.py`; sessions 3 and 4 added
`0004-session3.sh`, `0004-session4.sh` and `0004-session4-analyze.py`.

## CAMPAIGN CLOSURE MEMO (2026-12-03, written after session 5)

SPEC 1 found that one 7-stream decode cycle costs four dispatched calls at PP=4, and two of
them carry no tokens. Session 1 measured the empty call at 5.15 ms of host time inside a
42-45 ms cycle, which made the empty slots look like a quarter of the wall. Five sessions
later the campaign closes with that prize shown to be smaller than the cycle it sits in, and
with the one term SPEC 1 could not close, the concurrency term, measured at last.

### Per-arm ledger

| arm | change | measured | verdict |
|---|---|---|---|
| A | `--async-scheduling-depth 3`, launch flag only | census unmoved (no-op share 0.500, 35 tok/cycle); the prefill columns cleared +3% and the decode cycle went 42.96 to 45.22 ms | FAIL, and it failed exactly as the phase-latch model predicted. Depth is a prefill/decode trade, not a cadence fix. Session 2 5. |
| B | `--max-num-seqs 12` plus the `55` lattice entry, two edited lines of the launcher config | shipped shape unmoved (preempts 0, TTFT +0.11%, share 0.500, needles 9/9); cost pool -0.335% and boot +4 s; at C11 eleven requests stay resident with 0 preempts, and the no-op share goes 0.500 to 0.021 | PASS on counts. Arm B never was a cadence lever: it opens the concurrency regime the shipped config cannot enter, where the same cycle carries 52.5 tokens instead of 33.4. Session 5. |
| C | decode-phase fence, 26 lines behind `VLLM_PP_PHASE_ALIGN` | the mechanism delivered what it claimed (share 0.750, one 35-row class, `U(35)` = 122.07 counted, 20.6 GB less per cycle) and the wall rose to 46.05-47.84 ms | CLOSED. Fewer, bigger calls lose: the two real calls per cycle are where the four cards overlap. Session 3 6. |
| D | skip the 1 ms sleep when a batch is in flight, 1 line | dispatch rate 93.1 calls/s against 92.94 unpatched, share still 0.500, and 1.8% worse on the one content-matched control | DEAD twice over: the `h=0` branch of its own prediction, and C is closed so nothing needs it. Session 4 4. |
| E | union probe with the profiler off, env gate only | the probe costs 0.2% of the plateau; the torch profiler reads 46.72 ms per cycle inside its own window against 43.04 ms on the same boot by counter, and its export stall takes 7.5% of win avg | Probe acquitted, profiler convicted. 0002's -5.5% was the profiler sitting on the measurement. Session 2 4. |

### What changed in understanding

1. The phase freeze is not a bug to defrost, it is the overlap. `pp_size` calls must separate two
   decodes of one request, so a 7-stream cycle has four slots and only two of them hold work.
   Arm C filled the slots and the wall got worse; D showed the empty slot has 0.07 ms of host
   work in it and the pipeline absorbs a 1 ms yield anyway. The second real call per cycle is the
   machine's spare capacity, and only more streams can spend it.
2. The U curve is measured, not guessed. `U(5)` 40.27-41.37, `U(10)` 57.84, `U(25)` 110.40,
   `U(35)` 122.07, against 48.1, 91.7, 199.3 and 253.7 for uniform routing: ratios 0.86, 0.63,
   0.55, 0.481. Expert-affinity batching is therefore a real byte lever and a dead wall lever,
   because the largest cut it offers at C7 (20.6 GB per cycle) was taken and the wall rose.
3. A single n7 draw resolves nothing below about 7%. Four shipped boots of one tree in one night
   spanned 20.74% of ms per emitted token and 19.49% of sust agg, against 0.49% of TTFT, because
   tokens per cycle follow the acceptance the salt drew (correlation -0.819). Rate columns that
   mix content and machine are unusable at one draw; counts (residents, preempts, share, pool,
   boot seconds) are usable at one draw, which is why session 5 judged on counts.
4. Concurrency was the missing term, and it is a capacity decision. At eleven residents the cycle
   wall stays in the C7 band (44.77 ms against 42.23-45.34) while all four calls carry work, so
   the aggregate decode rises from 33.4 to 52.5 tokens per cycle. Nothing about the cadence had
   to change to get it: the shipped `--max-num-seqs 8` was the ceiling.

### Remaining levers, ranked

1. int8 dense lane (THEORY gap 1). It is the only lever left that attacks bytes rather than
   cadence, and it attacks the part of the read that is paid twice per emitted batch: 9.668 GB
   shared per real call plus 12.81 GB per stream, against a counted `B` of 71.85 GB per split
   cycle and 51.28 GB per merged cycle. Session 3's byte table is the prior, and 0002 read the
   in-situ dense rate at 855 GB/s per card under the 200 W contract.
2. Concurrency, using arm B as the door. The cost is 0.335% of the pool and 4 s of boot; the
   benefit is the second half of every cycle. It needs a product decision about streams per
   replica and a re-anchor of the C7/C11 acceptance bands before any timing claim.
3. Protocol work: an N-draw band re-anchor. Session 4 6 names the cheapest fix, the same salt on
   control and arm on separate boots, plus a fourth and fifth control whenever an arm lands
   inside 5%. Until that exists, no 2% effect is measurable on this box at this shape.
4. Upstream notes, not arms. `--async-scheduling-depth 3` bought +3% on prefill columns while it
   cost 5% of the decode plateau, which is a prefill-latency trade someone upstream may want for
   a different workload; and the CUPTI inflation (+8.6% on the cycle wall inside its own window,
   plus an export stall) belongs in the `inference-optimisation` skill's methodology notes, since
   it changed the conclusion of 0002.

### Numbers of record after the campaign

Decode cadence at C7, cross-night: 42.23-45.34 ms per cycle, 30.4-35.0 tok/cycle, no-op share
0.500, 93 calls/s, 46-47 forwards/s. Decode cadence at C11: 44.77 ms per cycle, 52.5 tok/cycle,
no-op share 0.021, 87.5 forwards/s. Config: pool 5,340,298 tokens shipped and 5,322,388 at
`max_num_seqs` 12 with the 55 entry, boot 185-190 s either way, block 3232 and the groups line
`kv cache group sizes (3232, 3232, 3232, 3232, 8, 3232)` unchanged by both edits (R5 answered).


## Session 1 (2026-12-03): R1 offline anatomy + arm E on the box

Box `qwen38-fn`, container `inference`. Campaign ran 14:25:03 to 14:52:32 UTC,
1649 s, exit 0, production restored. Boot order and provenance:

| boot | time | tree | unit env | probe ACTIVE | `/start_profile` route | pool tokens | deploy s |
|---|---|---|---|---:|---:|---:|---:|
| preflight | 12:27:46 | `bb199515da` | (empty) | 0 | 0 | 5,340,298 | (before session) |
| candidate | 14:25:12 | `eb63822b56` | `VLLM_MOE_UNION_PROBE=1` | 1 | 0 | 5,337,313 | 189 |
| restore | 14:34:19 | `bb199515da` | (empty) | 0 | 0 | 5,340,298 | 192 |
| control2 | 14:43:34 | `bb199515da` | (empty) | 0 | 0 | 5,340,298 | 192 |

Every boot read `max_num_batched_tokens': 9728`, `Setting attention block size to
3232`, `kv cache group sizes (3232, 3232, 3232, 3232, 8, 3232)`,
`speculative_config=SpeculativeConfig(method='mtp'`, `error_lines=0`,
`traceback_lines=0`, `health_http=200`. The banner stays
`v0.35.0rc1.dev95+gbb199515d` on all four because `_version.py` only moves on a
wheel install, so provenance comes from the deploy log and `state/last_good`.

The candidate boot is the arm E condition from SPEC 2: probe on, profiler off.
`profiler_config_present=0` and `profile_route_lines=0` on that boot, which is the
proof that no CUPTI window was armed.

R7 (the container-tree line offset) closed with a read-only git check in the served
tree, run after the campaign. `git diff bb199515da --
vllm/v1/core/sched/scheduler.py` is 0 lines, `git status --porcelain` for that file
and for `async_scheduler.py` is empty, and the file is 4127 lines with the cadence
gate at `vllm/v1/core/sched/scheduler.py:827`. That is the same numbering as the
`wt-rebase-1202` worktree. So the `scheduler.py:635-640` citation in 0002 FINDINGS
is a stale line number for an older file version, not a difference between the
container build and the worktree. SPEC 1.4 and any later citation must read
`:827-831`. The arm E runner has no R7 step, so a later night adds it to the
preflight if the offset matters again.

## 1. No-op anatomy (CUPTI caveat: these traces were profiler-on)

This is recon R1 and the arm D step 0 read. Input: the four n7-window worker traces
from 0002 campaign b2 (salt 167201, `traces-new-n7.txt`, 45 iterations per rank).
Reader: `0004-noop-anatomy.py`. Same four ranks, 88 zero-token calls and 88
token-bearing calls. Numbers below are worker-process host time with the torch
profiler on. The engine-core process is absent from the capture
(`ignore_frontend`), so engine serialize, the RPC dispatch, and the
`time.sleep(0.001)` of `vllm/v1/engine/core.py:1943-1944` have no spans. They are
the wall that no worker event covers.

### 1.1 The headline correction

SPEC 1.4 and 0002 FINDINGS 2 describe the no-op call as carrying 5.15 ms of host
span. The annotation does not say that. It says 0.070 ms.

| call class | calls | span p50 | span mean | span p90 | span max | span sum |
|---|---:|---:|---:|---:|---:|---:|
| no-op (`generation_0(0)`) | 88 | 0.060 ms | 0.070 ms | 0.102 ms | 0.155 ms | 6.14 ms |
| token-bearing | 88 | 4.793 ms | 4.805 ms | 5.156 ms | 7.881 ms | 422.88 ms |

5.15 is the token-bearing call span on rank 0, not the no-op. Read rank 0 alone, the
real-call span means are 5.146 ms in the n7 window and 5.081 ms in the c1cal null.
0002 open Q6 reports "5.15 n7, 5.08 c1cal". Those are the same two numbers, and they
belong to the calls that carry tokens. The no-op is one hundred times cheaper than
the figure the arm D design used. Consequences are in section 3.

### 1.2 Inside the no-op span, per rank (ms/call)

`span` is the `annotate_profile` window on `model_runner.execute_model`
(`vllm/v1/worker/gpu_worker.py:1526-1566`), so it covers `draft_tokens_handler
.begin_step`, `update_pp_decode_requests` (ring pop plus `postprocess_sampled` of
the decode `pp_size` steps earlier), `finish/free/add/update_requests`,
`block_tables.apply_staged_writes`, and the zero-token early return at
`vllm/v1/worker/gpu/model_runner.py:1891-1896`. Child intervals are unioned per
category, so a nested `aten::to` does not count twice.

| rank | calls | span | comms | launch | op | no recorded child | kernels started | GPU ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| r0 | 22 | 0.0609 | 0.0000 | 0.0000 | 0.0059 | 0.0550 | 2.05 | 0.0130 |
| r1 | 22 | 0.0797 | 0.0000 | 0.0041 | 0.0098 | 0.0661 | 0.59 | 0.0042 |
| r2 | 22 | 0.0611 | 0.0000 | 0.0000 | 0.0078 | 0.0533 | 0.32 | 0.0038 |
| r3 | 22 | 0.0774 | 0.0000 | 0.0096 | 0.0079 | 0.0623 | 2.09 | 0.0217 |

Box total: 6.140 ms of no-op host time across 88 calls, 0.0106 ms/call of recorded
child events (15%), 0.0592 ms/call of python and C++ that produced no event. For
scale, the same window holds 422.88 ms of token-bearing host span. The no-op is
1.43% of the worker host time in the window.

The kernels and GPU ms columns are the previous call's queued device work, not the
no-op's. The host thread runs ahead of the device, so a real forward's kernels start
under a later empty span: 111 kernels and 0.939 ms of device time fall inside the 88
no-op spans, and the named ones are `topkGating`, `moe_align_block_size`,
`cutlass_80_tensorop`, `_qsa_sparse_paged_gqa_splitk` and friends. The empty return
itself launches nothing: the sum is 0.0217 ms/call at worst, spread over 0.3 to 2.1
kernels that belong to the prior forward.

Named children, all ranks:

| ms/call | n/call | kind | event |
|---:|---:|---|---|
| 0.00786 | 1.00 | op | `aten::slice` |
| 0.00240 | 0.02 | launch | `cudaEventSynchronize` |
| 0.00127 | 1.00 | op | `aten::as_strided` |
| 0.00091 | 0.30 | launch | `cudaEventQuery` |
| 0.00011 | 0.24 | launch | `cudaThreadExchangeStreamCaptureMode` |

The visible work of a no-op call is two tensor views. There is no broadcast, no
ring receive, and no block-table write recorded inside the span. `postprocess_sampled`
either found nothing pending (the ring entry for that slot is `None`) or ran
without a recorded child. `pp_utils.py:78-88` reserves the slot, and the pop
happens in `sample_tokens`, which is a separate RPC outside this annotation.

### 1.3 What the no-op costs on the wall

The empty call does not cost host time. It costs the slot around it. `pre` is the
previous span end to this span start.

| rank | pre wall/call | comms (open sends) | launch | op | own work (launch+op) | unrecorded |
|---|---:|---:|---:|---:|---:|---:|
| r0 | 13.433 | 13.3052 | 0.3252 | 0.0595 | 0.3848 | 0.116 |
| r1 | 9.447 | 9.3026 | 0.1810 | 0.0685 | 0.2495 | 0.131 |
| r2 | 6.848 | 6.7230 | 0.1740 | 0.0633 | 0.2373 | 0.113 |
| r3 | 6.078 | 0.2849 | 2.4160 | 0.9036 | 3.3196 | 3.177 |

Read the comms column as a wait, not as work. kineto keeps the non-blocking PP
output send open across later calls, and on r1 and r2 a single `gloo:send` record
ran 3124 ms and 5807 ms, longer than the 438 ms window. Those records overlap the
cadence instead of filling it. Own work is 0.24 to 0.38 ms/call on r0 to r2. Rank 3
is the exception at 3.32 ms/call, because the sampled-token broadcast, the draft
head, and `lm_head` postprocess run on the last stage between calls.

### 1.4 Cycle ledger, ms per cycle (4.00 calls, of which 2.0 are no-ops)

| rank | wall | execute_model host | no-op host | no-op % of wall | real host | wait |
|---|---:|---:|---:|---:|---:|---:|
| r0 | 39.80 | 10.430 | 0.1219 | 0.31% | 10.292 | 73.8% |
| r1 | 39.18 | 9.846 | 0.1594 | 0.41% | 9.674 | 74.9% |
| r2 | 38.65 | 9.079 | 0.1222 | 0.32% | 8.941 | 76.5% |
| r3 | 38.02 | 9.708 | 0.1547 | 0.41% | 9.536 | 74.5% |

`0002-n7-diagnostic-analyze.py` puts the same window at 42.98 ms per cycle because
it clips to the cross-rank window. Both readings stand. The share that matters is
the same either way: 0.3 to 0.4% of the cycle wall.

The c1cal null window agrees from the other side (132 no-op calls, 44 real): no-op
span mean 0.053 ms against a real-call mean 4.856 ms, and 6.6 no-ops per cycle
cost 0.31 to 0.45 ms/cycle of host time.

### 1.5 Sleep count

The `time.sleep(0.001)` at `core.py:1943-1944` runs in the engine-core process, so
it is not in these traces. Its only possible shadow is the inter-call gap: a sleep
quantum would pile the gap's fractional millisecond against 0. It does not. 27 of
84 no-op call-to-call intervals land within 0.15 ms of a whole millisecond, against
the 30% that a flat distribution gives, and the fractional parts spread across the
whole millisecond (0.1 ms buckets: 7, 13, 3, 11, 10, 9, 12, 5, 7, 7 of 84). Rank 0
is the clean read on the slot a no-op occupies: its call-to-call interval after a
no-op is p50 1.460 ms, and 19 of 21 fall in the 1 to 2 ms bin. One dispatch, about
1.5 ms, on the rank that the engine talks to first. Ranks 1 and 2 show p50 6.1 and
7.8 ms, which is their pipeline position, not their cost.

These traces cannot count the sleeps. See section 2.4 for why the two counters that
exist on a live box cannot either, and for the one-line change that would.

## 2. Arm E rows

Three n7 draws, one per boot, `--ctx 1000000 --fills 67 --concurrency 7
--decode 1024`, one timing draw per boot, no profiler window anywhere.

| cell | salt | boot | probe | CUPTI | sust agg | win avg | in tok/s | TTFT mean | acc len | match | preempt | bg | pool tokens |
|---|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E | 167301 | candidate | yes | no | 802.0 | 42.08 | 14,740 | 263.4 | 4.64 | 94% | 0 | 0 | 5,337,313 |
| control 1 | 167302 | restore | no | no | 802.7 | 43.10 | 14,355 | 263.9 | 3.60 | 95% | 0 | 0 | 5,340,298 |
| control 2 | 167303 | control2 | no | no | 880.7 | 43.47 | 14,597 | 264.8 | 4.41 | 92% | 0 | 0 | 5,340,298 |

`bg` is the draft and generation counters before and after the cell, 0 on all six
reads, so no foreign traffic entered any cell. The two controls ran on separate
boots on purpose: seeds `salt..salt+6` share 6 of 7 prompts between 167302 and
167303, `--enable-prefix-caching` is on in the launcher, and 0002 control 167118
shows what a same-boot repeat draw does.

### 2.1 Void check, run first

Control pair on `sust agg`: 802.7 against 880.7. Drift 9.71%.

The gate is 2%. Session 1 is void for timing under the day-validity rule of
SPEC 3. The census, boot-log, probe, and pool reads above stand.

Two independent gates in SPEC 3 also fail on these rows, and they name the cause.
`match` must be 100% and reads 92 to 95%. `acc` must be at least 4.6 and reads
3.60 and 4.41 on the two controls. The acceptance of the draws collapsed, which is
a content and shape effect, not a machine effect.

The estimator is the problem, and the shape is the reason. `sust agg` is the mean
of the three fastest 0.5 s samples of `vllm:generation_tokens_total`. At
`--decode 1024` the all-decoding plateau is 8 to 15 s wide, so the three samples
land wherever each run happened to drain. The cell log prints the plateau as
`now N tok/s agg` once per 30 s, and it reads `0 tok/s` for the first 4.5 minutes
of every one of the three cells:

| cell | plateau where rate > 1 tok/s | samples in plateau | `sust agg` (3 samples) | mean of the 10 fastest |
|---|---:|---:|---:|---:|
| E 167301 | 8 s | 16 | 802.0 | 773.6 |
| control 167302 | 15 s | 30 | 802.7 | 775.0 |
| control 167303 | 9 s | 18 | 880.7 | 838.3 |

The 0002 pair that produced the -5.5% figure used `--decode 4096` and held 175 and
177 samples above 1 tok/s over 117 and 130 s of plateau, about ten times longer. Arm E is meant to explain that figure,
so it must run at the shape that produced it.

### 2.2 The stable columns, as a secondary read

| column | control drift | E vs control median |
|---|---:|---:|
| TTFT mean | 0.34% | -0.35% |
| win avg tok/s/req | 0.86% | -2.80% |
| wall s | 1.68% | -1.79% (E finished sooner) |
| in tok/s | 1.68% | +1.83% |
| sust agg tok/s | 9.71% | -4.72% |
| acc len | 22.28% | +15.89% |

Four of the five rate and time columns keep the pair inside 2%, and E sits within
3% of the control median on all four. This is the shape of a cheap probe. It is
not a verdict, because the pre-registered column failed its own pair.

Day drift cross-check. E's in-rate is 14,740 tok/s, inside the day's band at this
shape (167111 14,079, 167107 14,910, 167108 16,926), so prefill capacity did not
move. What did move is the decode content. The three same-shape shipped draws from
earlier today read `match` 100% and `acc` 4.80 to 4.88 (0002 FINDINGS 5). All three
session-1 draws, E included, read `match` 92 to 95% and `acc` 3.60 to 4.64, against
the 4.97 that 0002 recorded twice on this tree at dec 4096. The acceptance shift is
larger than the effect arm E sets out to measure, and it is the reason the
pre-registered `sust agg` column cannot carry the verdict today. The 880 to 935
band of record is not met by any shipped draw at dec 1024 today, which is the same
complaint 0002 open Q4 raises. Do not read E against that band.

### 2.3 The probe ran and worked on a profiler-free boot

176 accepted drains and 0 rejected during the E cell, 44 per rank on all four
ranks, and rank 0 reached `step=1408`. The drain counter advances in `on_step` at
`model_runner.py:2221`, which sits after the zero-token return at `:1891`, so one
step is one token-bearing forward, not one engine call. Read against the cell
timeline that gives: 476 forwards at `rows=9728` over 14:28:56 to 14:32:44 (the
chunked prefill of 4.64 M prompt tokens, 2.1 chunks/s), 6 at `rows=3237` (a 3232
chunk plus one 5-row decode), and 25 per rank at `rows=5` from 14:33:50 to
14:33:58, at 96 forwards/s. That last window is the full-decode plateau, and the
pool sampler agrees on its extent: 457 frontend iterations in the 5.02 s sample,
91/s, with 7 streams resident and pool usage 0.8998.

The `rows=5` value is the finding. 0002 recorded `rows=10` on every accepted drain
of its n7 window, and no drain in three boots ever reported 25. On the E boot the
drain lands on forwards that carry one request (5 rows = 1 request times the 1+4
MTP query length), which means the 7 streams sat in more than two phase classes on
this boot, one of them holding a single request. Two readings follow, and neither
is a census.

1. The phase distribution is boot-to-boot variable, which is what SPEC 1.2 predicts
   (phases are seeded by prefill-completion timing) and what it rules out (a stable
   scheduler split of one 7-stream batch). Arm C's census gate must therefore be
   read on the same boot as its timing draw, not inherited from 0002.
2. The drain period cannot be trusted to sample all classes. A 32-forward period on
   a 2-real-forward cycle hits one parity forever, so 0002 open Q2 stays open, and
   the fix named there (an odd drain period, or both parities) is still the way to
   close it.

`U` per layer from the `rows=5` drains is mean 38.3, p50 40.0. 0002 measured 32.95
boot-wide and 26.07 in its c1cal window for the same class, so 38 to 40 is inside
that content spread and not a probe fault.

Probe memory cost: 2,985 tokens, 0.056% of the pool (5,337,313 against 5,340,298).
Boot time is unchanged (189 s against 192 s).

### 2.4 R2: the no-op cadence is not a CUPTI artifact, and it is not yet pinned

R2 asked whether the empty call exists without the profiler. The pool sampler
recorded `vllm:iteration_tokens_total_count` and `_sum` every 5 s, so the plateau
gives a call rate with no CUPTI anywhere near it. Take the 5 s sample with the
highest generation rate in each cell, where prompt tokens were flat and all seven
streams were resident.

| cell | calls in sample | calls/s | gen tok/s | gen per call | cycle wall if the 0002 cycle holds |
|---|---:|---:|---:|---:|---:|
| E 167301 | 457 | 91.0 | 715.8 | 7.86 | 43.9 ms |
| control 167302 | 400 | 79.5 | 751.8 | 9.46 | 50.3 ms |
| control 167303 | 391 | 77.8 | 837.5 | 10.76 | 51.4 ms |

Two things follow. First, the engine made about 80 to 91 calls per second while
emitting only about 750 to 840 tokens per second at 7 streams. If every call carried
a forward, generation per call would sit at the 5-row times stream count scale, not
below 11. So a large share of calls carry no work on a profiler-free boot. R2 reads
yes, directionally.

Second, the exact calls-per-cycle number is not pinned, and this session cannot pin
it. `acc len` is a whole-cell number diluted by the drafts that prefill steps emit
(0002 records that trap), so dividing the generation rate by it to get cycles per
second is biased, and the three cells land on 2.7, 2.9, and 4.1 calls per cycle. The
0002 CUPTI census (4.00 calls per cycle, 42.98 ms) matches the E row, and the two
shipped rows are too coarse to contradict it.

The reason neither live counter settles it exactly is worth keeping. The probe's
`on_step` runs at `model_runner.py:2221`, which is after the zero-token return at
`:1891`, so the probe step counter counts token-bearing forwards only. The frontend
histogram is built from `IterationStats`, and `async_llm.py:911` creates that object
only when the step delivered outputs. Both instruments see one class of call. One
line settles R2 for good: count calls at the `should_schedule()` site
(`scheduler.py:1856-1861`), or move `on_step` above the early return. Then calls
minus forwards is the no-op count, on any boot, with no profiler.

## 3. Session 1 verdicts

1. Arm E, the question it was built for: not answered. The -5.5% of 0002 stays
   unattributed. The probe is not indicted (four stable columns put it inside 3%,
   and the boot is 189 s with 0.056% pool), but the pre-registered timing gate
   failed at 9.71% control drift, so no subtraction factor is licensed yet.
2. Census, boot-log, probe, pool, and build reads: valid.
3. Arm D premise: false as written, and re-scoped by this read. SPEC 2 arm D
   predicts the no-op falls from e = 5.15 ms to 2.0 to 3.5 ms and buys
   `2 * (5.15 - e) * h` per cycle. Split the quantity, because the two patches
   target different halves:
   * D2, the worker fast path, can only touch the 0.070 ms the worker spends inside
     `execute_model`. Ceiling 2 × 0.070 = 0.14 ms per 43 ms cycle, 0.3%, against a
     +3% acceptance gate. D2 is dead, and the ring-reserve constraint at
     `pp_utils.py:78-88` says why: the call cannot be skipped, and it is already
     two tensor views.
   * D1, skipping the `sleep(0.001)`, targets the cadence slot, which the worker
     traces bound at about 1.46 ms per no-op call on rank 0 (section 1.5). If that
     whole slot serialized, 2 × 1.46 = 2.9 ms per cycle would be 6.8%, which clears
     the gate. It is not measured, because the slot lives in the engine-core process
     and no counter there distinguishes a no-op call from a real one today.
   So arm D reduces to D1 behind a one-line instrument, and the h question of 0002
   open Q6 is still open, but the number to chase is 1.46 ms, not 5.15 ms.
4. The 5.15 ms figure is now known to be the token-bearing call span. SPEC 1.4 and
   0002 open Q6 both need that correction. The remaining real question about the
   no-op call is how much cadence slot it occupies, which is an engine-side
   question with no instrument yet.

## 4. Next session

Night 2 is arm E re-drawn at `--decode 4096`, stacked with arm A, five
boots, and the shipped control pair shared between the two arms:

1. Boot 1, shipped: control draw at dec 4096.
2. Boot 2, `eb63822b56` with the `VLLM_MOE_UNION_PROBE=1` drop-in only: arm E
   candidate draw at dec 4096. This is the row that answers the -5.5%.
3. Boot 3, shipped: second control draw.
4. Boot 4, shipped plus `--async-scheduling-depth 3`: arm A census and timing. The
   deliverable of arm A is the census (SPEC 2 arm A: does the 25/10 split move),
   which needs a profiled window and is not affected by the arm E timing gate.
5. Boot 5, shipped: arm A control draw.

Deploys are 190 s and cells about 350 s at this shape, so the night is near 60
minutes and fits the 2 h budget.

Carry these changes into the runner before firing:

1. Keep `--decode 4096` for every timing draw. Use dec 1024 only for a shape you
   intend to read through `win avg`, never through `sust agg`.
2. Add the no-op counter of section 2.4 to the probe tree. Without it the census
   question and the R2 question cannot be closed on a profiler-free boot.
3. Keep each control on its own boot. The 6-of-7 shared seed window is a trap that
   a boot clears and a `--cooldown` does not.
4. Read `acc len` on these rows before trusting any rate. The three draws read
   4.64, 3.60, and 4.41 at the same shape and the same prompt family, and 0002
   read 4.97 twice on that tree. Acceptance is the largest single swing factor in
   `sust agg`, so the next night also runs `accept_window.py` on each boot.
5. Arm C stays on the plan, and it is the arm with the largest predicted effect
   (SPEC 2 arm C: 41.4 to 44.2 GB per cycle against 66.9 GB today). Arm D comes
   after arm C, scoped to the engine slot, and is not a standalone candidate.

## 5. Artifacts

Box, `/home/vllm/stacks/qwen38-fn/`: `logs/arm-e/` (`STATUS.log` to `DONE` and
`EXIT 0`, `pre.txt`, `deploy.log`, `deploy-restore.log`, `deploy-control2.log`,
`boot-{preflight,candidate,restore,control2}.txt`, `n7-{167301,167302,167303}.log`,
`cell-*.json`, `pool-*.csv` with the 5 s engine counters,
`drains-167301.log`, `arm-e.tgz`), plus `logs/arm-e-driver-2.log` with `.pid` and
`.rc`. Script: `benchmark-run/0004-arm-e.sh`, modes `--selftest` (read-only boot
check) and `--cellstub` (exercises the cell path with no endpoint contact).

Local, `logs/smoke-container/`: `arm-e/` (all of the box campaign directory) and
`arm-e-analysis/r1-{n7,c1cal}-window.txt` (the full R1 output). Scripts:
`benchmark/experiments/0004-arm-e.sh`, `benchmark/experiments/0004-noop-anatomy.py`.

Not collected: traces from the E boot, because arm E forbids the profiler, so the
n7 census for boot 14:25:12 comes from the probe drains only. The `arm-e.tgz`
on the box is the same content as the local directory.

## Session 2 (2026-12-03): call counter validated, arm E' attribution, arm A depth 3

Runner: `0004-session2.sh` (box-resident, OPS-AGENT THE RULE 5). Campaign 15:38:19 to
16:40:05 UTC, 3706 s, exit 0, production restored. Five boots, one n7 timing draw each,
`--ctx 1000000 --fills 67 --concurrency 7 --decode 4096`, plus `accept_window.py`
after every cell.

### 0. Arm trees and provenance

Both lab trees are one commit, `[Core][Metrics] Count dispatched engine steps that carry
no tokens`: 27 added lines over `vllm/v1/core/sched/scheduler.py` (12, of which 6 are the
idle-step gate it restructures), `vllm/v1/metrics/stats.py` (3) and
`vllm/v1/metrics/loggers.py` (12), with 60 lines of test in
`tests/v1/core/test_async_scheduler.py`. It counts an empty step where `schedule()` either
parks it (idle-step gate) or hands it to the workers, and publishes the delta as
`vllm:zero_token_steps_total` on the same `EngineCoreOutputs` ride as the preemption
counter. Counting is unconditional; there is no env gate and no per-call log line.

| tree | commit | tree hash | base | used by |
|---|---|---|---|---|
| `unsplit-lab` | `55caef5ca1239c1db87d42cf2cf589ac7f2900f1` | `2245512fb58d04b6872d1a8eddb1ae04ddd5a1e4` | `bb199515da` | B3, arm A |
| `unsplit-probe-lab` | `b879aacebe4cd4ecf01aedbef1db2bea0ba25e1b` | `ecd55ff7ce12fa68ca5631d66055952a325d708f` | `eb63822b56` (probe) | B4, arm E' |

CPU checks before the box: both new tests pass on each tree, the whole
`tests/v1/core/test_async_scheduler.py` suite is 52 passed on the stacked tree, ruff check
and format clean, and `tests/v1/metrics/test_engine_logger_apis.py` fails its 3 tests
identically on `bb199515da` (pre-existing, unrelated). Bundles
`/tmp/0004-unsplit-lab.bundle` and `/tmp/0004-unsplit-probe-lab.bundle` were fetched into
the served repo as branches `unsplit-lab` and `unsplit-probe-lab`; those two refs are still
in `~/stacks/qwen38-fn/vllm` after the session.

| boot | role | tree | unit env | launcher | probe | CUPTI | pool tokens | deploy s |
|---|---|---|---|---|---:|---:|---:|---:|
| B1 | control | `bb199515da` | - | shipped | no | no | 5,340,298 | 188 |
| B2 | control | `bb199515da` | - | shipped | no | no | 5,340,298 | 193 |
| B3 | arm A | `55caef5ca1` | - | `--async-scheduling-depth 3` | no | no | 5,340,298 | 188 |
| B4 | arm E' | `b879aacebe` | `VLLM_MOE_UNION_PROBE=1 PROF=1 PROF_DIR=...` | shipped | yes | one window | 5,337,313 | 188 |
| restore | shipped | `bb199515da` | - | shipped | no | no | 5,340,298 | 188 |
| B5 | control | `bb199515da` | - | shipped | no | no | 5,340,298 | 189 |

Every boot read `max_num_batched_tokens': 9728`, `Setting attention block size to 3232`,
`kv cache group sizes (3232, 3232, 3232, 3232, 8, 3232)`,
`speculative_config=SpeculativeConfig(method='mtp'`, `error_lines=0`, `health_http=200`,
banner `v0.35.0rc1.dev95+gbb199515d`. Per-boot gates: `zero_token_metric_lines` was 1 on
B3 and B4 and 0 on the three shipped boots, `depth_seen=3` only on B3 (also in MainPID
argv), `probe_active_lines=1` and `profile_route_lines=1` only on B4. The restore and B5
boots read probe lines 0, counter lines 0, profile route 0, launcher line clean, drop-in
directory gone.

### 1. Session validity (the B1/B2 gate, run first)

Valid. Three shipped controls on three boots:

| column | B1 | B2 | B5 | spread |
|---|---:|---:|---:|---:|
| win avg tok/s/req | 62.0 | 61.9 | 62.2 | 0.48% |
| sust agg tok/s | 871 | 871 | 874 | 0.34% |
| in tok/s | 13,322 | 13,294 | 13,347 | 0.40% |
| TTFT mean s | 264.0 | 264.7 | 263.5 | 0.45% |
| plateau gen tok/s | 814.5 | 814.8 | 819.4 | 0.60% |
| plateau cycle ms | 42.99 | 42.96 | 42.73 | 0.61% |

Pair drift as the script scores it: win avg 0.16%, in-rate 0.21%. The script printed
in_drift 0.00% because its awk read `13,322` as a string; the separator bug is fixed in
`0004-session2.sh` and covered by the `--cellstub` rows. The verdict does not change.

`--decode 4096` also restored the two content gates that failed at dec 1024: `match` is 100
and `acc len` 4.96 to 4.97 on all five cells, and `accept_window` MEAN reads 4.978, 4.998,
4.996, (B4 failed), 5.000, at the top of the 4.995 to 5.000 band of record. bg 0 and
preempt 0 on all ten cell snapshots. Session 1's estimator complaint is closed: this shape
carries a timing arm.

### 2. Rows

`plateau` is the mean of the 6 samples in the all-decode window (generation rate above
500 tok/s, prompt counter flat, 7 requests running, 5 s apart). Cycle ms = 2 forwards per
cycle at the plateau forward rate. Tok/cycle = plateau gen x cycle ms.

| boot | mode | wall s | in tok/s | TTFT s | win avg | sust agg | acc len | acc win | accept_window | match | preempt | dzero | dforwards | plateau gen | fwd/s | noop/s | noop share | cycle ms | tok/cycle |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B1 | control | 346.9 | 13,322 | 264.0 | 62.0 | 871 | 4.96 | 4.99 | 4.978 | 100 | 0 | 0 | 1759 | 814.5 | 46.53 | metric absent | absent | 42.99 | 35.0 |
| B2 | control | 347.7 | 13,294 | 264.7 | 61.9 | 871 | 4.97 | 4.99 | 4.998 | 100 | 0 | 0 | 1762 | 814.8 | 46.56 | absent | absent | 42.96 | 35.0 |
| B3 | arm A d3 | 337.5 | 13,694 | 261.8 | 64.1 | 824 | 4.96 | 4.99 | 4.996 | 100 | 0 | 1655 | 1719 | 774.0 | 44.23 | 44.23 | 0.500 | 45.22 | 35.0 |
| B4 | arm E' | 352.5 | 13,109 | 265.2 | 57.3 | 860 | 4.97 | 4.99 | failed | 100 | 0 | 1657 | 1757 | 813.0 | 46.47 | 46.47 | 0.500 | 43.04 | 35.0 |
| B5 | control | 346.2 | 13,347 | 263.5 | 62.2 | 874 | 4.96 | 4.99 | 5.000 | 100 | 0 | 0 | 1762 | 819.4 | 46.81 | absent | absent | 42.73 | 35.0 |

Control median for the two arms: win avg 61.95, sust 871, plateau gen 814.8, cycle 42.96 ms.

### 3. The counter, and R2 closed

The no-op call exists with no profiler anywhere on the box. Both counter boots report
exactly one zero-token dispatch per token-bearing dispatch at the decode plateau
(noop share 0.500), which is the 4-calls-per-cycle, 2-empty structure of SPEC 1.3 and 1.4.
The same boot read 0.503 by CUPTI (83 no-op calls, 42 + 40 real calls over 9 cycles), so
the two instruments agree to 0.6%.

Three more reads pin it:

1. Emitted tokens per cycle is 35.0 on all five boots (7 streams x 5 rows, MTP-4). Every
   rate difference in this session is a cycle-wall difference, not a content difference.
2. The counter's cycle wall on B4 is 43.04 ms, inside the control band 42.73 to 42.99,
   while the CUPTI window on that same boot says 46.72 ms.
3. Whole-cell shares (0.491 B3, 0.485 B4) sit below the plateau 0.500 because prefill fills
   most of the cell and every prefill call carries tokens.

Limitation to carry: the metric only exists on a counter tree, so a shipped control boot
still sees one class of call. Arms that are judged on the census must be counter trees.
The forward rate is the cross-boot column (46.53, 46.56, 44.23, 46.47, 46.81 per second).

### 4. Arm E': the -5.5% is the profiler

| read | B4 (probe + window) | control median | delta |
|---|---:|---:|---:|
| plateau gen tok/s | 813.0 | 814.8 | -0.22% |
| plateau fwd/s | 46.47 | 46.55 | -0.17% |
| cycle ms (counter) | 43.04 | 42.98 | +0.14% |
| phi (CUPTI, cards) | 1.869 | 1.867 (0002) | +0.11% |
| pool tokens | 5,337,313 | 5,340,298 | -0.056% |
| boot s | 188 | 188 | 0 |
| win avg (cell) | 57.3 | 61.95 | -7.51% |
| wall s (cell) | 352.5 | 347.3 | +1.50% |

The probe is free where the pipeline is decoding: plateau rate, forward rate, cycle wall,
phi, pool and boot time all sit inside the control spread. The one column that moves is
the cell window, and that window contains the CUPTI capture and its export
(`/start_profile` at t=315 s, 45 iterations, four traces flushed within 15 s). Read
together with session 1 (probe without profiler, four stable columns inside 3%) the -5.5%
of 0002 b2 is attributed to the torch profiler. FINDINGS Q3 is closed, and the SPEC arm E
acceptance band is met on the plateau columns.

Two numbers price the profiler directly: inside the window it reports 46.72 ms per cycle
against 43.04 ms measured on the same boot without it, +8.6%; and its export stall sits in
the cell, worth about 7 points of win avg.

Design error to avoid: arm E' put the one CUPTI window on the same boot as its timing draw,
so B4's cell columns are probe plus profiler. A census boot should carry the window and no
timing claim, and the timing evidence should come from the plateau columns or from a
counter-only boot.

Census of the B4 window, `vllm-pp-trace-analyze trace`, 420.5 ms, 9 cycles, layers
13/12/12/11, dense 7.484 GB, head 2.184 GB on rank 3:

| class | calls | calls/cycle/rank | host ms/call | busy ms/cycle |
|---|---:|---:|---:|---:|
| `generation_0(0)` | 83 | 2.31 | 0.07 | 22.18 |
| `generation_5(25)` | 42 | 1.17 | 4.89 | 55.04 |
| `generation_2(10)` | 40 | 1.11 | 4.89 | 8.72 |

`0 10 0 25` reproduced at dec 4096 on a fresh boot: 5 streams in one phase class, 2 in the
class two steps later, two empty classes. phi 1.869, skew 1.270, g mean 796 GB/s and pooled
799 (0002 read 855 on the same shape, a 7% day-to-day move with no arm involved, so read g
as a band).

The probe census on the same boot: 284 accepted drains, 0 rejected, 0 dropped, 71 lines per
rank. U per layer: rows=10 mean 62.81 (p50 60.8, p90 72.7, locality ratio 0.69 against
random 91.7), rows=5 mean 40.71, and no rows=25 or rows=35 drain at all. That is 0002 open
Q2 and session 1 2.3 again, now with a mechanism: the drain period is 32 token-bearing
forwards, 16 cycles at 2 forwards per cycle, an exact multiple of the class period, so the
drain samples one class forever. U(25) stays unmeasured until the drain period is odd.

### 5. Arm A: depth 3 does not move the phases

The flag reached the engine: `depth_seen=3` in the boot's non-default args,
`argv_depth=[--async-scheduling-depth 3 ]` on MainPID, pool and group-sizes lines
byte-identical to shipped. R3 is only half closed: the confirming line `Batch queue is
enabled with size 6` is DEBUG-only (`vllm/v1/engine/core.py:238`) and no DEBUG boot was
run, so the queue size is inferred from the accepted field, not read.

Census gate first, per SPEC 3: unchanged. no-op share 0.500 against 0.500 on the probe boot
and 0.503 by CUPTI, 35.0 emitted tokens per cycle, and the same two-real-plus-two-empty
structure as depth 2. The batch queue went 5 to 6 and the phase classes did not move. SPEC
1.2 and 1.5 stand, and by the SPEC 4 decision tree the branch is "census unchanged
(expected) -> phase latch confirmed -> C stays on the plan".

Timing: the two pre-registered columns disagree, and they disagree by which half of the
cell they measure.

| column | B3 vs control median | reading |
|---|---:|---|
| win avg | +3.47% | clears the +3% floor |
| in tok/s | +2.90% | prefill got faster |
| wall s | -2.82% | cell finished sooner |
| TTFT mean | -0.79% | prefill queue less blocked |
| sust agg | -5.40% | the arm A column, failed |
| plateau gen | -5.01% | decode got slower |
| cycle ms | +5.21% | 45.22 against 42.96 |

Depth 3 overlaps more host work, so the prefill-dominated half of the cell gains about 3%
and the cadence-gated decode plateau loses about 5%. Acceptance is untouched (4.96 cell,
4.996 accept_window, match 100, preempt 0), which closes R4: placeholder accounting at
depth 3 is correct. Verdict: FAIL of the arm A gate as written, no candidate, and the
result is worth keeping as a lever, because a n7 workload is plateau-dominated and a
prefill-dominated one might want depth 3.

### 6. Measurement failures of this session

1. `accept_window` on B4: all three trials reported "sampling raced the stream (snap
   missing)". Same failure class as 2026-11-27, and the CUPTI export stall is the new
   trigger, since the tool's closing counter poll waits for the draft counter to advance.
   Acceptance on that boot comes from the cell (4.97) and from bench's own acc win column
   (4.99 on all five cells).
2. `profiler_config_present` and `profiler_env_lines` in `boot_check` read 0 even on the
   armed boot: the boot log does not print the profiler dict in the form grepped, and
   `VLLM_CUSTOM_SCOPES_FOR_PROFILING` is exported, never logged. `profile_route_lines=1`
   plus four flushed traces is the working proof.
3. `pair_check` in-rate parse (fixed after the run, see section 1).
4. The n7 fill is not one long plateau: with `--fills 67` the 5 s sampler sees about 6
   all-decode samples per cell, so plateau reads must come from the CSV rows that pass the
   prompt-flat and running-7 filter, not from a mean over the cell.

### 7. Next session

Arm C, the cadence unifier, is the plan (SPEC 2 arm C, night 4 promoted to night 3). Three
things this session gives it:

1. Its census gate (`0 0 0 35`) is now readable from `vllm:zero_token_steps_total` on the
   same boot as its timing draw, with no profiler and no second instrument. Expect the
   share to fall from 0.500 toward 0.250 if all 7 streams join one class.
2. Its timing must be read on cycle wall and plateau rate at dec 4096, not on `sust agg`
   alone. Session 2 showed those two columns can move in opposite directions by 9 points.
3. Arm B's C7 leg asked the census question that depth 3 just answered, so B moves behind C
   and keeps only its C11 concurrency purpose.

Also carry: make the probe drain period odd (31 or 33 forwards) on the next census boot, or
U(25) stays unmeasured and arm C's byte model keeps using the SPEC 1.6 estimate; put the
CUPTI window on a boot that carries no timing claim; keep one control per boot; keep
`accept_window` after the cell; note that g drifted 855 to 796 GB/s between 0002 and this
session, so the closure check `|g*phi*w / B_model - 1| <= 10%` needs a same-night g.

### 8. Artifacts

Box, `/home/vllm/stacks/qwen38-fn/`: `logs/session2/` (`STATUS.log` to `DONE` and
`EXIT 0`, `pre.txt`, `fetch.log`, `deploy-{B1..B5,restore}.log`, `boot-{B1..B5,restore}.txt`,
`n7-{167310..167314}.log`, `cell-*.json`, `pool-*.csv` with the 5 s counters including
zero_steps, `rows.tsv`, `accwin-{B1..B5}.log`, `arm-B4.json`, `drains-167313.log`,
`traces-new-B4.txt`, `traces/` (4 rank traces, 7.0 MB), `run-server.sh.orig`,
`session2.tgz`), plus `logs/session2-driver.log` with `.pid` and `.rc`. Script:
`benchmark-run/0004-session2.sh`, modes `--selftest` and `--cellstub` (both run clean;
the cellstub exercises cell, watch, arming, flush, counter math, row parse and the pair
gate with no endpoint contact).

Local, `logs/smoke-container/session2/`: the whole box directory plus `b4-trace.json`
(analyzer machine output) and `probe-dumps/` (four probe exit dumps and the drain log).
Experiment branches `unsplit-lab` and `unsplit-probe-lab` remain in the served repo;
production serves `bb199515da`, tree `c76a5004b934ce65f77c42d2b7506f3047f755ca`,
`last_good` promoted 16:31:45Z, health 200, no drop-in, launcher line clean.

## Session 3 (2026-12-03): arm C merged the census and lost the wall

Runner: `0004-session3.sh` (box-resident, OPS-AGENT THE RULE 5). Two fires. Fire 1 ran
17:20:10 to 18:11:17 UTC: S1, S2, S3 with its correctness triple, S4, then a script fault
inside the S4 cell teardown, which the exit trap answered by restoring the shipped tree.
Fire 2 ran 18:16:52 to 18:28:32 with `--boots S5`, exit 0, tarball written. Production ends
on `bb199515da`, health 200, no drop-in, launcher line clean. No CUPTI window on any boot,
per session 2 7.

### 0. Arm trees

| tree | commit | tree hash | built on | used by |
|---|---|---|---|---|
| shipped | `bb199515da` | `c76a5004b9` | `wt-rebase-1202` | S1, S2, S5, restore |
| `unsplit-lab` (counter) | `55caef5ca1` | `2245512fb5` | shipped | parent of `armC-lab` |
| `armC-lab` (counter + align) | `bfb6702ead6f30b7e7dfe8ae5aa239cb5745bf78` | `b433b5912d1732a81321522b93cfa7f60c4d5977` | `unsplit-lab` | S3 |
| `unsplit-probe-lab` (probe + counter) | `b879aacebe` | `ecd55ff7ce` | probe `eb63822b56` | superseded |
| `armC-probe-lab` (align + counter + probe, odd drain) | `932c00e1a31f990f7f4f3d08b237ac01cbe36577` | `08df253ab8142fe0587dcc69eae7e88c873f2d1b` | `armC-lab`, probe cherry-picked from `eb63822b56` | S4 |

The align patch is 20 code lines (12 in `vllm/v1/core/sched/async_scheduler.py`, 6 in
`vllm/envs.py`) plus 82 lines of CPU test. The gate is `VLLM_PP_PHASE_ALIGN`, which drops the
`DECODE` from the name SPEC 2 wrote. The arming moved out of `_update_after_schedule` into
`AsyncScheduler._next_decode_eligible_step`, so the arm C trees read the fence at `:65` and the
helper at `:19-26`; SPEC 2's `async_scheduler.py:55` still points at the shipped tree.

    next_decode_eligible_step = ((current_step + 2 * step - 1) // step) * step,  step = decode_stagger

SPEC 2 wrote that formula, and it is the one shipped here. Rounding the armed value is not
cosmetic. Rounding `current_step` to the next boundary instead gives a fence 3 steps ahead of a
decode at step 17, which is inside the `pp_size` spacing the worker ring needs, because the ring
consumes step T's sampled-token broadcast at T + `pp_size`
(`vllm/v1/worker/gpu/pp_utils.py:60-88`). The armed-value form cannot go below `step` spacing by
construction, and a test walks 40 steps to hold it there. The session brief expected a stream
armed on step 17 to read 20; 20 is three steps ahead of 17 and breaks the rule above, so the tests
assert 24, and the SPEC 2 formula stands as written.

CPU state before the box: 57 passed in `tests/v1/core/test_async_scheduler.py` on `armC-lab`
(52 existing plus 5 new), 68 passed there plus `tests/model_executor/layers/test_moe_union_probe.py`
on `armC-probe-lab`, ruff check and format clean on both. The guard test asserts that with no
`VLLM_PP_PHASE_ALIGN` in the environment every fence equals `current_step + decode_stagger` for
24 steps, so the default path is the shipped expression.

The two-stream merge, from the engine-loop test, rows per dispatched call:

    OFF  16 16 0 0 5 5 0 0 5 5 0 0 5 5 0      two real calls per cycle, one stream each
    ON   16 16 0 0 0 0 0 10 0 0 0 10 0 0 0    one real call per cycle, both streams

The drain period on the probe tree is now 31 forwards, one commit, 5 lines. Reason, in the code:
`step` counts token-bearing forwards, and the rows class repeats every `pp_size/2` forwards, so
32 forwards is 16 cycles, an exact multiple of the class period, and the drain sampled one class
forever. 31 is odd, so consecutive drains take alternate classes.

| boot | role | tree | unit env | probe | CUPTI | pool tokens | deploy s |
|---|---|---|---|---:|---:|---:|---:|
| S1 | control | `bb199515da` | - | no | no | 5,340,298 | 188 |
| S2 | control | `bb199515da` | - | no | no | 5,340,298 | 189 |
| S3 | arm C | `bfb6702ead` | `VLLM_PP_PHASE_ALIGN=1` | no | no | 5,340,298 | 185 |
| S4 | arm C + probe | `932c00e1a3` | `VLLM_PP_PHASE_ALIGN=1 VLLM_MOE_UNION_PROBE=1` | yes | no | 5,337,313 | 188 |
| restore | shipped | `bb199515da` | - | no | no | 5,340,298 | 188 |
| S5 | control | `bb199515da` | - | no | no | 5,340,298 | 188 |

All six read `max_num_batched_tokens': 9728`, `Setting attention block size to 3232`,
`kv cache group sizes (3232, 3232, 3232, 3232, 8, 3232)`, `speculative_config=SpeculativeConfig(method='mtp'`,
`error_lines=0`, `health_http=200`, banner `v0.35.0rc1.dev95+gbb199515d` (caveat recorded in every
boot file: the banner moves only on a wheel install, so provenance is the head and tree pair).
`zero_token_metric_lines=1` and `align_env_lines=1` on S3 and S4 only, the latter read from
`/proc/<MainPID>/environ`. `profile_route_lines=0` and `unit_env=` empty on all three shipped
boots and on the restore.

### 1. Session validity: VOID for timing, and why the cell gate is the wrong gate here

Control pair S1 and S2: win avg drift 3.55% against the 2.0% gate, in-rate drift 0.59%. The
session is void for timing under SPEC 3, and `SESSION-VOID-FOR-TIMING` is in the STATUS log.

Two more things moved, and they name the cause. `match` read 93 and 82 on the two shipped
controls, and `acc len` read 4.49 and 4.46, so both failed the SPEC 3 valid-cell gates, while
the closing control S5 on the same tree read match 100 and acc 4.96 and win 61.8. Nothing is
wrong with the box: salts 167320 and 167321 drew a low-acceptance prompt pair and 167324 drew a
good one, which is the salt law of `memories/salt-law-and-stepwatch.md` again.

| column | S1 | S2 | S5 | spread |
|---|---:|---:|---:|---:|
| win avg | 55.4 | 57.4 | 61.8 | 10.8% |
| acc len | 4.49 | 4.46 | 4.96 | 10.8% |
| match | 93 | 82 | 100 | 18% |
| plateau cycle ms | 44.69 | 46.04 | 42.02 | 8.9% |
| plateau gen tok/s | 735.0 | 697.8 | 826.0 | 16.3% |
| in tok/s | 12,766 | 12,691 | 13,270 | 4.5% |
| TTFT s | 263.9 | 266.3 | 265.2 | 0.9% |

The pre-registered pair gate failed, so the timing claim below is reported as a falsification,
not as a candidate win, and it is carried by the one column that is content-free: wall per
emitted token. That column is cycle ms divided by tokens per cycle, and it is the ratio arm C's
prediction was written in.

### 2. Rows

n7 at `--ctx 1000000 --fills 67 --concurrency 7 --decode 4096`, one draw per boot, plus the cold
c1 null on the S3 boot. `cycle` is from the dispatched-call rate on the counter boots and from
two forwards per cycle on the shipped boots, which is the same number while the split stands.
The S4 row is rebuilt from `CELL-END-167323` and `n7-167323.log`: the script fault landed between
them and `emit_row` never ran for S4.

| boot | tree | wall s | in tok/s | TTFT s | win avg | sust | acc | accwin | match | preempt | dzero | dforwards | plateau gen | fwd/s | noop/s | calls/s | noop share | cycle ms | tok/cycle | ms per emitted token |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| S1 | control | 362.0 | 12,766 | 263.9 | 55.4 | 800 | 4.49 | 4.986 | 93 | 0 | absent | 2328 | 735.0 | 44.8 | absent | absent | absent | 44.69 | 32.8 | 1.363 |
| S2 | control | 364.2 | 12,691 | 266.3 | 57.4 | 729 | 4.46 | 5.000 | 82 | 0 | absent | 2234 | 697.8 | 43.4 | absent | absent | absent | 46.04 | 32.1 | 1.434 |
| S3 | arm C | 348.3 | 13,269 | 264.5 | 58.7 | 752 | 4.89 | 4.987 | 86 | 0 | 2535 | 905 | 725.3 | 20.9 | 62.7 | 83.6 | 0.750 | 47.84 | 34.7 | 1.379 |
| S4 | arm C + probe | 356.4 | 12,967 | 262.4 | 58.9 | 765 | 4.55 | absent | 98 | 0 | 3906 | 1362 | 714.9 | 21.7 | 65.2 | 86.9 | 0.751 | 46.05 | 32.9 | 1.400 |
| S5 | control | 348.3 | 13,270 | 265.2 | 61.8 | 869 | 4.96 | 4.993 | 100 | 0 | absent | 1759 | 826.0 | 47.6 | absent | absent | absent | 42.02 | 34.7 | 1.211 |
| S3 c1 | arm C, cold | 87.9 | 11,211 | 67.5 | 200.7 | 209 | 4.97 | 4.98 | 100 | 0 | 2475 | 826 | 203.9 | 40.8 | 122.4 | 163.1 | 0.750 | 24.52 | 5.0 | 4.904 |

Control median ms per emitted token 1.363. Arm C reads 1.379 and 1.400, so 1.2% and 2.7% worse.
SPEC 2 arm C predicted 29 to 34 ms per 35-token cycle, which is 0.83 to 0.97 ms per emitted
token, and 1020 to 1200 agg. Measured 46.05 to 47.84 ms per cycle, 1.38 to 1.40 ms per token.
The prediction missed by 43 to 67%.

### 3. The census gate passed, on two instruments, on the timing boot

SPEC 2 arm C put the census first: "do not take timing rows until the census gate passes".

1. `vllm:zero_token_steps_total` at the S3 plateau: 62.7 no-op calls per second against 20.9
   forwards, so the no-op share is 0.750 and the real-call share 0.250. That is one real call in
   four dispatched calls, which is the merged prediction. Session 2 measured 0.500 on both of its
   counter boots, and S4 here read 0.751, the same structure with the classes merged. Whole-cell
   shares 0.737 and 0.741 sit below the plateau for the reason session 2 gave: prefill fills most
   of the cell and every prefill call carries tokens.
2. Token-bearing dispatches per cell: 905 and 1362 on the two align boots against 2328, 2234 and
   1759 on the three shipped boots, for the same 4.62 M prompt tokens and about the same emitted
   work. The same decode work reached the workers in roughly half the calls.
3. Probe class census on S4: 248 accepted drains, 0 rejected, 62 per rank on all four ranks, and
   the rows classes are `35` x100, `5` x60, `15` x8, then the prefill chunk classes 2048, 2368,
   2393, 4096, 7616, 9600, 9728. There is no `rows=25` drain and no `rows=10` drain anywhere in
   the window. The two classes that made the 0002 census are gone.
4. Drain spacing: the rows=35 drains land at steps 651, 682, 713, 744, all four ranks together,
   31 forwards apart, which is the odd-period fix working as designed.
5. The c1 null on the same arm C boot held its structure: 0.750 no-op share, 24.52 ms per cycle,
   5.0 emitted tokens per cycle at acc 4.97. One stream, one real call per cycle, unchanged, as
   SPEC 2 arm C expected.

So: the cadence patch does what it claimed. Seven streams that sat in two phase classes now sit in
one, and they share a 35-row call. SPEC 1.2's absorbing-split claim is confirmed from the other
side, and the fence rounding is a working unifier.

### 4. U(35), the first direct read, and the arithmetic that killed the arm

The odd drain period is what makes this possible; every previous probe boot sampled 5 or 10 rows
only. From the 100 accepted `rows=35` drains on S4, distinct routed experts per layer-step:

| class | drains | U per layer mean | p50 | p90 | min | max | random reference | locality ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| rows=5 (1 stream) | 60 | 33.60 | 33.5 | 40.1 | 26.5 | 41.8 | 47.7 | 0.705 |
| rows=15 (3 streams) | 8 | 89.34 | 89.9 | 98.1 | 77.5 | 100.4 | 130.2 | 0.686 |
| rows=35 (7 streams, merged) | 100 | 122.07 | 117.0 | 158.5 | 84.6 | 163.0 | 253.7 | 0.481 |

Reference is 512 experts at `rows x topk` = rows x 10 assignments with uniform routing. The ladder
now runs 0.705 at 5 rows, 0.69 at 10 rows (session 2 measured 62.81), 0.686 at 15, 0.481 at 35,
against the 0.75 falling to 0.41 that SPEC 1.6 assumed. The measured U(35) is 122.07, and SPEC 1.6
planned with 85 plus or minus 7.

Put the measurement into the SPEC 1.6 model, per cycle:

| quantity | split (today) | merged (measured) |
|---|---:|---:|
| real calls F per cycle | 2 | 1 |
| union term, sum U | 147.3 (79.2 + 68.05) | 122.07 |
| B = F x 9.668 + 1.830 x 7 + 0.23596 x sum U | 66.9 GB | 51.3 GB |
| phi | 1.867 measured | 1.28 implied |
| w | 42.98 measured, 42.0 to 46.0 this night | 46.05 to 47.84 measured |

SPEC 2 predicted B = 41.4 to 44.2 GB for the merged cycle using U(35) = 85, and phi 1.45 to 1.75.
With the union measured instead of guessed, the merge removes 23% of the bytes per cycle rather
than the 34 to 38% the design expected, because the 35-row call reads 83% of the experts that the
two split calls read between them (122.07 against 147.3). And the merge removes the second real
call, which is where the overlap came from: the implied phi is 1.28 against the 1.867 that CUPTI
measured on the split, so the bytes that disappeared were the bytes that two busy cards were
reading at once. Net effect on the wall, zero.

That is the finding, and it reverses SPEC 1.6's reading of the split. Two real calls per cycle is
not a 2x waste. With pp_size = 4 the two classes are the pipeline's decode microbatches, and the
cycle wall is set by how much of the four-stage ring is busy, not by how many times the weight set
is read. The empty calls are cheap (0.070 ms of worker host time, session 1 1.2) and the busy cards
are what pay.

What the merge did and did not buy, in the model's own units. With U(35) measured, the merge removes
15.6 GB per cycle, 23% of 66.9 GB. Had phi stayed at the 1.867 that CUPTI measured on the split, the
model would predict w = 51.28 / (0.855 x 1.867) = 32.1 ms. The wall measured 46.9 ms, which implies
phi of 1.28 at g = 855 GB/s or 1.37 at g = 796 GB/s, the same-session band that session 2 4 reported.
Read that way the finding is short: the second real call per cycle was where the pipeline's overlap
came from, so removing it removed the concurrency that was paying for the bytes. Arm C cannot be
separated further without a phi measurement, which this session deliberately did not take.

The merge also added one empty call per cycle (3 against 2) and its wall rose by 1.4 to 3.2 ms, so
arm D1's prize, the 1 ms sleep at `vllm/v1/engine/core.py:1943-1944`, stays unmeasured and no larger
than the 2.9 ms per cycle that session 1 3 bounded.

### 5. Correctness gates on the arm C boot (hard gates)

A cadence change moves when sampled tokens reach the engine, so SPEC 2 arm C's gates ran on the
same boot as the timing draw, after it.

| gate | read | verdict |
|---|---|---|
| needles, `prefix_state_check` 3 trials serial plus 4-session concurrent | ok=9, bad=0, cold baseline 3/3, VERDICT pass, exit 0 | PASS |
| cold c1 cell, salt 180802, fills 100 conc 1 dec 4096 | match 100, acc 4.97, accept_window on the boot 4.987, preempt 0, bg 0, TTFT 67.5 s at 985k ctx against the 66.9 to 67.7 band | PASS |
| n7 cell on the same boot | match 86, acc 4.89 | below gate, and the two shipped controls that night read 93 and 82, while the same tree at salt 167324 read 100. Salt content, not the patch: the cold cell on the S3 boot read 100 |
| ring invariant | no engine death, no NCCL timeout, bootmark identical across all six cells, `error_lines=0` and `traceback_lines=0` on both align boots, all six boots health 200 | PASS, the SPEC 2 loud-failure mode never appeared |
| pool | arm C 5,340,298, identical to shipped; arm C + probe 5,337,313, minus 0.056%, the probe cost session 1 2.3 and session 2 measured | PASS |
| acceptance window, `accept_window.py` | S1 4.986, S2 5.000, S3 4.987, S5 4.993 | in band on every boot that ran it |

### 6. Verdict

1. Arm C: census gate PASSED, timing gate FAILED. Not a candidate.
   `experiments/0004-arm-c-phase-align.patch` is not exported and the THEORY.md ceiling is not
   revised, both of which this session gated on a win. Branches `armC-lab` and `armC-probe-lab`
   stay local with their bundles in `/tmp` on the box.
2. SPEC 1.6 and SPEC 2 arm C are falsified for n7: the quarter-wall anchor does not exist. The
   ceiling for any call-merging or byte-cutting lever at C7 is now bounded by this measurement,
   not by the 66.9 GB model.
3. The byte side of SPEC 1.6 is closed for n7 at C7: the wall did not follow bytes per cycle, so no
   byte-cut lever pays there. What is left is the concurrency term this section names, and arm D1,
   whose ceiling stays the 2.9 ms per cycle that session 1 bounded and that no boot has measured.
4. SPEC 1.2's phase-latch mechanism stands, strengthened: phases latch, they are seedable by
   prefill timing, and rounding the fence un-latches them within one decode.

### 7. Measurement failures of this session

1. Script fault cost the S4 row and the first S5. `fetch_probe_dumps` declared
   `local tag=$1 f dir=$OUT/probe-dumps-$tag`, and bash expands every word of a `local` list
   before it assigns any of them, so `$tag` was unbound and `set -u` killed the shell. It survived
   in `accept_window` and `needles` only because their callers had a local of the same name in
   dynamic scope. All three declarations are now split, and the cellstub runs the real
   `fetch_probe_dumps` against fake files so the path is covered without an endpoint.
2. `plateau_read` printed `tok_per_cycle` on the two-forwards-per-cycle basis for every boot, so
   the align boots read 69.4 and 66.0, which is double the truth. Fixed to use the dispatched-call
   basis where the counter exists; the corrected values, 34.7, 32.9 and 5.0, are in section 2, and
   they land at 7 streams times the acceptance of each boot, which is the check.
3. No probe exit dump exists for S4. `DUMP_EVERY` is 64 accepted samples and the cell reached 62
   per rank, so `/tmp/moe-union-rank*.json` still holds session 2's B4 dumps, dated 16:22. Every U
   number in section 4 comes from the `MOE-UNION` log lines and their `counts_b64` payloads.
   `vllm-pp-trace-analyze probe` needs the dumps, so it had no input for this boot. A census boot
   needs either `DUMP_EVERY` under the drain count of its cell or a longer plateau.
4. `--decode 4096` at C7 does not guarantee a valid cell. The content gates moved 82 to 100 on
   `match` and 4.46 to 4.96 on `acc len` across three boots of one tree, and the 2% pair gate
   failed on the first pair. Judge the next night on ms per emitted token and read acc and match
   per boot before any arm's rate.
5. `accwin-S4` never ran, so S4 has no accept_window column.

### 8. Next session

Per the SPEC 4 tree, arm C read "census yes, timing flat", and the tree hands the night to D.
Session 1 killed D2 and left D1 behind an instrument that now exists on any counter tree. Session 3
priced the empty slot on the box at 1.7 to 3.2 ms. So:

1. Three shipped controls, spaced salts, and report ms per emitted token as the target column.
2. Arm D1 on a counter tree at the shipped cadence: skip the 1 ms sleep when the batch queue is
   non-empty, env gate, census and plateau share on the same boot. Acceptance 2% on the target
   column rather than 3%, since the control spread this night was 9% on cycle ms.
3. One probe boot on the shipped cadence with the odd drain (arm C probe tree with
   `VLLM_PP_PHASE_ALIGN` unset, which is the counter plus probe plus odd drain already built) to
   close U(25) and U(10), the last two numbers SPEC 1.6 needs and the only path to a byte-side
   lever.
4. Arm B stays behind everything, for the C11 concurrency claim only. Arm C is closed, and
   re-measuring C+D is worth nothing now that C's own wall is explained.

### 9. Artifacts

Box, `/home/vllm/stacks/qwen38-fn/`: `logs/session3/` (`STATUS.log` for fire 1 and the appended
`STATUS.log` of fire 2 kept as `run2-STATUS.log` locally, `pre.txt`, `deploy-{S1..S5,restore}.log`,
`boot-{S1..S5,restore}.txt`, `n7-{167320..167324}.log`, `c1-180802.log`, `cell-*.json`,
`pool-*.csv` with the 5 s counters including zero_steps, `rows.tsv` plus the timestamped file from
fire 1, `accwin-{S1,S2,S3,S5}.log`, `needles-S3.log`, `drains-167323.log`, `session3.tgz`), plus
`logs/session3-driver.log` and `logs/session3b-driver.log` with `.pid` and `.rc`. Script:
`benchmark-run/0004-session3.sh`, modes `--selftest`, `--cellstub`, `--boots <list>`.

Local, `logs/smoke-container/session3/`: the box directory, `rows-s5.tsv`, `run2-*` for the second
fire, and `probe-dumps-session2-b4-not-s4/` holding the four session-2 B4 dumps that were still in
the box `/tmp`, named so no later reader takes them for S4 data.

## Session 4 (2026-12-03): arm D1 left the loop alone, and the target column is not content-free

Runner: `0004-session4.sh` (box-resident, OPS-AGENT THE RULE 5). One fire, 18:57:35 to 20:06:02 UTC,
exit 0, 68 min 27 s, seven boots. Production ends on `bb199515da`, health 200, no drop-in, no CUPTI
window anywhere. Arm C stayed shut: `boot_check` reads `VLLM_PP_PHASE_ALIGN` out of
`/proc/<MainPID>/environ` on every boot and `gate` fails the boot if it appears, and it read 0 on all
seven (`align_env_lines=0`). The T5 boot proves the separation the brief asked for: probe ACTIVE line
1, `probe_env_lines=1`, `align_env_lines=0`.

### 0. Arm trees

| tree | commit | tree hash | built on | used by |
|---|---|---|---|---|
| shipped | `bb199515da` | `c76a5004b9` | `wt-rebase-1202` | T1, T2, T3, T6, restore |
| `unsplit-lab` (counter) | `55caef5ca1` | `2245512fb5` | shipped | parent of `armD1-lab` |
| `armD1-lab` (counter + D1) | `447e106941665b941b8ddd1f809b5791d76fd70f` | `7d1a55146b2ebf23d253a56dc87c8e5ef2edb461` | `unsplit-lab` | T4 |
| `armC-probe-lab` (align + counter + probe) | `932c00e1a3` | `08df253ab8` | carrier, never armed | parent of `probe-census-lab` |
| `probe-census-lab` (that, + `DUMP_EVERY` 16) | `32bad2c0d5fd273fd9f572f54f540674828a55e9` | `7bcea80ed29bb77f754f50b4a9f7e829f8c5e591` | `armC-probe-lab` | T5 |

Worktrees `/home/gab/test/wt-armd1` and `/home/gab/test/wt-probecensus`, artifacts linked with
`vllm-link-artifacts` (1987 links, `--check` clean on both). Bundles are thin: `armD1-lab --not
55caef5ca1` is 2.6 KB, `probe-census-lab --not 932c00e1a3` is 8.2 KB, and `fetch_bundle` confirmed
head and tree on the box before the first deploy.

D1 is the extra term in the condition at `vllm/v1/engine/core.py:1944-1949` (the shipped one line is
`:1943-1944`): `time.sleep(0.001)` now also requires `not self.batch_queue`. No env gate, because the
condition is strictly narrower than the shipped one. The reason it is safe is in the same loop: a step
that left a batch in the queue either schedules into a free slot or blocks on the oldest batch future,
and that block gives up the GIL, so the sleep only earns its keep when nothing is in flight. Engine
sleeps are not counted anywhere, so the CPU cases stand in for that instrument: 10 passed in
`tests/v1/engine/test_batch_queue_pp_admission.py` (4 upstream plus 6 new), and the in-flight case
fails on the unpatched tree, which is what pins the change. `probe-census-lab` is one constant,
`DUMP_EVERY` 64 to 16 at `moe_union_probe.py:64`, plus a test that drives 16 accepted drains through
the real `on_step` cadence and asserts the dump file exists. 69 passed there. ruff check and format
clean on both trees.

### 1. Session validity: VOID for timing, and the target column is the reason

Four shipped boots, one draw each, spread of each column across those four:

| column | values | median | spread |
|---|---|---:|---:|
| TTFT s | 264.0, 264.3, 265.0, 265.3 | 264.65 | 0.49% |
| wall s | 346.9, 362.0, 363.3, 363.8 | 362.65 | 4.66% |
| in tok/s | 12,700, 12,722, 12,769, 13,322 | 12,746 | 4.88% |
| cycle ms | 42.23, 42.58, 44.85, 45.34 | 43.72 | 7.11% |
| win avg | 53.8, 54.7, 56.3, 62.0 | 55.5 | 14.77% |
| acc len | 4.14, 4.23, 4.49, 4.96 | 4.36 | 18.81% |
| sust agg | 709, 753, 817, 862 | 785 | 19.49% |
| ms per emitted token | 1.207, 1.325, 1.404, 1.490 | 1.365 | 20.74% |

Pair-wise on the target column: T1-T2 9.32%, T1-T3 11.72%, T1-T6 5.79%, T2-T3 20.99%, T2-T6 15.09%,
T3-T6 5.94%. Three inside 2% was not reachable. The session is `SESSION-VOID-FOR-TIMING` and the
`D1-VERDICT` line is a read, not a verdict, because the script refuses to pass an arm while the cloud
is open (that guard is session 4's own addition, made after the fire).

The premise carried over from session 3 is wrong. Wall per emitted token is not content-free. It is
the plateau cycle wall over the tokens that cycle emits, and the denominator is 7 streams times the
draft acceptance of the prompt the salt drew: `corr(acc, ms_per_tok) = -0.819` across the four shipped
boots, against `corr(acc, cycle_ms) = -0.557`. Session 3 reached the opposite conclusion because it
compared ms/tok against `sust agg`, which moved more, not because ms/tok was steady. Today it is the
least steady column in the table.

### 2. Rows

n7 at `--ctx 1000000 --fills 67 --concurrency 7 --decode 4096`, one draw per boot, plus the cold c1 on
the census boot. `dzero` and `dforwards` are whole-cell counter deltas, so `calls/s` here is the
whole-cell rate and only exists on the two counter boots. The plateau columns come from the fastest
qualifying 5 s sample of the pool csv, and `cycle ms` is 4000 over the dispatched-call rate where the
counter lives and 2000 over the forward rate where it does not.

| boot | tree | salt | wall s | in tok/s | TTFT s | win avg | sust | acc | accwin | match | preempt | dzero | dforwards | plateau gen | fwd/s | noop/s | calls/s | noop share | cycle ms | tok/cycle | ms per emitted token |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| T1 | control | 167330 | 362.0 | 12,769 | 265.3 | 56.3 | 817 | 4.23 | 4.45 | 98 | 0 | absent | 2715 | 754.5 | 47.0 | absent | absent | absent | 42.58 | 32.1 | 1.325 |
| T2 | control | 167331 | 346.9 | 13,322 | 264.0 | 62.0 | 862 | 4.96 | 4.99 | 100 | 0 | absent | 1752 | 828.8 | 47.4 | absent | absent | absent | 42.23 | 35.0 | 1.207 |
| T3 | control | 167332 | 363.8 | 12,700 | 264.3 | 53.8 | 709 | 4.14 | 4.37 | 87 | 0 | absent | 2295 | 671.0 | 44.1 | absent | absent | absent | 45.34 | 30.4 | 1.490 |
| T4 | arm D1 | 167333 | 348.0 | 13,281 | 264.6 | 61.6 | 853 | 4.94 | 4.97 | 100 | 0 | 1670 | 1780 | 814.4 | 46.5 | 46.5 | 93.1 | 0.500 | 42.98 | 35.0 | 1.228 |
| T5 | census | 167334 | 349.9 | 13,208 | 264.9 | 59.7 | 819 | 4.92 | 4.95 | 97 | 0 | 1674 | 1768 | 776.4 | 45.3 | 45.3 | 90.6 | 0.500 | 44.16 | 34.3 | 1.288 |
| T5-c1 | census, cold | 180812 | 88.0 | 11,194 | 67.5 | 199.5 | 211 | 4.96 | 4.96 | 100 | 0 | 2478 | 827 | 202.9 | 40.6 | 121.8 | 162.3 | 0.750 | 24.64 | 5.0 | 4.929 |
| T6 | control | 167335 | 363.3 | 12,722 | 265.0 | 54.7 | 753 | 4.49 | 4.64 | 90 | 0 | absent | 2291 | 712.3 | 44.6 | absent | absent | absent | 44.85 | 31.9 | 1.404 |

Every n7 cell emitted 28,673 tokens (7 streams to their 4096-token cap), so `wall` is already a
work-normalized number, and it moved 4.66% across four identical trees. All seven boots read
`max_num_batched_tokens': 9728`, `Setting attention block size to 3232`, `kv cache group sizes (3232,
3232, 3232, 3232, 8, 3232)`, `speculative_config=SpeculativeConfig(method='mtp'`, `error_lines=0`,
`traceback_lines=0`, `health_http=200`, deploy 185 to 189 s. Pool 5,340,298 on all six shipped and
counter boots (the D1 patch costs no memory) and 5,337,313 on the probe boot, the known 0.056% probe
cost. The cold c1 on T5 sits in the cert band: TTFT 67.5 s against 66.9 to 67.7, match 100, acc 4.96.

### 3. The census: U(25) and U(10) measured, and the locality ladder closed

`DUMP_EVERY=16` fired four times per rank inside the n7 cell, so `/tmp/moe-union-rank*.json` held this
boot's matrix rather than session 2's: cleared at 19:42:49 (`DUMPS-CLEARED-T5 remaining=0`), collected
after the n7 cell at 19:48:45 and after the c1 cell at 19:50:33, and `DUMPS-READY-T5 fresh_dumps=4 of 4
ranks`. The exit dump on the restore carries 112 accepted drains per rank, 0 rejected, 0 dropped.
`vllm-pp-trace-analyze probe --experts 512 --topk 10 --join` reads it, with the log lines split by cell
so a class is not attributed to the wrong shape. 412 drain lines over 4 ranks.

| class | streams | drains | U per layer mean | p50 | p90 | min | max | random | ratio |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| rows=5 (c1 cell) | 1 | 104 | 40.27 | 41.3 | 44.1 | 28.5 | 45.8 | 48.1 | 0.84 |
| rows=5 (n7 cell) | 1 | 12 | 41.37 | 42.2 | 43.3 | 36.8 | 44.7 | 48.1 | 0.86 |
| rows=10 | 2 | 100 | 57.84 | 57.5 | 69.6 | 44.2 | 74.9 | 91.7 | 0.63 |
| rows=25 | 5 | 100 | 110.40 | 108.2 | 134.8 | 76.7 | 144.4 | 199.3 | 0.55 |
| rows=35 (session 3, merged) | 7 | 100 | 122.07 | 117.0 | 158.5 | 84.6 | 163.0 | 253.7 | 0.481 |
| rows=9728 (prefill chunk) | fill | 36 | 447.51 | 479.8 | 489.4 | 403.8 | 490.5 | 512.0 | 0.87 |

The two decode classes the 0002 census named are now on the record at the shipped cadence: 100 drains
each, no rejections, and the split is confirmed the other way as well, since `noop_share` reads 0.500
on T5 with `rows=25` and `rows=10` present in equal numbers. The padding-clamp table is clean for every
decode class (expert 0 reads 0.86x to 1.24x the uniform expectation, expert 511 up to 1.59x, all under
the 2x flag), so no class here is inflated by a `-1` padding pile-up. The prefill classes above 2048
rows are where expert 0 goes SUSPECT (2.1x to 2.3x), which is a routing fact about big chunks and not
a defect in the decode numbers.

Put the measured union into the SPEC 1.6 model, per cycle:

| quantity | split (shipped cadence) | merged (session 3) |
|---|---:|---:|
| real calls F per cycle | 2 | 1 |
| sum U over the real calls | 168.24 (110.40 + 57.84) | 122.07 |
| B = F x 9.668 + 1.830 x 7 + 0.23596 x sum U | 71.85 GB | 51.28 GB |
| measured w | 42.23 to 45.34 ms | 46.05 to 47.84 ms |

With U(25) measured instead of carried at SPEC 1.6's 79.2, the split's byte term is 71.85 GB rather
than the 66.9 GB session 2 computed, and the merge's prize is 28.6% of the bytes per cycle rather than
the 23% session 3 reported. Session 3 also measured what that 20.6 GB buys: nothing, the merged wall
came in 1.4 to 3.2 ms higher. So the byte side stays closed, now with every union term measured.

### 4. Arm D1: the loop kept its cadence and the wall kept its band

The script printed `improve=7.32%` against the control median 1.325, then the void guard reclassified
it. Three independent reads say the patch did nothing to the wall:

1. Content-matched comparison. T2 and T4 are the only pair in the night with the same `tok/cycle`
   (35.0 both), which is the content match that the target column needs. T4 reads 1.228 ms/token and
   42.98 ms per cycle, T2 reads 1.207 and 42.23, so D1 is 1.8% worse on a matched draw. The apparent
   7% win is the lottery: T4 drew acc 4.94 while the control median sat on two low draws at 4.23 and
   4.14.
2. The pacing instrument. Session 2's counter boot B4 read 43.04 ms per cycle at 92.94 calls/s
   (46.47 forwards plus 46.47 empties) with the sleep in place. T4 reads 42.98 ms at 93.1 calls/s with
   the sleep skipped on in-flight steps. Dispatched calls per second is the direct measure of how fast
   the engine loop can turn, and it did not move by more than 0.2%.
3. The census. `noop_share` 0.500 on T4, exactly as on every unpatched counter boot, so the cadence
   and the empty-call structure are untouched, as intended.

SPEC 2 arm D predicted `e = 5.15 -> 2.0-3.5 ms` with a wall saving of `2 x (5.15 - e) x h`, and gave
the alternative answer `h=0: nothing`. The measurement is that branch. The prize was bounded at 2.9 ms
per cycle by session 1 3 and the loop has more slack than that: a 43 ms cycle is four dispatches 10.7
ms apart (session 1 1.5, rank 0 p50 1.46 ms after a no-op), so a 1 ms yield inside a 10.7 ms slot is
absorbed by the pipeline rather than added to the wall. One limit on this claim: the patch is not
instrumented, so these reads prove the wall and the call rate did not change, and they do not count how
many sleeps were actually skipped. Session 1 1.2 says the worker spends 0.070 ms of host time inside
an empty call anyway, so the loop is idle in that slot whether it sleeps or not, and a sleep counter is
the cheap way to close that last step if anyone ever revisits D.

D1 is dead as a lever. It is also harmless, which matters for the tree it sits on: needles 9/9,
match 100, acc 4.94, preempt 0, pool unchanged, no ERROR line.

### 5. Correctness gates on the two experiment boots

| gate | read | verdict |
|---|---|---|
| needles on the D1 boot, 9 serial plus a concurrent round | ok=9, bad=0, cold baseline 3/3, VERDICT pass, exit 0 | PASS |
| accept_window on the D1 boot | 3 trials, all `sampling raced the stream (snap missing)`, no MEAN | instrument miss, see 7.2 |
| accept_window on the census boot | MEAN 4.998 n=3 | PASS, the band holds with the probe on |
| cold c1 on the census boot | match 100, acc 4.96, TTFT 67.5 s, preempt 0, bg 0, usage peak under the gate | PASS |
| cadence on both counter boots | noop share 0.500 (n7), 0.750 (c1), drain classes 25 and 10 present | PASS, shipped structure intact |
| ring and engine health | 7 boots, 0 ERROR, 0 Traceback, bootmark identical inside every cell, no engine death | PASS |
| align isolation | `align_env_lines=0` on all seven boots, drop-in written with the probe variable only | PASS, arm C stayed shut |
| probe dump existence | 4 of 4 ranks fresh inside the boot, twice | PASS, the session-3 failure is gone |

### 6. Protocol note: what the n7 primary timing column should be

The session brief asked for a note proposing wall per emitted token as the protocol's primary n7
number. Today's evidence rejects the proposal, and the alternative that survives is short.

1. Do not gate on ms per emitted token. It is the cycle wall divided by 7 times the acceptance of the
   draw, so it carries content in its denominator with `r = -0.819`, and four identical shipped trees
   spanned 20.74% of it in one night. Any 2% arm effect is inside that.
2. Median-of-3 is not a fix either. The medians of the last three nights are 1.227 (session 2, all
   boots acc 4.96), 1.363 (session 3) and 1.365 (session 4), so the level is a property of the salt
   family that night rather than of the box. Comparing an arm against another night's median is a
   category error.
3. Gate n7 timing on the plateau cycle wall, and print `tok/cycle` beside it. Cycle ms spans 7.11%
   today, roughly half the target column, and `tok/cycle` states in one number whether two boots are
   comparable at all. When `tok/cycle` matches (T2 and T4 both 35.0) the comparison is meaningful, and
   that is the pair to read.
4. A single draw supports nothing finer than about 7%. Below that, the choices are the 2-forwards
   prefill-free columns (TTFT at 0.49%, in-rate at 4.88%, wall at 4.66%, all of which include prefill)
   or more boots. Three controls per night is the current law and it is still not enough to resolve 2%.
   The cheapest change with the biggest effect is to run the same salt on the control and the arm on
   separate boots, which cancels the draw and leaves the machine, and to add a fourth and fifth control
   only when an arm lands inside 5%.
5. Session 3's `--decode 4096` rule stands, and the `sust agg` warning stands with it. Today's sust
   cloud is 19.49% wide on identical trees, the widest column after the target.

### 7. Measurement failures of this session

1. The target column was chosen on a false premise. Session 3 wrote "content-free" after comparing it
   against a worse column. Section 1 measures it, and section 6 replaces it.
2. `accept_window` on the T4 boot missed its counter window on all three trials (`snap missing`, the
   race the November fix was supposed to absorb), so the D1 boot has no standalone acceptance-window
   read. The in-cell `accwin` column of that boot says 4.97, in band, and the census boot's standalone
   run says 4.998, so nothing in the verdict depends on the miss. The retry budget is the suspect, not
   the tree, since the same tool passed on the next boot.
3. `plateau_read` takes the fastest qualifying 5 s sample, which is a max order statistic over about 60
   samples per cell. `0004-session4-analyze.py` integrates the whole qualifying window instead, and the
   control cloud only narrows from 20.79% to 18.97%, so the estimator is not what is wrong and the
   sample choice can stay. Worth knowing before anyone proposes window widening as the fix.
4. The census verdict had no shape argument, so the cold c1 leg printed `CENSUS-T5-c1 rc=1: cadence
   merged on a boot that must keep the split`. One stream is 3 empties in every 4 calls, so 0.750 is
   what a c1 null must read, and session 3's S3 c1 row read the same. `census` now takes the shape and
   reports `ONE-STREAM-AS-EXPECTED` for c1. No data was lost.
5. `d1_verdict` compared against a median of a cloud that had already failed its gate and printed
   `target:PASS`. The function now refuses with `no arm can pass this night` when `VOID_TIMING=1`, and
   the drift gate reads the adverse direction only, so a genuine improvement in cycle ms can no longer
   fail a "nothing else worse than 3%" clause. Both are covered in `--cellstub`, which now also runs the
   c1 leg, the dump freshness path, and three fake boot files through `gate` (align leak, probe boot,
   probe-line-without-env).

### 8. Verdicts, and where the decision tree stands

1. Arm D1: NOT a candidate, dead as a wall lever, harmless as a patch. SPEC 4's `D: standalone +3%?
   no -> D only if C needs it` resolves to the terminal branch, since C is closed and does not need it.
   The `h=0` outcome of SPEC 2 arm D is measured rather than assumed.
2. U(25) = 110.40 and U(10) = 57.84 are on the record at the shipped cadence, which closes SPEC 1.6's
   last two guessed terms. The union ladder reads 0.84, 0.86, 0.63, 0.55, 0.481 at 5, 5, 10, 25, 35
   rows against uniform random.
3. Expert-affinity batching is answered from the measurement, and it is dead for this wall. Grouping by
   affinity is a byte lever: it lowers sum U. Session 3 removed 20.6 GB per cycle by construction, the
   largest union cut available at C7, and the wall rose. Nothing smaller than that cut can pay. The
   locality is real (a 25-row call reads 55% of what uniform routing would) and it is already spent.
4. SPEC 4's tree has one box option left, arm B at C11, which claims a concurrency ceiling rather than
   a cadence win. Its own gate (11 resident with preempt 0) is a boot-and-admission test that survives
   the acceptance lottery, because it is a count and not a rate.
5. Cross-night number of record for the decode cadence: 42.23 to 45.34 ms per cycle, `tok/cycle`
   30.4 to 35.0, no-op share 0.500, 93 calls/s at C7.

### 9. Next session

Two ways to spend night 5, and the data favors the second.

1. Arm B, C11 leg only. Deploy the shipped tree with `--max-num-seqs 12` plus the 55 capture size, run
   one C11 cell at `--fills 40`, and read the resident count and preempts. Census and pool gates first.
   Budget 70 box-minutes. Do not expect a timing number out of it, section 6 says a single draw resolves
   nothing below 7%.
2. Campaign closure. Sessions 1 to 4 have measured every term of SPEC 1.6 except `g` and `phi`, killed A,
   C and D, closed the byte side and the affinity side, and produced a cadence band for the decode wall.
   A closure memo would carry: the empty slot is not the prize (0.07 ms of host work, 1 ms of sleep that
   the pipeline absorbs), the second real call per cycle is where the overlap lives, and the remaining
   unknown is the concurrency term at C11, which is arm B and is a different claim.

If night 5 runs arm B and its C11 count fails, the campaign closes on the same evidence with one more
branch measured, and the recommendation is the memo.

### 10. Artifacts

Box, `/home/vllm/stacks/qwen38-fn/`: `logs/session4/` (`STATUS.log`, `pre.txt`,
`deploy-{T1..T6,restore}.log`, `boot-{T1..T6,restore}.txt`, `selftest-boot.txt`,
`n7-{167330..167335}.log`, `c1-180812.log`, `cell-*.json`, `pool-*.csv` with the 5 s counters,
`rows.tsv`, `accwin-{T4,T5}.log`, `needles-T4.log`, `drains-{167334,180812}.log`,
`probe-dumps-{pre-T5,T5-167334,T5-c1-180812,restore-exit}/`, `session4.tgz`), plus
`logs/session4-driver.log` with `.pid` and `.rc`. Script and analyzer:
`benchmark-run/0004-session4.sh`, `benchmark-run/0004-session4-analyze.py`, modes `--selftest`,
`--cellstub`, `--boots <list of T1,T2,T3,T4,T5,restore,T6>`.

Local, `logs/smoke-container/session4/`: the box directory, plus `drains-t5-combined.log` (the two
cells' MOE-UNION lines in boot order, which is the input the index join needs), `probe-t5.txt` and
`probe-t5.json` (`vllm-pp-trace-analyze probe --experts 512 --topk 10 --join --since 19:42:00`).
Lab trees `/home/gab/test/wt-armd1` (`armD1-lab`) and `/home/gab/test/wt-probecensus`
(`probe-census-lab`), bundles `/tmp/0004-armd1-lab.bundle` and `/tmp/0004-probe-census-lab.bundle` on
both hosts.

---

## Session 5 (2026-12-03): arm B at C11 on counts, and the campaign closes

Session 4 9 left two ways to spend the night and said the data favored the memo. This session ran
arm B first, because SPEC 4's decision tree had exactly one box option left, and it wrote the memo
when the box came back. Every verdict here is a count. No timing claim is made anywhere in this
session, and 1 says why.

### 0. Arm tree, the config edit, and the CPU read

| item | value |
|---|---|
| lab tree | `/home/gab/test/wt-armb`, branch `armB-lab`, head `f2139a137f67274fc4214a8fc1952faea049b06f`, tree `5a4394f039660f3690ddb8b43b1f00574bd68185` |
| base | the counter tree `55caef5ca1` (unsplit-lab, child of shipped `bb199515da`), so `vllm:zero_token_steps_total` answers on this boot |
| tree delta | test-only: two capture-grid tests in `tests/compile/test_config.py`. Nothing runtime |
| config delta | two lines of `patchset/serve-4x-1m.sh`: `--max-num-seqs 8` to `12` (line 239) and `55` into the `cudagraph_capture_sizes` lattice (line 192) |
| bundle | `/tmp/0004-armB-lab.bundle`, 1419 B, `--not 55caef5ca1`, on both hosts |
| artifacts | `vllm-link-artifacts --base wt-unsplit --tree wt-armb`: 1987 links, `--check` reports ok=1987 missing=0 drift=0 foreign=0 |

The SPEC said the grid lives at `vllm.py:2877-2887`. Read exactly, that is the derivation, not a
list: `decode_sizes = sorted({min(cdiv(s, q), max_num_seqs) for s in shared_sizes for q in
target_query_lens ...})`. The list itself is the launcher's `cudagraph_capture_sizes` JSON, so the
arm B change is config in two places and no code. `max_num_seqs` is argv, and argv cannot ride a
systemd drop-in, so both edits went into the one file that holds both.

CPU, before the box: the derived grid, measured by `_set_cudagraph_sizes` under MTP-4 and the
launcher's 9728-token budget.

| max_num_seqs | lattice | decode requests | graphs |
|---|---|---|---:|
| 8 | shipped | `[1, 2, 3, 4, 5, 6, 7, 8]` | 23 |
| 8 | plus 55 | `[1, 2, 3, 4, 5, 6, 7, 8]` | 24 |
| 12 | shipped | `[1, 2, 3, 4, 5, 6, 7, 8, 10, 12]` | 26 |
| 12 | plus 55 | `[1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12]` | 27 |

Two facts came out of that table before any boot. Eleven requests need both edits, since
`cdiv(55, 5) = 11` is the only route to the 11th graph and `min(11, 8) = 8` hides it at the shipped
config. And four more graphs is the whole cost, not the three-to-six SPEC guessed. Tests: 87
passed in the capture/grid selection, `tests/compile/test_config.py` full-file failure set
identical to the base tree (13 CPU-environment failures on both), `ruff format --check` and
`ruff check` clean.

### 1. Why this session carries no timing claim

OPS-AGENT THE RULE 3 and session 4 6 together void a single-draw n7 timing column: four shipped
boots of one tree on one night spanned 20.74% of ms per emitted token, 19.49% of sust agg and
14.77% of win avg, because tokens per cycle follow the acceptance the salt drew. This night has
one draw per cell. It therefore reads residents, preempts, TTFT (0.49% spread on the same evidence,
so a 2% move is a move), calls per second, the census share, pool and boot seconds, plus the
correctness instruments. `0004-session5.sh` has no control pair and no `session_validity`
function, because there is no timing verdict to protect.

### 2. Verdict (i): the grid change costs the shipped shape nothing

U1 is the shipped boot at C7 (salt 167340), U2 the arm B boot at the same shape (salt 167341).

| read | U1 shipped | U2 arm B |
|---|---|---|
| boot seconds | 185 | 189 |
| pool tokens | 5,340,298 | 5,322,388 (-0.335%) |
| decode grid | `[1..8]`, FULL 8/8, PIECEWISE 23/23 | `[1..8,10,11,12]`, FULL 11/11, PIECEWISE 24/24 |
| preemptions in cell | 0 | 0 |
| TTFT mean s | 264.9 | 265.2 (+0.11%) |
| TTFT distribution s | min 229.4, med 251.2, max 312.7 | min 230.0, med 250.2, max 313.3 |
| no-op share at plateau | not counted (no counter on the shipped tree) | 0.500 |
| forwards per s, all-decode window | 46.3 | 46.2 |
| cycle ms, all-decode window | 43.23 | 43.17 |
| tok/cycle | 28.3 | 33.4 |
| acc / match / bg | 4.67 / 71% / 0 | 4.95 / 100 / 0 |
| needles | ok=9 bad=0, cold baseline 3/3 | ok=9 bad=0, cold baseline 3/3 |
| accept_window | not run | MEAN 4.995, n=3 |

`C7-GATE` printed `C7-UNCHANGED`. The forward rate, the cycle wall, the TTFT distribution and the
preempt count are the same on both boots, and the token-per-cycle difference is the salt's
acceptance (4.67 against 4.95), which is the content term session 4 6 named. What arm B does cost
is 17,910 KV tokens (0.335% of the pool) and 4 s of boot. That pool move is outside the 0.3% boot
band SPEC 3 set, so `GATE-WARN` fired on it and it is recorded here rather than smoothed: SPEC's
own estimate was -0.1 to -0.2% for 3-6 captures, and 4 captures cost a third of one percent.

Arm B is not dead as a shipped-config change. Its price is a fraction of a percent of pool and its
C7 behavior is identical.

### 3. Verdict (ii): eleven stay resident, and the empty slots go away

The fills math first, since the session brief and SPEC disagreed. `bench.py:582` computes
`depth = int((ctx - decode) * pct / 100 * 0.99)`, so `--fills 40 --concurrency 11` is 394,104
tokens each and 4,335,562 in total, 0.815 of the 5,322,388 pool. SPEC 2's 11 x 395k = 4.35 M is
right and the preemption regime the brief sketched belongs to `--fills 67` (11 x 660k = 7.27 M,
which no pool here admits). So the C11 question is not whether the pool thrashes. It is whether
admission and the grid let eleven streams sit and run, and whether the cadence survives it.

| read | value |
|---|---|
| residents, all-decode samples | 11 in 31 of 69 samples; histogram `{9: 1, 10: 2, 11: 31}` |
| peak running | 11 |
| preemptions in cell | 0 |
| peak `kv_cache_usage_perc` | 0.9198 |
| TTFT s | min 128.0, median 222.7, p95 297.2, max 297.3 (mean 214.4) |
| cell wall / in-rate / out | 332.9 s / 13,024 tok/s / 45,057 tokens |
| acc / match / accwin / bg | 4.96 / 100% / 4.99 / 0 |
| all-decode window | 35.2 s at 1,172.7 tok/s |
| steps per s in window | 89.3 dispatched, of which 87.5 carry tokens |
| no-op share | 0.021 in window, 0.018 over the cell (65 zeros against 3,471 real) |
| cycle wall in window | 44.77 ms, inside the cross-night C7 band 42.23-45.34 |
| tokens per cycle | 52.5 against 33.4 at C7 on the same night |
| tokens per call that carries work | 13.4 at C11 against 16.8 at C7 |

`C11-GATE` printed `C11-KEEPS-11`. Eleven resident, zero preempts, usage 0.92, correctness
untouched. SPEC 2's own acceptance (`agg >= +3%` over a same-shape shipped draw) cannot be read,
because the shipped tree cannot serve C11 at all and one draw settles nothing under 7%; the
`C11-NOTE` line says exactly that on the record.

### 4. Verdict (iii): the census at C11, for THEORY

SPEC 1.2 said seven streams latch into two of the four slots. Session 5 watched the same engine
with eleven. The dispatched rate did not change (89.3 calls/s at C11 against 92.7 at C7, and the
cycle wall stayed in band), while the calls carrying tokens went from 46.2/s to 87.5/s. The four
slots filled up; the loop did not speed
up. That is the direct measurement of the concurrency term SPEC 1.6 left open, and it is the
mechanism behind the memo's first line: the no-op call was never wasted time, it was an unfilled
slot, and only more streams can fill it.

### 5. Correctness gates on both experiment boots

| gate | read | verdict |
|---|---|---|
| needles on U1 and on U2, after their cells | ok=9 bad=0 and cold baseline 3/3 on both boots | PASS |
| accept_window on the arm B boot | MEAN 4.995 n=3, warm pass 67.7 s | PASS, inside the 4.90 band |
| C11 in-cell correctness columns | match 100%, acc 4.96, bg 0, preempts 0, usage 0.92 | PASS |
| patch-9 pin / block geometry | `Setting attention block size to 3232` and the groups line byte-identical between U1, U2 and the restore boot | PASS, and R5 answered: the `8` in `kv cache group sizes (3232, 3232, 3232, 3232, 8, 3232)` does not track `max_num_seqs` |
| boot gates | `max_num_batched_tokens': 9728`, `speculative_config=SpeculativeConfig(method='mtp'`, counter metric present on U2 and absent on both shipped boots | PASS |
| edit landed, two ways | boot log `'max_num_seqs': 12` and `'decode_cudagraph_capture_request_sizes': [1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12]`, plus `--max-num-seqs 12` in the serving argv | PASS |
| experiment isolation | `align_env_lines=0`, `probe_env_lines=0`, `profile_route_lines=0` on all three boots, no drop-in directory at any point | PASS |
| engine health | 3 boots, 0 ERROR and 0 Traceback lines after every banner, bootmark identical inside all three cells | PASS |
| production at the end | `bb199515da` / tree `c76a5004b9`, unit active, health 200, pool 5,340,298, grid back to `[1..8]`, `serve_matches_backup=yes`, `dropin=none`, `last_good` on the shipped pair | PASS |

### 6. Measurement failures of this session

1. Two bugs in `residency`, found after the run by reading the recorded CSVs. The insertion sort
   ended with `v[j] = t` instead of `v[j + 1] = t`, and `mode_run` was taken as `v[1]`, the
   smallest key, not the argmax of the histogram. So the `residency` column in `rows.tsv` and the
   `C11-GATE` line printed a histogram in the wrong order and a mode that was really the maximum.
   Both are fixed in the committed script, and the stub now checks them on a synthetic
   nine-and-eleven resident file. Every count in section 3 comes from
   `0004-session5-analyze.py` over the recorded `pool-167342.csv`, which computes the argmax
   correctly and returns 11 with 31 of 69 samples, so verdict (ii) does not move.
2. `c7_gate` compared `prompt_tokens_each` for exact equality and printed `same_shape=NO` on two
   cells of the same shape. The two salts differ by one stream seed, which changes the tokenized
   length by 5 tokens out of 660k. The comparison now allows 0.1%.
3. The session brief's C11 demand figure (11 x 662k = 7.28 M over a 5.34 M pool) is the fills-67
   size. At the SPEC recipe of `--fills 40` the demand is 0.815 of pool, so this night could not
   have produced the preemption collapse the brief asked about, and did not need to.
4. The shipped baseline cell drew `match` 71% with acc 4.67, under SPEC 3's valid-cell rule of
   `match = 100`. Session 4's same-tree controls drew 98, 100, 87 and 90 on four boots, so this
   column is content, and needles passed 9/9 on that same boot. Since the cell's job was the
   TTFT and preempt baseline, and neither moved, the verdict stands, and the gate reads the
   arm's own row for `match`.
5. SPEC 2 arm B estimated 3-6 new captures, pool -0.1 to -0.2%, and boot +30-60 s. Measured: 4
   captures, -0.335% pool, +4 s. The pool estimate was too generous by roughly a factor of two
   and the boot estimate too pessimistic by an order of magnitude.

### 7. Verdicts, and closure

1. Verdict (i): the grid change costs the shipped C7 shape nothing that a count can see. Arm B
   survives as a config change with a 0.335% pool price.
2. Verdict (ii): arm B is not closed. Admission and the grid hold 11 residents with 0 preempts and
   unchanged correctness, and the cadence readout says those 11 streams occupy all four pipeline
   slots (no-op share 0.021 against 0.500 at C7).
3. Verdict (iii): the concurrency term, which was SPEC 1.6's last open term, is on the record. See
   section 4 and the closure memo.
4. Campaign: CLOSED. A, C and D are dead, E is settled, B passed its count gates and asks a
   capacity question rather than a cadence one. The remaining ranked levers, the protocol note and
   the upstream notes are in the closure memo at the top of this file.

### 8. Artifacts

Box, `/home/vllm/stacks/qwen38-fn/`: `logs/session5/` (`STATUS.log`, `pre.txt`,
`deploy-{U1,U2,restore}.log`, `boot-{U1,U2,restore,selftest-boot}.txt`,
`n7-{167340,167341}.log`, `c11-167342.log`, `cell-{167340,167341,167342}.json`,
`pool-{167340,167341,167342}.csv` with the 5 s counters, `rows.tsv`, `needles-{U1,U2}.log`,
`accwin-U2.log`, `serve-4x-1m.sh.orig`, `fetch.log`, `session5.tgz`), plus
`logs/session5-driver.log` with `.pid` and `.rc`, and `logs/session5-selftest.log` with its own
pair. Runner: `benchmark-run/0004-session5.sh`, modes `--selftest`, `--cellstub`,
`--boots <list of U1,U2,U3>`; config edit file `patchset/serve-4x-1m.sh`, restored from the
recorded backup and verified byte-identical.

Local: `logs/smoke-container/session5/` (the box directory, fetched), and the committed
`benchmark/experiments/0004-session5.sh` plus `0004-session5-analyze.py`. Lab tree
`/home/gab/test/wt-armb` (`armB-lab`), bundle `/tmp/0004-armB-lab.bundle` on both hosts. Box run
1902 s, exit 0, three deploys of 185, 189 and 186 s.
