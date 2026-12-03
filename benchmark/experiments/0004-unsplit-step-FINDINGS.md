# 0004: un-split step FINDINGS

Spec: `0004-unsplit-step-SPEC.md`. Runner: `0004-arm-e.sh` (box-resident, OPS-AGENT
THE RULE 5). Trace reader: `0004-noop-anatomy.py`.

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
