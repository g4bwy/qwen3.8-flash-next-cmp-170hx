# 0004: un-split step spec (follows 0002 FINDINGS)

Status: arms E, A and C have run on the box (nights 1-3 of section 4 went out of order, C first).
Results live in `0004-unsplit-step-FINDINGS.md`; where this file and the findings disagree, the
findings win, and the corrections are marked as measured there or here. The design text below is
kept as the pre-registered prediction. Goal: cut bytes and wall per
n7 decode cycle at concurrency 7-11 on PP=4. Inputs: `0002-n7-diagnostic-FINDINGS.md`,
THEORY.md Amendment 2026-12-03, code read at `wt-rebase-1202` (branch `qwen38-pp-631cab71e6`,
tip `bb199515da`). Line numbers below are that tree. FINDINGS cites the container build's
numbering (`scheduler.py:635-640` = here `:827-831`). Recon R7 closes that offset.

Facts the arms build on (0002): cycle = 4 calls, census `0:0 2:10 0:0 5:25`, `phi` 1.867,
`w` 42.98 ms, `g` 855 GB/s, `U_cycle` 147.3, `T` = 34.8 emitted tokens per cycle, split-cycle
closure `g·phi·w` = 68.6 GB vs model 66.9 GB (+2.5%).

## 1. Mechanism

### 1.1 The 4-call period, and why one decode of one stream costs four calls

| step | code |
|---|---|
| stagger = pp_size (CUDA cannot disable it, only XPU can set 1) | `vllm/v1/core/sched/async_scheduler.py:14-16` |
| every scheduled decode re-arms its fence | `async_scheduler.py:55`: `next_decode_eligible_step = current_step + decode_stagger` |
| one increment per `schedule()` call | `vllm/v1/core/sched/scheduler.py:736` |
| the gate | `scheduler.py:827-831`: skip the request until its fence expires |

With PP=4 a stream decodes once per 4 calls. The period is not a scheduler accident and no launch
flag reaches it: `decode_stagger` has no config field. Only the cadence code itself (arm C) can
change which calls a stream may decode on.

### 1.2 (a) Why 7 streams sit in 2 of 4 slots

Each request's slot is its last-decode step mod 4. Rule: `async_scheduler.py:55` re-arms fence =
step+4, so a request that first decodes on step s decodes forever on steps s, s+4, s+8: the phase
is frozen once set. The census gap of 2 between the groups (2:10 at slot 1, 5:25 at slot 3) says
the streams sit in two phase classes, 5 and 2, and the other two classes hold nobody.

What can seed the seed, checked against config:

| candidate | code | binds at C7? |
|---|---|---|
| `--max-num-seqs 8` (admission) | `scheduler.py:149`, wait-loop break `:1107`, assert `:1711` | no. 7 < 8 |
| per-call token cap 9728 | `scheduler.py:157-161, 761, 852-854`. Flag appended by launcher (`OPS-AGENT.md:40`) | no. 35 rows << 9728 |
| block-alloc `break` in the running loop | `scheduler.py:1003-1015` | possible transient at usage 0.885. FINDINGS Q1. One miss pushes that stream to the next slot, forever |
| staggered first decodes after chunked prefill | prefill never sets a fence (`async_scheduler.py:31-32`), so each stream's first decode step = its last chunk step + 1 | yes, and this alone can spread phases |
| async arrival grouping | queue order only changes FCFS position, not phase | no |

Answer: the pp cadence makes one decode of one stream cost 4 calls regardless of anything else.
25/10 is not a scheduler split of a 7-stream batch. The batch was never together. Phases came
from prefill-completion timing (plus possibly one block-pressure break) and the re-arm rule froze
them. Max_num_seqs and the token cap do not bind at C7. Nothing re-aligns phases, so the split is
absorbing: request churn re-draws phases but never concentrates them.

### 1.3 Census math, reproducible from config

- period = `decode_stagger` = pp_size = 4.
- rows per decode request = 1 + 4 = 5 (MTP-4. The lattice note at `serve-4x-1m.sh:179-181` states
  rows are multiples of 5).
- phases {5 streams @ r, 2 streams @ r+2} -> call rows = `5x5=25`, `2x5=10`, `0`, `0`, matching
  annotations `generation_5(25)`, `generation_2(10)`, `generation_0(0)` x2 (`vllm/v1/worker/gpu_worker.py:1471-1513` builds them).
- 2 empty classes -> 2.1 no-op annotations per cycle (b2 read: 2.1). c1 null is the same law with
  one stream: 1 real + 3.4 no-ops per step.
- `phi` = sum of rank busy / w = (19.39+18.36+18.96+23.53)/42.98 = 80.24/42.98 = 1.867.

### 1.4 (b) What a 5.15 ms no-op call is

- Why it is dispatched at all: the idle-skip is off while any decode awaits the cadence
  (`scheduler.py:1856-1861` + `_has_decode_awaiting_cadence` `:3464-3470`), so `should_schedule()`
  stays true and `core.py:798-805` sends a zero-token `SchedulerOutput`. The engine may not skip
  it: the worker ring reserves one slot per `execute_model` and pops one per call
  (`vllm/v1/worker/gpu/pp_utils.py:78-88, 214-224`), so a skipped call would misalign every later
  sampled-token delivery.
- What runs inside it: engine serialize + dispatch to 4 worker processes. Worker entry
  (`gpu_worker.py:1526-1566`, `vllm/v1/worker/gpu/model_runner.py:1872-1895`): prior-send waits,
  draft-handler begin_step, ring pop plus `postprocess_sampled` of the decode that happened 4
  steps earlier, request-state bookkeeping, staged block-table writes, then the zero-token early
  return (`:1890-1895`). Engine side adds `time.sleep(0.001)` per non-executing iteration
  (`vllm/v1/engine/core.py:1943-1944`).
- 5.15 ms is the host span seen under CUPTI (b2 open Q6: never seen unprofiled). Recon R1 reads
  the existing traces for its children, R2 times the cadence without the profiler.

### 1.5 (c) Which knobs can move the 25/10/0/0 split

| knob | reach | verdict |
|---|---|---|
| `--async-scheduling-depth` (`vllm/config/scheduler.py:280`, default 2, min 2. CLI `vllm/engine/arg_utils.py:1850`) | `max_concurrent_batches = pp + depth - 1` (`vllm/config/vllm.py:654-661`) = batch queue 5 -> 6 (`vllm/v1/engine/core.py:233-239`) | overlaps host work. Cannot change phases. depth=1 is rejected by `ge=2`. The sync toggle `--no-async-scheduling` (`vllm.py:1801-1840`) is the only way off the fence, and it drops the fill that pays for the fence |
| `--max-num-seqs` (`serve-4x-1m.sh:239`) | admission (`scheduler.py:1107`) + decode grid = request counts `min(cdiv(s,5), mns)` (`vllm.py:2880-2887`) + handler buffers (`pp_utils.py:93`) | inert at C7 (7 < 8). Opens C9-11. The `(3232, 3232, 3232, 3232, 8, 3232)` line prints KV group token spans (`vllm/v1/core/kv_cache_utils.py:905-908`): the `8` is one group's block geometry, not max_num_seqs. Gate: it must not move when mns moves |
| per-call token cap (`--max-num-batched-tokens 9728`) | upper bound only (`scheduler.py:761`) | can split a call, never merge. Far from binding at 35 rows. Dead lever |
| cadence code | everything above | the only unifier. Arm C |

### 1.6 The model every prediction uses

`w = B / (g·phi)` with `B = F·9.668 + 1.830·N + 0.23596·sum(U)` per cycle, F = real forwards,
N = streams. Constants: g = 855 GB/s (session 2 read 796 on the same shape, so treat g as a
796-855 band and take it from the same night), U(5)=26, U(10)=68.05, U(25)=79.2, U(35)=85 +/- 7 (>= U(25),
sharing keeps rising. Random at 35 rows is 255.3, and the measured ratio falls 0.75 -> 0.41).
Today: F=2, B = 66.9 GB. Unified (C): F=1, B = 41.4-44.2 GB. Spread (4 real calls): F=4,
B = 38.67+12.81+0.236·~230 = ~105.8 GB = 3.04 GB/token vs today 1.92: rejected on paper, no boot.

Measured, 0004 session 3, and it breaks the model's use here: U(35) = 122.07 per layer over 100
probe drains (locality ratio 0.481 against 253.7 random, U(15)=89.34, U(5)=33.60), so the merged
cycle is B = 51.3 GB rather than 41.4-44.2, and its wall measured 46.05-47.84 ms against controls
at 42.02-46.04 ms. w did not follow B. At C7 the cycle wall is not set by bytes per cycle, so no
byte-cut lever pays there; see FINDINGS session 3 4.

Every term is measured now (0004 session 4 census boot, shipped cadence, 100 drains per class):
U(25) = 110.40 and U(10) = 57.84, so the split is B = 71.85 GB per cycle and the merge's prize is
28.6% of those bytes rather than the 34 to 38% first modeled. The locality ladder against uniform
random reads 0.84 at 5 rows, 0.63 at 10, 0.55 at 25 and 0.481 at 35. See FINDINGS session 4 3.

## 2. Arms

One change per arm. All arms reuse the campaign-b2 pattern (section 3).

### Arm E: probe-only boot, no profiler (closes FINDINGS Q3)

| item | value |
|---|---|
| change | deploy `eb63822b5` (probe tree), `VLLM_MOE_UNION_PROBE=1` on the unit env, PROF unset, no `--profiler-config` |
| prediction | agg within 2% of same-day shipped controls (probe = 24 launches vs ~2500). The -5.5% of b2 was then the profiler |
| recipe | control (shipped, boot 1) -> candidate (boot 2) -> control (shipped, boot 3), n7 dec 4096, salts 167301/302/303 |
| acceptance | candidate >= 0.97 x min(controls): probe stays ON for census boots. 0.95-0.97: probe ON only where U is the deliverable. < 0.95: probe OFF everywhere, U from kernel bound |
| also this boot | R2: no-op cadence without CUPTI (metrics row-rate), free on the same boot |
| box-minutes | 55 (3 boots) |

### Arm A: async_scheduling_depth sweep (launch flag only, cheapest structural test)

| arm | flag | queue | predicted census | predicted phi | predicted w | predicted agg vs C2 873.5 |
|---|---|---:|---|---|---|---|
| A-0 | (default) 2 | 5 | `0 10 0 25` | 1.867 | 42.98 | baseline |
| A-1 | 3 | 6 | `0 10 0 25` (phases not touched by depth) | 1.87-1.95 | 41.5-43.5 | -1%..+4% (expected FAIL of +3%) |
| A-2 | 4 | 7 | same | same | same as A-1 | only if A-1 moved |
| A-x | `--no-async-scheduling` (proxy for "depth 1", the field rejects 1) | 4 (sync) | 1 real 35-row call per emitted batch, 1-3 empties, structure uncertain | 1.0-1.5 | 33-53 ms | -25%..+5%. Falsifier only, never a candidate |

Acceptance: +3% floor over both controls. The real deliverable is the census: if depth 3 changes
the split, section 1.2 is wrong and arm C is re-scoped first. Rollback: remove the appended flag
from the launcher line. Restore deploy. Box-minutes: 60 (2 boots + 1 falsifier draw if time).

### Arm B: max_num_seqs raise (flag + capture-grid change)

- Exact change: appended `--max-num-seqs 12` on the launcher line, plus `55` added to the legacy
  `cudagraph_capture_sizes` list (`serve-4x-1m.sh:192). The list drives both grids (derivation
  `vllm.py:2877-2887`), and 11 requests enter the decode grid only via cdiv(55,5)=11.
- Grid result: decode request counts {1..8} -> {1..8,10,11,12}. Token shapes = n x 5 plus the
  draft-pass n x 1 (`vllm.py:2901-2913`). 3-6 new captures -> pool -0.1..0.2% (lattice reference:
  7 captures cost 0.2%), boot +30-60 s of capture time. Gate: boot <= 400 s still applies.
- Boot-log watch: `kv cache group sizes (3232, 3232, 3232, 3232, 8, 3232)` byte-identical (also
  the patch-9 pin gate, `results.md:5484`), `Setting attention block size to 3232`,
  `max_num_batched_tokens': 9728`, `GPU KV cache size:` within 0.3% of 5,337,313-5,340,298.
- Patch-9 pin interaction: none expected. The pin fixes block geometry, and max_num_seqs moves
  batch geometry. The
  group-sizes line is the proof, read before any cell.
- Cells: n7 C7 (prediction: census and agg identical to control. A PASS of the mechanism, not a
  win), then C11 at `--fills 40` (11 x 395k = 4.35 M = 0.82 pool usage. Prediction: 11 resident,
  phases spread ~4+4+3 -> census `4:20 0:0 4:20 3:15`, phi 2.2-2.6, B ~102 GB/cycle of 54.7 tok,
  w 49-55 ms, agg 1000-1120. The shipped-tree control at C11 caps running at 8 and stalls waiting).
- Acceptance: C7 leg is a check, no gate. C11 leg: agg >= +3% over the same-shape shipped draw.
- Rollback: launcher line restore, then deploy last_good.
- Box-minutes: 70 (2 boots, 3 cells).

Measured, 0004 session 5 (`armB-lab` f2139a137f = counter tree plus two CPU grid tests, the two
launcher-config edits, judged on counts only): the lattice has no list to patch in `vllm.py`, the
list is `serve-4x-1m.sh:192` and the derivation at `:2877-2887` hides the entry whenever
`min(cdiv(55,5), max_num_seqs)` lands below it, so 11 requests need BOTH edits and 4 extra graphs
are the whole cost. Estimates corrected: pool -0.335% (not -0.1..0.2%), boot +4 s (not +30-60 s).
The C11 fills math is 394,104 each and 4.34 M total, 0.815 of pool, so no preemption regime
arises: the C7 leg read preempts 0 and TTFT +0.11% against the shipped boot, and the C11 leg held
11 residents with 0 preempts, usage 0.92, match 100 and acc 4.96 while the no-op share fell 0.500
to 0.021 and tok/cycle rose 33.4 to 52.5 at 44.77 ms. Acceptance `agg >= +3%` is unreadable (the
shipped tree cannot serve C11 and one draw settles nothing below ~7%), so the arm passes on counts
and poses a capacity question. The `n7 C7 census identical` prediction is confirmed. FINDINGS
session 5 2 to 4; the `phases spread ~4+4+3, phi 2.2-2.6, agg 1000-1120` prediction is not tested
(it needs the probe, and this night ran none).

### Arm C: cadence experiment patch (the unifier, if E and A leave the split standing)

- Patch, env gate `VLLM_PP_PHASE_ALIGN=1` (default 0 = byte-identical tree; session 3 shipped the
  gate under this shorter name and did not export `experiments/0004-arm-c-phase-align.patch`, see
  FINDINGS session 3 6). 20 code lines: the helper `AsyncScheduler._next_decode_eligible_step`
  plus its call in `__init__` and at `async_scheduler.py:55`, and 6 in `vllm/envs.py`:
  `next_decode_eligible_step = ((current_step + 2 * step - 1) // step) * step` with `step =
  self.decode_stagger`, that is, round `current_step + step` up to the next multiple of 4. The
  fence keeps the >= pp_size spacing the worker ring requires (`pp_utils.py:78-88`) and every
  request converges to one global slot within one decode. Experiment branch only, no production
  claim.
- Prediction C7 (census half measured TRUE, wall half FALSE, see FINDINGS session 3 3 and 4):
  within one decode per stream all 7 join one class: census `0:0 0:0 0:0 7:35`,
  F=1, B = 41.4-44.2 GB, U(35) counted directly (the drain period has to be odd, or the drain
  samples one class only: 0004 session 2 4, fixed in session 3), phi 1.45-1.75, w 29-34 ms, agg
  1020-1200 (design expectation +25%, the FINDINGS quarter-wall anchor). Closure must hold:
  |g·phi·w / B_model - 1| <= 10%. Measured: census yes (no-op share 0.750, rows=35 drains only),
  B = 51.3 GB with U(35)=122.07, w = 46.05-47.84 ms, implied phi 1.28-1.37.
- Also run c1 null (salt 1808xx) on the same boot: expect 1 real + 3 no-ops, phi ~1.0, unchanged.
- Failure watch: a ring violation fails loudly (engine hang or NCCL timeout in minutes). Acceptance
  must stay 4.9-5.0 with match 100. TTFT within control band.
- Acceptance order: census gate first (>= 90% of cycles match `0 0 0 35`), then +3% over both
  controls. A standing split with a dead patch voids the draw. Do not take timing rows until the
  census gate passes.
- Rollback trigger: any boot error, engine death, or acc < 4.6 -> deploy `state/last_good`.
- Box-minutes: 75 (deploy + boot + profiled census + timing draw + c1 null + restore control).

### Arm D: no-op call cost reduction

- Step 0 (no box): parse the 8 saved b2 traces for the children of the `generation_0(0)` spans.
  Split 5.15 ms into RPC, ring postprocess, block-table/state ops, sleep, NCCL wait. Sets the
  patch scope and the serialization factor h (how much of the no-op sits on the wall).
- D1 patch (1 line): skip the `time.sleep(0.001)` (`core.py:1943-1944`) when the batch queue is
  non-empty. D2 patch (~15 lines, env gate `VLLM_PP_IDLE_FAST_STEP=1`): worker fast path for
  zero-token steps: ring pop/reserve and return before the annotation, draft handler, and state
  loops. Both live on the same experiment branch as C, separate gates.
- Prediction: e = 5.15 -> 2.0-3.5 ms. Wall saving per cycle = 2·(5.15 - e)·h. h=1: w 37.7-40.0,
  agg +7..+14%, phi 2.0-2.15. h=0: nothing, which is itself the answer to b2 Q6 and moves all
  effort to C.
- Recipe: standalone at C7 (depth 2), profiled census on the same boot. Then stacked on C.
- Acceptance: +3% over both controls standalone, or beats C alone when stacked.
- Box-minutes: 50.

Measured, 0004 session 4, D1 only (`armD1-lab`, no env gate, C7 at dec 4096): the dispatched-call
rate is the pacing readout and it did not move. 93.1 calls/s and 42.98 ms per cycle against session 2's
unpatched counter boot at 92.94 calls/s and 43.04 ms, no-op share still 0.500, and 1.8% worse than the
one content-matched control of the night. That is the `h=0` branch of the prediction above: a 1 ms
yield inside a 10.7 ms dispatch slot is absorbed by the pipeline instead of added to the wall. D1 is
dead as a lever and harmless as a patch (needles 9/9, match 100, acc 4.94, pool unchanged). The sleep
itself is still not counted anywhere, so the number skipped is unknown. FINDINGS session 4 4.

## 3. Measurement recipe (all arms)

- Runner: clone `0002-campaign-b2.sh` to `0004-campaign.sh`, box-resident (OPS-AGENT rule 5).
  Keep: STATUS.log, bootmark (MainPID + ActiveEnter + `kv_cache_size_tokens`), idle gate
  (running=0 and waiting=0 held 10 s), ARM_CAP 620 s, flush cap 420 s, NO-ARM guard.
- One profiled window per boot, never two (FINDINGS Q8.5: the engine died after a second arm).
  Window: `--profiler-config '{"profiler":"torch","torch_profiler_dir":"...","torch_profiler_with_stack":false,"ignore_frontend":true,"max_iterations":45}'`,
  passed last on the launch line. Arm rule: `POST /start_profile` only after `running` reaches
  target with prompt-token delta 0. Never arm inside prefill.
- Cell shapes: n7 = `bench.py --ctx 1000000 --fills 67 --concurrency 7 --decode 4096`,
  C11 = `--fills 40 --concurrency 11 --decode 4096`, c1 null = `phase_probe.py` 1808xx dec 1024.
- Salts (reserved): n7 family 167301+ (E 301-305, A 311-315, B 321-325, D 331-335, C 341-345),
  nulls 180801+. One timing draw per boot. A retry takes the next salt and is census-only.
- Valid cell: bg=0, preempt=0, match=100, acc >= 4.6, usage < 0.98, BOOTMARK-SAME across the draw.
- Day validity (the b2 void lesson): two shipped controls on separate boots bracket the night.
  Control-pair drift must be < 2% before any timing arm is trusted. If drift >= 2%, the timing
  arms of that night are void, census/phi/U/boot-log reads stand, and the night becomes a band
  re-anchor. Do not judge against the stale 880-935 band when the controls of that day sit outside it.
- Acceptance: candidate beats both controls AND by >= +3%. Reads come from
  `0002-n7-diagnostic-analyze.py` (census, phi, w) and `0002-n7-diag-u.py` (U), closure per 1.6.
- Rollback: record `cat state/last_good` before the night. Restore by `deploy <sha>` (never
  `rollback` after a promotion, OPS-AGENT). Delete every drop-in and launcher-line edit before the
  restore deploy, and run `reset-failed` before any start that follows a failed start. Abort the
  night on:
  boot > 400 s, unit failed, any ERROR after the banner, pool bootmark move mid-arm, engine death.

## 4. Night order (2 h budget) and decision tree

| night | arms | boots | est. min |
|---|---|---:|---:|
| 1 | R1 (offline) + R7 (deploy-time diff) + E (+R2 on the candidate boot) | 3 | 55 |
| 2 | A (depth 3, census + timing. A-x falsifier if time) + controls | 3 | 60 |
| 3 | B (mns 12: C7 check + C11 feasibility. R5 at boot gate) | 2-3 | 70 |
| 4 | C (phase-align: census gate, timing, c1 null) | 3 | 75 |
| 5 | D standalone or C+D stack, n5/n8/n11 lattice, restore + THEORY.md update | 3 | 60 |

```
E: probe within 3%?  yes -> probe ON for census boots.  no -> probe OFF, U = kernel bound
A: census changed AND +3%?  yes -> depth is structural here: fix d3, rerun B/C at d3
   census unchanged (expected) -> phase latch confirmed -> C stays on the plan
B: C7 census unchanged (expected) -> confirms 1.2. If it CHANGED: n5/n8 lattice before C
   C11 running hits 11 with preempt=0?  no -> pool/admission work precedes C11 claims
C: census `0 0 0 35`?  no -> stop, re-read the ring invariant, no timing draws
   yes and +3% over both -> winner: night 5 runs C+D stack, then a productionization review
   yes but flat -> no-ops serialize (h~1): night 5 runs D, then re-measures C+D
D: standalone +3%?  yes -> D gates ON by default on later boots.  no -> D only if C needs it
   measured 0004 s4: no, the call rate is unchanged (42.98 ms per cycle against 43.04 unpatched), and
   C is closed, so D needs nothing. D is out, and arm B at C11 is the last box option.
```

## 5. Open questions, resolved as recon steps inside arms (not a campaign)

| # | question | step | when |
|---|---|---|---|
| R1 | what fills the 5.15 ms no-op span | parse children of `generation_0(0)` spans in the existing b2 traces | night 1, offline |
| R2 | does the no-op exist without CUPTI (b2 Q6) | metrics `vllm:iteration_tokens_total` rate vs wall on the E candidate boot | night 1, free |
| R3 | does the queue really reach 6 | `VLLM_LOGGING_LEVEL=DEBUG` drop-in, grep `Batch queue is enabled with size 6` (`core.py:238`) | night 2, A boot |
| R4 | does depth 3 keep the placeholder accounting correct | acc 4.9-5.0, match 100, preempt 0 on the A draws | night 2, gate |
| R5 | is the groups-line `8` independent of max_num_seqs | boot-log gate before any B cell | night 3 |
| R6 | is the 5+2 seeded at first decode or by a block break (b2 Q1) | DEBUG schedule lines during a fresh n7 ramp on the A census boot. n5/n8 cells night 5 | night 2/5 |
| R7 | container-tree line offset (FINDINGS `:635-640` vs `:827-831`) | `git -C $V/vllm diff bb199515da -- vllm/v1/core/sched/scheduler.py` at first deploy, no boot | night 1 pre-flight |

Out of scope here: productionizing arm C (upstream discussion belongs elsewhere), U(25) drain parity
change (only if night 3 shows C7 class mix), and the expert-locality lever.

Update, 0004 session 4: the U(25) and U(10) terms are measured, and the expert-locality lever is
answered rather than deferred. Batching by affinity lowers sum U, and arm C already took the largest
such cut on the table (20.6 GB per cycle) with the wall rising. FINDINGS session 4 3 and 8.
