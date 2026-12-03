# 0002: n7 diagnostic FINDINGS (campaign b2, run 2026-12-03)

Spec: `0002-n7-diagnostic-SPEC.md`. Runner: `0002-campaign-b2.sh`, box-resident, DONE at
12:37:12 UTC with production restored. Reads below are from candidate boot#3
(`qwen38-fn`, container `inference`, MainPID 55246, up 12:03:24 UTC, tree `eb63822b5`
= dev95 `bb199515da` + the env-gated union probe, `VLLM_MOE_UNION_PROBE=1`, `PROF=1`,
`max_iterations: 45`, pool 5,337,313, block 3232, MTP-4, int8 hop on, `error_lines=0`).

## 0. Headline

The n7 step the model is built on does not exist. A 7-stream cycle is **four** engine calls:
two real decode forwards, one of 25 rows (5 requests) and one of 10 rows (2 requests), plus two
no-op calls of 5.1 ms host time each. Cycle wall 42.98 ms against the 37.19 ms assumed in
THEORY.md §4. `phi` = 1.867 cards computing against 1.005 in the same-boot single-stream null.
`U` = 68.0 distinct experts per layer-step at 10 rows and about 79 at 25 rows, so 147 per cycle,
against 206.5 (or 255.3 exact) for random routing over 35 rows. Byte closure per cycle lands at
+2.5% once the cycle is charged **two** copies of the shared read instead of one.

Both rival models are partly right and both are wrong about the structure, so this is the
§1.1 third outcome ("the byte model itself is wrong") with the culprit named. The §1.1 decision
table's fifth row (`phi >= 1.25` and `U <= 130`, "both") is the closest pre-registered read.

## 1. Step structure (new, predicted by neither model)

From the four `user_annotation` step spans in the n7 window (`execute_context_0(0)_generation_N(T)`
from `vllm/v1/worker/gpu_worker.py:1138-1151`), one rank, 45 profiler iterations:

```
0:0  2:10  0:0  5:25  0:0  2:10  0:0  5:25 ...   (period 4 calls, 2.1 no-ops per cycle)
```

The cadence is not a scheduler accident. `vllm/v1/core/sched/scheduler.py:635-640` skips a
request until `pp_size` calls have passed since its last decode ("V2+PP+async: enforce
`pp_size` steps between same-req decodes to match worker-side sampled-tokens broadcast slot
ring cadence"). With PP=4 that is a 4-call period. The 7 streams latched into two of the four
slots (5 and 2), so each cycle pays two full forwards. The single-stream null shows the same
rule from the other side: 1 real step per 4 calls, 3.4 no-ops per step.

Independent corroboration that the split is the steady state and not a profiler artifact: every
accepted probe drain inside the n7 cell reports `rows=10` (192 drains, 4 ranks), no drain in the
whole `current.log` (boots 1 to 3, all n7 cells) ever reported `rows=25` or `rows=35`, and the
trace cycle predicts 34.8 tokens / 42.98 ms = 809 tok/s against the cell's measured 825.3.

Consequence: the fixed read (dense 7.484 + `lm_head` 1.271 + draft 0.913 = 9.668 GB) is paid
twice per emitted 34.8 tokens, and about 10.8 ms of every 43 ms cycle is two no-op calls.

## 2. phi, duty, skew (`0002-n7-diagnostic-analyze.py`, SPEC 6.2 recipe)

Busy = union of `kernel`/`gpu_memcpy`/`gpu_memset` intervals clipped to the window, NCCL kernels
over 2 ms dropped as wait spin. Same profiler settings, same boot, 4 ranks.

| window | cycles | wall per cycle | r0 | r1 | r2 | r3 | phi | skew | rank-0 idle |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| n7 (167201) | 9 | 42.98 ms | 19.39 | 18.36 | 18.96 | 23.53 | **1.867** | 1.282 | 23.59 ms |
| c1cal null (180701) | 4 | 50.80 ms (2 steps) | 10.75 | 10.62 | 11.59 | 18.10 | **1.005** | 1.705 | 40.05 ms |

(busy in ms-card per cycle; duty per rank = 0.451 / 0.427 / 0.441 / 0.547 at n7 and
0.212 / 0.209 / 0.228 / 0.356 at c1, i.e. 4 x duty = phi, as in SPEC 1.1 (d).)

Discriminator: `phi_n7 - phi_c1cal` = 1.867 - 1.005 = **+0.862**, against the 0.25 gate. The null
sits at 1.005, so CUPTI inflated the per-kernel durations almost not at all in this capture: the
c1 wall per step from the trace is 25.4 ms against the 23.4 ms implied by the 207 tok/s anchor,
+8.5%, and `phi` is a ratio so it cancels. Pipeline fill at n7 is real. Rank 3 is the critical
stage at both cells (it carries `lm_head`, the draft head and the smallest partition, 11 layers).

The rank-0 idle is not a submission stall: 2.1 no-op annotations per cycle carry 5.15 ms of host
span each (10.7 ms, 25% of the cycle), and the rest is pipeline wait, visible as 42-59 ms/cycle of
NCCL broadcast kernels longer than 2 ms.

## 3. U, counted (`0002-n7-diag-u.py`, probe)

`U` = distinct experts per layer per layer-step, accepted drains only (`counts == rows x topk`,
`topk=10`). Joined from the exit dumps plus the boot's `MOE-UNION` lines.

| rows | drains | mean per layer | p50 | p90 | layer-min p50 | layer-max p50 | random | ratio |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 (n7 window) | 192 | **68.05** | 68.6 | 75.2 | 58 | 77 | 90.8 | 0.75 |
| 5 (c1cal window) | 8 | **26.07** | 27.1 | 28.0 | 21 | 33 | 47.7 | 0.55 |
| 5 (boot-wide) | 3668 | 32.95 | 32.9 | 38.2 | 26 | 41 | 47.7 | 0.69 |
| 25 (n7 window) | 0 | not sampled | - | - | - | - | 193 | - |
| 9728 (prefill) | 52 | 445.73 | 474.5 | 489.1 | 441 | 488 | ~512 | 0.87 |
| 9696 (prefill) | 16 | 458.49 | 481.8 | 500.6 | 450 | 495 | ~512 | 0.89 |

`U(25 rows)` = 79.2 by the grouped-expert bound. Rank 0 is the aligned stage, and its
`humming` + `moe` busy is 4.18 ms per 10-row forward and 4.85 ms per 25-row forward over 13
layers: 321 us and 373 us per layer-step, `U'` = 79 and 92. The probe/count ratio at 10 rows is
79/68.05 = 1.16, inside the SPEC's 25% band, so the same factor gives `U(25)` = 92/1.16 = 79.
The 25-row class is never counted because the probe drains every 32 calls and the call pattern
has period 4, so the drain always lands on the same slot. Per emitted token the read is
`U_cycle` = 68.05 + 79.2 = **147.3** per layer, 7,070 expert reads per cycle, 34.8 GB.

Outliers, adjudicated. Every `U` above 200 belongs to a prefill drain. The 498, 508 and 511
maxima are the first accepted drain of boot#3 (rank 0, local layers 0, 1, 2, `step=32`,
12:06:20, `rows=9696`, 96,960 assignments), so they are a full chunk of 512 experts, not noise.
The per-layer join that shows this is index based and needs `--join` with the filter at the boot
start; the pooled per-layer list gives `U(10 rows)` mean 67.4, p50 68, p90 78 over 1,296
layer-samples, which agrees with the 68.05 above.
The SPEC 9 deviation-2 worry is real but class-specific: decoding `counts_b64` shows expert 0,
the column that `-1` padding ids clamp into, takes 8.8 to 502 assignments in prefill drains where
uniform routing predicts 80 to 190, and nonzero in 100% of them. In decode drains it takes 0.04
to 0.34 against a 0.10 to 0.20 expectation and is nonzero in 0 to 32% of them. So the decode
`U` figures above need no padding subtraction; prefill `U` carries one spurious expert per
layer-step.

## 4. g and the closure

`g` = dense bytes / that rank's `gemm-bf16` busy, per cycle (SPEC 1, 6.3). Rank 3's numerator also
carries `lm_head` and the draft, otherwise its rate reads a false 376 GB/s.

| window | r0 | r1 | r2 | r3 | mean |
|---|---:|---:|---:|---:|---:|
| n7 | 836 | 887 | 843 | 855 | **855 GB/s** |
| c1cal | 866 | 917 | 835 | (890)* | 873 GB/s |

\* rank 3 corrected the same way. The 1330 GB/s ceiling does not hold in situ under the 200 W
contract on this mix. It confirms the 895-912 GB/s c1 figure, and answers THEORY.md §11 flags 4
and 5 with a measured number: 855-873 GB/s.

Closure per 7-stream cycle, `g x phi x w` against the byte model:

| term | GB |
|---|---:|
| measured `g . phi . w` = 855 GB/s x 1.867 x 42.98 ms | **68.6** |
| shared read x 2 forwards | 19.34 |
| per-stream (GDN + index + window) x 7 streams | 12.81 |
| experts, 0.23596 x 147.3 | 34.76 |
| model, split-cycle | **66.9** |
| residual | **+2.5%** |
| model, SPEC 0 form (22.48 + 0.23596 U, one forward) | 57.2 |
| residual against that | +19.8% |
| `U` implied if one forward per cycle were assumed | 195.4 |

The un-split form only closes if you believe `U` = 195 per layer-step. The probe measured 68 and
79, and the missing 9.67 GB is the second forward's fixed read. Nothing here needs the §1.1
candidate list (GDN state term, fp8-to-bf16 expert widening, PLE gather). As a check on method,
the same recipe on the c1 null gives 25.5 ms-card x 873 GB/s = 22.3 GB per step against the 21.37 GB
of THEORY.md §3.2, +4%.

## 5. Controls and the cost of the instrument

| arm | salt | tree | probe | profiler | decode | agg tok/s | acc | match | preempt | bg | in tok/s |
|---|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| history (167107) | 167107 | dev95 shipped | no | no | 1024 | 920.7 | 4.88 | 100% | 0 | 0 | 14,910 |
| history (167108) | 167108 | dev95 shipped | no | no | 1024 | 905.4 | 4.80 | 100% | 0 | 0 | 16,926 |
| A0 / C0 | 167111 | dev95 shipped | no | no | 1024 | 848.9 | 4.86 | 100% | 0 | 0 | 14,079 |
| repeat, void | 167118 | dev95 shipped | no | no | 1024 | 957.1 | 4.81 | 96% | 0 | 0 | 14,924 |
| A1 candidate | 167201 | eb63822b5 | yes | yes, 45 iters | 4096 | **825.3** | 4.97 | 100% | 0 | 0 | 12,859 |
| A2 / C2 | 167203 | bb199515da | no | no | 4096 | **873.5** | 4.97 | 100% | 0 | 0 | 13,360 |

* Control drift C0 to C2 = **+2.9%**, inside the 3% line. Acceptance is stable at 4.86 to 4.97
  and `bg` and preemptions are 0 everywhere, so the box behaved.
* Both shipped controls read below the 880-935 band of record, and the day's in-rates (12.9-14.1k)
  are below the band's 14.7-16.9k. Formally that voids the timing arms under SPEC 5.
* Treatment effect A1 vs C2 (identical shape, dec 4096) = **-5.5%**. That is above the 3% line,
  but A1 carried the profiler window as well as the probe, so the probe is not indicted on its
  own; the SPEC's 5% candidate gate is also failed. `phi` and `U` are unaffected: they are
  internal to the boot, and the trace's own cycle wall predicts 809 tok/s against 825.3 measured.
* 167118 is void as a control: same boot as C0 three minutes later, and its tail match fell to
  96%, the documented repeat-draw overlap trap.
* C1-candidate row and the n7 window agree: `phi` 1.867, and the probe-off control C2 differs
  from A1 only in the instrument and 5.5% of rate.

## 6. Verdict and what it unlocks

Against the SPEC 1.1 prediction table: `phi` says A (1.867, and the fill term the A column asked
for), `U` says B (68 to 79 per step, far below the 114 to 255 range), and the step wall says
neither (43 ms per cycle at 2 forwards, not 37 ms at 1). `w - sum(O_r)` for rank 0 is 23.6 ms,
but it is cadence no-ops plus pipeline wait, so B2 is rejected: per-rank duty is 0.43-0.55, not
0.17-0.19. Registering the verdict as **mixed, row 5 plus a new structural term**:

* Real fill. The c1 "wall = sum of stages" law is a single-stream law (its own null reads 1.005),
  and the box is at 1.87 of 4 cards, so the 4-card ceiling is not retired and 913 is not the
  practical ceiling. `--async-scheduling-depth` and `--max-num-seqs` do enter the lever list, and
  so does anything that shortens a call, since the cycle is 4 calls wide.
* Small union. THEORY.md §4's random-union column retires: measured `U(N)` is 33 at 5 rows, 68 at
  10 rows, about 79 at 25 rows. Cross-stream routing shares experts 1.3 to 2.4 times harder than
  random, and the sharing per row falls as the batch grows, so the expert-locality lever the SPEC
  §6.3 opened is partly already taken.
* The dominant new lever is the split: one 35-row forward per cadence period instead of 25 + 10
  removes 9.67 GB per cycle and about 5 ms of no-op, roughly a quarter of the cycle wall.
* int8-dense (gap 1) gains weight rather than losing it, because the fixed read is paid twice per
  emitted batch.
* Per-stream terms stay on the list: 12.81 GB per cycle, 19% of measured bytes.

## 7. Artifacts

Box, `/home/vllm/stacks/qwen38-fn/`:
`logs/campaign-b2/` (`STATUS.log` to `DONE`, `driver.log` + `.pid` + `.rc`, `cell-167201.json`,
`cell-167203.json`, `n7-167201.log`, `n7-167203.log`, `c1cal-180701.log`, `c1cal-180702.log`,
`candidate-boot.txt`, `selftest-boot.txt`, `restore.log`, `restore-check.txt`,
`traces-before-*.txt`, `traces-new-*.txt`, `probe-after-{selftest,n7,c1cal}/moe-union-rank0..3.json`);
`logs/prof/` windows `*1796300653/656/659/661*` (n7) and `*1796300802/815/816/820*` (c1cal);
`/tmp/moe-union-rank0..3.json` (boot#3 exit dumps, 12:24).

Local, `logs/smoke-container/`:
`n7diag-b2/prof/` all 8 window traces, byte sizes equal to the box;
`n7diag-b2/campaign-b2/` the box campaign directory;
`n7diag-b2/tmp-dumps/` the 4 `/tmp` probe dumps;
`n7diag-b2/box-current-moe-union.log` 8,185 `MOE-UNION` lines recovered from `logs/current.log`
(boots 1 to 3), the substitute for the campaign's zero-length probe slices;
`n7-diag-167111.json`, `n7-diag-167118.json`, `n7-diag-c0{,b}.log`, `n7-diag-c1.log`,
`n7-diag-b2c1.log`, `n7-diag-*-pool.csv`, `n7-diag-cells.jsonl` (controls and the earlier arms);
`n7diag-boot1/`, `n7diag-boot2/` (earlier windows, see 8).
Scripts: `benchmark/experiments/0002-n7-diagnostic-analyze.py`,
`benchmark/experiments/0002-n7-diag-u.py`.

Not salvageable or not needed:
`probe-after-n7/probe-slice.log` and `probe-after-c1cal/probe-slice.log` are 0 bytes on the box
(a later `grab_probe` and a log rotation cleared them); recovered from `current.log` instead.
`cell-180701.json` never existed: the c1cal cell died 9 s after its arm (endpoint refused), rc=1,
and its retry NO-ARMed at once. boot#1 has no rank-3 trace, and boot#2's rank-3 trace is truncated
(9,383,118 bytes of 40,249,960; the tar read "file changed as we read it"). Neither matters:
both windows are prefill-mixed (`execute_context_2(3232)_generation_1(5)` and `_3(15)` census),
that is, armed inside prefill, which SPEC 3/P3 forbids, and they are kept only as process evidence.

## 8. Open questions

1. Why did the 7 streams latch as 5 + 2 rather than 7 + 0? The break candidate is the block
   allocation guard in the running-request loop (`new_blocks is None: break`,
   `vllm/v1/core/sched/scheduler.py:744-746` region) hitting the first decode step after the
   last prefill chunk, at pool usage 0.885. Cheapest test: repeat the n7 window at `--fills 30`
   and read the annotation census; if the cycle becomes one real call, the latch is pressure.
   Second test: n5 and n8 cells, to see whether the group sizes follow the latch.
2. `U(25 rows)` is derived from kernel time, not counted. Make the drain cadence odd (33 calls)
   or drain on both parities, and the 25-row class becomes a direct measurement.
3. The probe's standalone cost is unresolved (A1 carried profiler and probe together, -5.5%).
   Needs a probe-on, profiler-off cell at dec 4096 on a fresh boot, bracketed by shipped draws.
4. Both shipped controls today read below the 880-935 band with prefill in-rates 4 to 12% under
   the band's. Before the next n7 claim, re-certify the band or record the ambient offset.
5. The engine went away 9 s after the c1cal arm (12:26:50 refused, unit restarted 12:27:46),
   before the campaign's restore. The window's data is complete (45 annotations, 4 traces), but a
   second arm on one boot may be unsafe: the export path plus `VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS`
   is the suspect. Do not re-arm twice on a boot without reading this again.
6. The 5.15 ms no-op call span appears in both windows (5.15 n7, 5.08 c1cal) and dominates the
   c1 wall (3.4 no-ops per step). It has only ever been seen under the profiler. Non-profiled
   confirmation is worth one cheap cell.
