# 0002: n7 diagnostic spec (THEORY.md gap #2)

Status: the design below, plus section 9 for the probe as built. The run has not happened:
no GPU work, no container write, no endpoint load.
Target: resolve the n7 paradox in `benchmark/THEORY.md` §4 and §10 gap 2 on the qwen38-fn stack
(dev95, `10.0.3.245:8000`, PP=4, MTP-4, YaRN 4.0, 9728 chunk, int8 hop ON, block pin ON).
Method: `inference-optimisation` skill, `references/methodology.md` (interleaved controls, judge
per-step time and acceptance separately) and `references/gotchas.md`.

## 0. The number to explain

n7 cell = 7 streams at 67% fill (`--fills 67 --concurrency 7 --decode 1024`), about 662,300
tokens per stream. dev95 anchors (`README.md:324`, `logs/smoke-container/n7-r2a.log`):

| quantity | value |
|---|---:|
| sustained aggregate | 921 and 905, median **913 tok/s** (band 880-935) |
| acceptance length | 4.85-4.88 |
| step wall implied | 7 x 4.85 / 913 = **37.19 ms** |
| emitted tokens per engine step | 7 x 4.85 = **33.95** |
| in-rate / TTFT mean / wall | 14,910 tok/s / 261.7 s / 310.9 s |
| preemptions / match / bg | 0 / 100 / 0 |
| pool | 5,340,298 tokens. 7 x 662k + decode = 4.64 M, so 87% used, admission is not the limit |

Bytes per step, built from `benchmark/ceiling-inputs.json` on the same terms THEORY.md §3.2 uses:

```
shared per step   dense 7.484 + lm_head 1.271 + draft(4 passes) 0.913   =  9.668 GB
per stream        GDN 1.155 + index scan 0.549 + window read 0.126      =  1.830 GB x 7 = 12.81 GB
routed experts    U distinct per layer x 4.9158 MB x 48 layers          =  0.23596 GB x U
                                                                    non-expert total 22.48 GB
```

U is the one unknown. U(36.4) is the measured single-stream value at 5 rows. U(206.5) is the
random-routing union at N=7 in THEORY.md §4. U(255.3) is the same formula with the exact 35 rows
(7 streams x 5 rows) that a decode step carries, so the §4 column already under-states random.

## 1. The two rival models, as falsifiable predictions

Model A: **partial pipeline fill.** Consecutive engine steps overlap across the four stages, so
more than one card streams at a time. The byte model stands (U stays near random) and the serial
ceiling does not apply. This mechanism exists in the code: `vllm/config/vllm.py:655-661`
`max_concurrent_batches = pp_size + async_scheduling_depth - 1` = 5 with async scheduling on, and
`vllm/v1/engine/core.py:229-241` builds a `batch_queue` of that size whose stated purpose is
"required by pipeline parallelism to eliminate pipeline bubbles". So A is not speculation, it is a
code path that this lane has never measured.

Model B: **small cross-stream expert union.** The pipeline stays serial (one card live at a time)
and the deficit is in the byte model: the 35 rows of an n7 step share experts far more than random
routing predicts.

Observable definitions. All four are read from the candidate boot.

* `agg` = sustained aggregate tok/s from `bench.py`.
* `w` = engine step wall, from the trace step-annotation spacing (not from `agg`).
* `O_r` = compute-kernel busy time on rank r inside one step window, NCCL wait kernels excluded.
  `phi = (O_0 + O_1 + O_2 + O_3) / w` = mean number of cards computing.
* `g` = in-situ per-card read rate, measured, not assumed: `g = dense_bytes(rank r) / (dense GEMM
  busy on rank r)`. This is the same route that produced the 895-907 GB/s c1 figure.
* `U` = distinct experts per layer per step, counted directly by the probe in §3.2.

### 1.1 Prediction table

Constants: 1330 GB/s ceiling, 895-912 GB/s c1 in-situ rate, partition 13/12/12/11, rank 3 also
holds `lm_head` 1.271 + draft 0.913 GB.

| # | observable | Model A (fill, U ~ 206) | Model B1 (serial, U = 114) | Model B2 (serial at c1 rate, U = 46) |
|---|---|---:|---:|---:|
| (a) | `agg` tok/s | 913 needs `phi` = 1.44. Ceiling 2,496, so up to 2.7x head room | 913 is 100% of the serial ceiling | 913 is 100% of the serial ceiling |
| (a) | step bytes | 71.2 GB | 49.4 GB | 33.3 GB |
| (a) | bytes x `phi` closure `g . O / w` | 1,330 GB/s x 1.44 = 1,915 GB/s box total | 1,328 GB/s box total | 896 GB/s box total |
| (b) | step wall `w` | 37.19 ms, and step rate rises with in-flight depth | 37.19 ms, cannot go below `bytes/g` | 37.19 ms |
| (b) | wall distribution | narrow, and `phi` > 1.2 in more than half the windows. Two steps are inside the window together | tight, `phi` in 0.9-1.1 | wide, bimodal: a 12 ms host bubble per step shows as a second mode, because only 25 ms of the 37 ms is card work |
| (c) | `U` per layer per step, 35 rows | 170-255 (near random) | about 114, i.e. 3.1 rows per expert-block | about 46, barely above the 36.4 of one stream's 5 rows |
| (c) | grouped-expert kernel us per layer-step (`U` x 4.06 us at 1212 GB/s) | 690-1,035 us | about 462 us | about 187 us |
| (d) | `O_r` ms (r0, r1, r2, r3) | 14.1, 13.0, 13.0, 13.5 | 9.6, 8.9, 8.9, 9.8 | 6.3, 5.9, 5.9, 7.0 at `g`=1330, or 9.4, 8.7, 8.7, 10.4 at `g`=895 |
| (d) | per-rank duty `O_r / w` | 35-38% each | 24-26% each | 17-19% each |
| (d) | skew max/min | 1.08 | 1.10 | 1.18, rank 3 critical |

The discriminator is `phi`, and it is not the byte identity. `phi` comes from kernel timestamps
alone. Then `U` from the direct count must satisfy `g . phi . w = 22.48 + 0.23596 U`, which is the
closure check. Three outcomes matter:

* `phi > 1.25` and `U >= 170`: A confirmed.
* `phi <= 1.1` and `U <= 130`: B confirmed. `g` then says B1 or B2.
* anything else: the byte model itself is wrong (candidates: the §11 flag 1 GDN state term, an
  fp8-to-bf16 expert widening that doubles expert bytes, or the unmodelled PLE gather in flag 10),
  and that is a better result than either model.

One confound is designed out, not measured out. CUPTI inflates per-kernel durations more than it
inflates idle gaps, so `phi` is biased upward under the profiler. The c1 anatomy proved that
(21.6 ms cadence became 25.5 ms). Fix: profile a single-stream window in the same boot with the
same profiler settings. c1 is serial by the §3.1 argument, so its `phi_c1` is the profiler's floor.
The A verdict requires `phi_n7 - phi_c1 >= 0.25`.

## 2. Why the cheap non-boot routes cannot settle it

Recorded so nobody re-walks them.

1. `/metrics` has no step-duration histogram. `vllm:iteration_tokens_total`
   (`vllm/v1/metrics/loggers.py:901`) gives rows per step, which confirms 35 but says nothing about
   overlap. `nvidia-smi` GPU-Util is dead as a load signal on these cards (spin kernels read 100%
   at idle, `step-anatomy-instrumentation` note).
2. `--enable-return-routed-experts` is refused at PP > 1 by `vllm/config/vllm.py:1322-1327`. The
   upstream route to expert IDs is closed on this lane by a config guard.
3. `experiments/0015-moe-fanout-probe.patch` (`VLLM_MOE_FANOUT_PROBE`) cannot answer this. Its own
   commit message is explicit that decode forwards are captured, so `select_experts` never runs in
   Python at replay, and it infers the count from sliding windows of 5 adjacent rows inside
   *prefill* forwards. That measures within-a-stream adjacency (the 36.4 number). It cannot see a
   35-row cross-stream decode batch. Re-homing it buys nothing here.
4. Upstream expert-stats (`--enable-expert-stats`, `GET /experts`) is not in this tree and costs a
   prefill pass per step. Its per-step D2H design is however the pattern the probe below borrows.

## 3. The instrument

### 3.1 Existing surfaces (no code)

| surface | how it is armed | what it answers |
|---|---|---|
| torch profiler | `PROF=1 serve-4x-1m.sh` (`serve-4x-1m.sh:105-111`) plus `--profiler-config` with `max_iterations: 60`, `with_stack: false`, `ignore_frontend: true` | (b) step wall and its distribution, (d) `O_r` and `phi`, and the expert-kernel duration bound on (c) |
| `benchmark/phase_probe.py` | unchanged for the c1 calibration window. Needs `--fills` and `--concurrency` passthrough for the n7 window (3 lines, bench tool, not the engine) | arms `/start_profile` only after prefill is over |
| `benchmark/phase_report.py` | `--dir <prof dir>` | per-rank cadence, busy incl spin, true gap, spin ms, category rollup per rank |
| `/metrics` | `vllm-cell-gate` snapshots plus `--pool-csv` | residency, pool usage, preemptions, acceptance counters |
| the fill mechanism, stated in the log | `VLLM_LOGGING_LEVEL=DEBUG` on the candidate boot, then grep `Batch queue is enabled with size` | reads `batch_queue_size` directly (`core.py:233-239`). It is a DEBUG line, so the shipped INFO boot does not print it. Optional, since `phi` from the trace is the primary evidence either way |
| `vllm:iteration_tokens_total` | free | rows per step, confirms the 35-row decode batch shape |
| expert-kernel calibration | already measured: 148 us per layer-step at 36.4 distinct, so 4.06 us per distinct expert at 1212 GB/s | an independent (c) bound from the trace with zero new code |

The trace alone answers (a), (b), (d) and bounds (c). That is the floor version of this
experiment, and it is 20 lines short of the strongest version.

### 3.2 The one probe that is worth its risk (~20 lines, off by default)

`U` is decided by counting, not by inverting kernel time, because at 35 rows the grouped kernel
also pays per-block overhead and the inversion could be biased either way.

Gate: `VLLM_MOE_UNION_PROBE=1`. Default 0. When 0 the module returns before any allocation, so the
engine is byte-identical to dev95.

Where: `vllm/model_executor/layers/fused_moe/router/fused_moe_router.py`, in `select_experts`
(line 72), immediately after `topk_ids` is produced. The call is inside the capture region, which
is exactly what makes it visible at graph replay.

What it holds and does:

* one persistent `[local_layers, n_experts]` int16 device buffer per rank (12 or 13 x 512 x 2 B,
  about 13 KB). `local_layers` comes from the layer ids this stage owns.
* per call, in this order: zero row `layer_id`, then
  `buf[layer_id].scatter_add_(0, topk_ids.view(-1).long(), ones_int16)`. Zeroing the row of the
  layer that is about to route bounds the buffer to the current step, with no cross-step drain.
  Both kernels are static-shape, so both are capture-safe and no data-dependent shape is created
  (the `torch.bincount` trap in `expert-stats-port`).
* drain every 32nd step on the worker's existing post-step path: one non-blocking D2H of the
  13 KB into a 2-deep pinned ring with a recorded CUDA event, folded on the host later. Never a
  sync on the hot path.
* host side, per drained step and per local layer: `nonzero` count (the `U` sample), assignment
  count, and a `log_once` boot proof line `n7 union probe ACTIVE (VLLM_MOE_UNION_PROBE=1)`.
* accept a sample only when its assignment count equals `rows x topk` (350 for a full 35-row
  n7 step, 50 for the c1 window). That filter rejects samples drained mid-step, which is the
  failure mode async scheduling creates.
* log mean, p50 and p90 per layer, per rank, at `logger.info`, one line per 512 accepted samples.

Cost: about 2 small kernels per local layer per step, roughly 24 launches per rank per step
against about 2,500 compute kernels (the c1 launch census). Expect under 1%. The control arms
measure the real price, because the candidate's `agg` must stay inside 880-935 to be trusted.

## 4. Run sequence

One candidate boot. Controls bracket it per the skill rule. Salts 167111 / 167112 / 167113 are
safe at +1 spacing only because each is the first timing draw on its own boot (fresh prefix cache).
Never repeat an n7 draw on one boot at +1, that is the documented `salt+i` overlap trap.

```
# P0 pre-flight, no GPU, no load. Confirm we are on MTP dev95, not the dflash pool.
vllm-cell-gate --base-url http://10.0.3.245:8000 --skip-gate --pre-label preflight-0002
#   require: kv_cache_size_tokens = 5,340,298 (2,465,469 = dflash tree, abort)
#   require: BOOTMARK-SAME across two probes, and running = 0, waiting = 0

# P1 ARM A0, control, shipped dev95 tree (already live, no boot)
vllm-cell-gate --base-url http://10.0.3.245:8000 --attempts 12 --quiet 5 \
  --pre-label n7-0002-ctl-a --pool-csv logs/smoke-container/n7-0002-ctl-a-pool.csv \
  --post-to logs/smoke-container/n7-0002.jsonl -- \
  python3 benchmark/bench.py --base-url http://10.0.3.245:8000 --ctx 1000000 \
    --fills 67 --concurrency 7 --decode 1024 --salt 167111 \
    --json logs/smoke-container/n7-167111-0002.json

# P2 deploy the candidate tree (shipped dev95 + the 20-line probe), PROF=1 + max_iterations 60
#    transfer: git bundle master+probe -> container clone -> /home/vllm/stacks/qwen38-fn/bin/qwen38-fn deploy
#    PROF_DIR inside the container's own tree, scp the traces back afterwards
#    pre-arm check on the box: free -g, and grep -c ERROR on the post-banner slice

# P3 ARM A1, candidate n7, profiled
#    bench n7 salt 167112 under cell-gate, same shape as P1
#    when prompt-token delta == 0 and running == 7, POST /start_profile  (60 steps, self-closes)
#    never arm inside prefill: the 2026-10-25 crash came from exactly that

# P4 ARM A1b, candidate c1 null-calibration window, same boot, same profiler settings
#    phase_probe.py --salt 171100 --decode 1024   (cold 100/1). Gives phi_c1, the profiler floor.
#    run it AFTER the n7 window so the 1M prompt cannot disturb n7 admission

# P5 ARM A2, control, rollback to the shipped tree and repeat P1 at salt 167113
/home/vllm/stacks/qwen38-fn/bin/qwen38-fn rollback
```

Reads on the raw data, per arm: `bench.py` row (fill, conc, each tok, TTFT mean/p95, wall, in,
out, win avg, sust agg, acc len, preempt, match, acc win, bg) then the `tel=` line, then the
`GATE_OK` / `SUMMARY` / `BOOTMARK-SAME` pair from cell-gate, then the pool CSV.

Pool CSV schema: the current `vllm-cell-gate` sampler writes a `time,usage,running,waiting` header
and 4 fields per row. The reference file `n7-dflashb-pool.csv` carries 5 fields and no header, so it
came from an older sampler. Write the new arms with the current tool and do not assume the
reference file's column count. Use the CSV for one thing only: that `running` reached 7 and held, so
the profiled window really was 7-stream decode.

## 5. Success, failure, rollback

Valid cell, all required: `bg == 0`, `preempt == 0`, `match == 100`, `w` in 35-40 ms, pool CSV
reaches `running == 7` and holds it for at least 60% of samples while `usage` stays under 0.98,
`BOOTMARK-SAME=yes`, `acc >= 4.6`, and `agg` in 880-935 for the two controls.

Candidate accepted only if `agg(A1)` is inside 880-935 and within 5% of `min(agg(A0), agg(A2))`.
That is the probe-cost gate. If the candidate is slower by more than 5% the timing arms are void
but the `U` count still stands, because routing does not depend on step speed.

Profiler accepted only if `max_iterations` was present in the profiler config, the boot log shows
the self-stop line, and `free -g` after the window is not worse than before. Budget 60 steps:
about 2.2 s of n7 decode, which is the whole window. Do not widen it. Never arm during prefill.

Abort and do nothing else if: `boot` exceeds 400 s, `unit=failed`, any real ERROR or Traceback in
the post-banner log, the pool bootmark moves (a rollback happened mid-arm, the arm is void), or the
endpoint returns non-200 on `/metrics`. The unit's start-limit budget is consumed by each failed
boot, so any start after a failed boot must go through `restart_unit`, which runs
`systemctl --user reset-failed` first. A deploy exiting 0 proves nothing. Grep the deploy log for
`SUCCESS:` / `DEPLOY FAILED:` / `ROLLED-BACK-OK:` / `ABORT-NEEDS-HUMAN:`.

Rollback is `qwen38-fn rollback` to the recorded `last_good` (currently `bb199515da`), then re-run
the health poll. Proven three times on this container (2026-12-03 drills). Production stays
single-tenant during the run: the endpoint also serves this host's agent traffic, which is why the
`bg` column is a gate rather than a note.

## 6. Analysis recipe

Pull, in this order:

1. From `phase_report.py` on the fresh candidate traces (check `ls -la --time-style=+%m-%d_%H:%M`
   first and use only this window's four `*rank*.pt.trace.json*` files, the stale-trace trap is on
   record): per-rank `period_ms`, `busy_ms`, `gap_ms`, `spin_ms`, and the category table for
   `humming` + `moe`.
2. Recompute `phi` yourself rather than trusting the printed budgets. `phase_report.py:145-158`
   divides whole-capture GPU time by the counted step number, which over-attributes the tail
   (recorded at results.md:3592). Clip every kernel to `[step_i, step_i+1]`, drop NCCL kernels over
   2 ms (the `WAITER_US` split already exists), then `phi = sum_r clipped_busy / w`. Do the same
   on the c1 window to get `phi_c1`.
3. `g` from the dense column: `7.484 x l_r/48` GB over rank r's `gemm-bf16` busy. Compare with the
   895-912 GB/s c1 figure.
4. `U` from the probe log: mean and p90 per layer, pooled over ranks, restricted to samples whose
   assignment count equals 350 (and the c1 window's 50).
5. Cross-check `U` against the expert-kernel bound `U' = (humming + moe us per layer-step)/4.06`.
   `U` and `U'` should agree within 25%. A large `U' / U` ratio is per-block overhead, not a bug.
6. Closure: `g . phi . w` against `22.48 + 0.23596 U`. Residual over 10% goes in the record as a
   third unexplained term, with the candidate list from §1.1.
7. Controls: median of `agg(A0)`, `agg(A2)` against `agg(A1)`. Report the drift, since drift over
   an hour can exceed the effect.

### 6.1 Decision table

| observation | conclusion | what it unlocks |
|---|---|---|
| `phi_n7 - phi_c1 >= 0.25`, `U >= 170`, closure inside 10% | A: pipeline fill is real | c1's wall = sum of stages is a single-stream law, not a box law. See §6.2 |
| `phi_n7 - phi_c1 <= 0.1`, `U <= 130`, `g >= 1200` | B1: serial, union about 114 | gap 2 mostly closes as a ceiling question. See §6.3 |
| `phi_n7 - phi_c1 <= 0.1`, `U <= 60`, `g` about 900 and `w - sum(O_r)` about 12 ms | B2: serial and host-bound, union about 46 | the n7 wall is the rank-0 host bubble, not bytes. Cheapest lever becomes the per-step host sync, then per-stream bytes |
| `phi <= 1.1` and `U >= 170` | byte model wrong | new gap. Check the fp8-to-bf16 expert widening (would halve `U` at fixed bytes), the §11 flag 1 GDN term, and the flag 10 PLE gather |
| `phi >= 1.25` and `U <= 130` | both | real fill and a small union, so the ceiling is `phi`-scaled bytes at low `U`. Recompute the whole §4 table |
| controls outside 880-935, or `bg != 0` | arm void | re-run that arm. No conclusion either way |

### 6.2 If A wins: what changes in THEORY.md

* §3.1 keeps its title but narrows its claim to one microbatch per step. Add the sentence that at
  N > 1 the `batch_queue` (`core.py:229-241`) overlaps steps and the serial sum is the N=1 law.
* §4 gains a measured `phi` column and the n7 row becomes `625 x phi`, not a 625-2,496 band. The
  `distinct experts` column becomes measured, and it must also correct the random-union formula,
  which uses 206.5 where the exact 35-row value is 255.3.
* §9 row "n7 decode aggregate" reports `phi` and the distance to the `phi`-scaled ceiling.
* §10 gap 2 stops being an unknown and becomes a scheduling list, ordered:
  1. `--async-scheduling-depth` above its default 2 (`vllm/config/scheduler.py:280`, CLI at
     `arg_utils.py:1850`). This is a pure config lever and the only knob that reaches `phi`.
  2. `--max-num-seqs 8`: with 5 steps in flight and a 5.34 M pool that admits 8 residents, the
     queue and admission interact. Untested at this cell.
  3. the per-stream terms, 12.81 GB per step (25% of B1 bytes, 18% of A bytes): hybrid state slots
     and page size, `IKD=fp8` for the index scan.
  4. prefill starvation, which the five-stream test already blamed for the residency plateau.
* §11 flags 4 and 5 get updated: flag 4 becomes measured, and `g` from this boot is the first
  answer to whether 1330 GB/s holds under the power cap.

### 6.3 If B wins: what changes in THEORY.md

* §4's random-union column is retired and replaced by a measured `U(N)` curve. The n7 ceiling
  collapses from "625 to 2,496" to about 915, so the box is already at it and the "37% of the
  four-card model" reading is a modelling error, not head room.
* §10 gap 2 is demoted, and gap 1 (10.49 GB of bf16 that need not be bf16) becomes the only large
  decode lever. The 0015 conclusion that the MoE byte axis is closed is then strengthened, because
  a small union means the grouped kernels read even fewer experts.
* New lever appears that does not exist under A: expert-locality-aware batching. If 7 streams
  already share about 114 experts, then stream affinity decides the step cost, so it becomes worth
  measuring whether a scheduler that groups correlated streams lowers `U` further. B2 with
  `U` about 46 would mean the streams nearly duplicate one stream's routing and that this lever is
  close to exhausted instead.
* §9's n7 row becomes a ceiling percentage, and the `14 ms` host-bubble finding at results.md:3669
  becomes the lead suspect for the residual gap under B2.

## 7. Box time and the GO call

| phase | minutes |
|---|---:|
| P0 pre-flight probes | 1 |
| A0 control cell (no boot, production already on dev95) | 6.5 |
| candidate deploy plus health settle | 6 |
| A1 candidate n7 cell plus 60-step profile window plus trace flush | 7.5 |
| A1b c1 calibration cell | 2.5 |
| rollback to shipped plus health settle plus A2 control cell | 11 |
| scp traces and parse | 2 |
| **full path** | **36.5** |
| **short path** (skip A2 when A1 lands inside 880-935 and A0 matches the band) | **25.5** |

Boots are the cost, not the cells: a healthy boot is 180-280 s against about 5.5 min per n7 cell.
The full path lands under 40 min with about 3 min of slack. Take the short path if the operator
wants margin, and say so in the record, because the skill prefers a candidate bracketed on both
sides.

**GO, with the short path as the default.** The question is the largest open number in THEORY.md
(913 against a 625-2,496 band), and one boot resolves it. The change under test is env-gated and
inert at its default, boots and rollback are proven on this container three times, and the only
new code is about 20 lines that cannot fail a step (the scatter and the drain stay inside a
`_drop_on_cuda_error`-style guard, matching `vllm/v1/worker/iteration_timing.py:41-50`). Keep the
lane single-tenant for the run, arm the profiler after prefill only, and do not widen the window.

Not a NO-GO reason, but worth stating: `--enable-logging-iteration-details` and
`detailed_trace_annotation` were both considered as per-step sources and both rejected. The first
needs `gpu_iteration_timing` (`vllm/config/vllm.py:631-652`), which needs the `uni` or `mp`
executor and a single API process, and its `elapsed_ms` brackets host submission as well as GPU
work. The second renames the step annotation to `execute_<tokens>_context_...` and breaks
`phase_report.py`'s `STEP_RE`. The default annotation already carries the rows-per-step count.

## 8. Inputs and artifacts

| item | path |
|---|---|
| the gap | `benchmark/THEORY.md` §4 (n7 row), §10 gap 2, §11 flags 1, 4, 5, 10 |
| byte inputs | `benchmark/ceiling-inputs.json`, `benchmark/results.md:2415` (device ceilings), `:3008-3051` (36.4 distinct experts, 1212 GB/s, 148 us per layer-step), `:3499-3541` (QSA kernel times), `:3544-3608` (spin, host bubble, tool defects), `:3669-3677` (14 ms rank-0 bubble), `:3755-3763` (never arm the profiler in prefill) |
| n7 cell records | `logs/smoke-container/n7-r2a.log` (921, salt 167107), `n7-167107-r2.json`, `n7-dflashb-pool.csv` for the sampler shape |
| serve gates | `serve-4x-1m.sh:98-111` (PROF), `:190-194` (CAPS lattice, includes 35), `:239` (`--max-num-seqs 8`) |
| tools | `benchmark/phase_probe.py`, `benchmark/phase_report.py`, toolsmith `vllm-cell-gate`, `benchmark/bench.py` |
| code paths that decide the models | `vllm/config/vllm.py:631-661`, `vllm/config/scheduler.py:275-287`, `vllm/v1/engine/core.py:229-241`, `vllm/config/vllm.py:1322-1327`, `vllm/v1/metrics/loggers.py:901-909`, `vllm/v1/worker/gpu_worker.py:1440-1513`, `vllm/model_executor/layers/fused_moe/router/fused_moe_router.py:72` |
| prior art to reuse, not to re-run | `experiments/0015-moe-fanout-probe.patch` (capture guard, sampling discipline, boot-proof line), `patchset-expert-stats` (`expert-stats-port` note: pinned ring, non-blocking D2H, never a data-dependent shape in a step) |

## 9. PROBE IMPL (as built 2026-12-03, still unrun)

Branch `n7-diag` tip `eb63822b560cc1d155647f384385e6547d0b1a7d`, tree
`87caab268a98b35ab98b7bfc6f0362d674195dd2` on base `bb199515da`. Patch
`experiments/0003-moe-union-probe.patch`, applied with `git am --keep-non-patch`.

- Gate `VLLM_MOE_UNION_PROBE=1`, default 0: no probe object, no buffer, no op. Module
  `vllm/model_executor/layers/fused_moe/moe_union_probe.py`; hooks in
  `runner/moe_runner.py` (count at the call that hands `topk_ids` to the experts, which is
  where the layer identity lives, rather than in `select_experts`) and in
  `v1/worker/gpu/model_runner.py` (drain after the forward, real steps only).
- Counter is int32 `[local_layers, 512]`, not int16: CUDA has no guaranteed int16 atomic
  add, and 24 KB per drain costs nothing. Inside the capture region, per layer: zero row,
  clamp ids into range (a padding row carries -1 and a negative index faults the device),
  one index add. No bincount, no `.item()`, no sync, static shapes.
- Cadence: one non-blocking D2H every 32 steps into a 2-deep pinned ring, folded once its
  copy event completes. A layer keeps its counts only when they equal `rows x topk`, with
  `rows` the padded row count this rank fed the model, so CUDA-graph padding is accounted
  for and the drafter's own MoE layer on the last rank drops out. A drain matching no
  layer is rejected. That is the mid-step filter, per layer rather than per sample.
- Sink, one line per accepted drain:

  ```
  MOE-UNION rank=<r> step=<n> rows=<N> topk=<k> accepted=1 distinct_total=<sum over
  layers> per_layer=<min,max,mean> layers=<ok>/<local> rejected=<n> dropped=<n>
  b64_layer=<local slot of the vector below> counts_b64=<...>
  ```

  `counts_b64` is that one layer's 512 counts, zlib plus base64, 184 to 440 chars. The
  whole matrix, the per-layer distinct counts and the accept and reject totals go to
  `/tmp/moe-union-rank<r>.json` at exit, on SIGUSR1, and every 64 accepted drains, which
  is about every 75 s of n7 decode. Boot proof lines: `n7 union probe ACTIVE` and
  `MOE-UNION rank=<r> sigusr1=armed|-`, since only the main thread may take a signal.
- Candidate boot. The variable has to reach the engine process, so put it on the launcher
  line or in the environment of the user unit that runs it; the workers inherit it.

  ```
  VLLM_MOE_UNION_PROBE=1 PROF=1 PROF_DIR=/home/vllm/stacks/qwen38-fn/logs/prof \
    ./serve-4x-1m.sh --profiler-config '{"profiler":"torch","torch_profiler_dir":"/home/vllm/stacks/qwen38-fn/logs/prof","torch_profiler_with_stack":false,"ignore_frontend":true,"max_iterations":60}'
  ```

  `PROF=1` (`serve-4x-1m.sh:105-111`) only does two things: export
  `VLLM_CUSTOM_SCOPES_FOR_PROFILING=1`, which is what puts the per-step `execute_<tokens>`
  spans in the trace, and append a `--profiler-config` with `max_iterations: 150`. Nothing
  is profiled until `POST /start_profile`, which then self-closes after that many engine
  steps. To get the 60-step window this spec budgets, pass the whole JSON last as above:
  `PROF_ARGS` expands before `"$@"`, and the later `--profiler-config` replaces the dict
  (the line 187 warning about dotted `-cc.field` flags is the same precedence rule, so
  never mix the two forms).
- CPU only so far. 11 probe tests pass, and `tests/models/qwen4_exp`,
  `tests/model_executor/layers`, `tests/test_config.py` and
  `tests/v1/core/test_kv_cache_config_builder.py` match `bb199515da` name for name: 0
  status flips, identical 150 failed and 431 skipped, plus the 11 new passes. The capture
  behaviour is argued from the ops, not measured.
