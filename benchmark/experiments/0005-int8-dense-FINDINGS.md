# 0005 int8 dense lane: findings

Follows `0005-int8-dense-SPEC.md`. Every number here is from the box
(10.0.3.245, `qwen38-fn`, 4x CMP 170HX, 200 W cap) unless stated otherwise.

## Session A (2026-12-04, box-resident `0005-session-A.sh`)

Five fires, 12 campaign boots, about 117 box-minutes, and the exit trap
verified production every time:

| fire | content | box-min |
|---|---|---|
| 1 | R005-A: B1..B6 counter tip + C1 on B1/B3/B5, B7 shipped | 74 |
| 2 | ARM0: A1 identity boot and canary cell, A2 T2 boot (gate aborted) | 18 |
| 3-5 | ARM0: three pricing boots on the arm1 tree, the last two after harness fixes | 25 |

Refs verified before any boot, on the box, against the SPEC: shipped
`bb199515da` tree `c76a5004b9`, counter tip `55caef5ca1` tree `2245512fb5`,
arm1-lab tip `79ed7854fd` tree `3b647f6c8b`. The counter tip was already on the
box, so only the arm1 bundle crossed. Final state: shipped, `last_good` shipped,
no drop-in, health 200, no counter metric, `arm=0 min_m=1`, 0 requests.

### 1. R005-A anchor table (n7 C7, salt 167401, `--decode 4096`, one draw per boot)

| boot | tree | cycle ms | tok/cycle | gen tok/s | calls/s | no-op share | TTFT s | in-rate | win | sust | acc | match | bg | preempt |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B1 | counter | 44.88 | 33.9 | 754.9 | 89.1 | 0.500 | 265.2 | 12,961 | 59.2 | 802 | 4.69 | 86 | 0 | 0 |
| B2 | counter | 42.91 | 33.1 | 771.1 | 93.2 | 0.500 | 263.6 | 13,080 | 58.4 | 850 | 4.75 | 86 | 0 | 0 |
| B3 | counter | 42.20 | 34.7 | 821.3 | 94.8 | 0.500 | 264.8 | 13,285 | 61.7 | 853 | 4.95 | 100 | 0 | 0 |
| B4 | counter | 45.07 | 34.5 | 765.3 | 88.7 | 0.500 | 265.9 | 13,065 | 59.4 | 797 | 4.82 | 86 | 0 | 0 |
| B5 | counter | 44.44 | 32.8 | 739.0 | 90.0 | 0.500 | 265.5 | 13,001 | 57.3 | 785 | 4.81 | 86 | 0 | 0 |
| B6 | counter | 46.76 | 34.3 | 733.1 | 85.5 | 0.500 | 265.3 | 13,033 | 57.1 | 781 | 4.79 | 80 | 0 | 0 |
| B7 | shipped | 41.89 | 35.0 | 834.4 | absent | absent | 264.6 | 13,295 | 62.0 | 871 | 4.96 | 100 | 0 | 0 |

Cold C1 (salt 180901, `--fills 100 --concurrency 1 --decode 4096`): B1 cycle
24.50 ms, TTFT 67.2 s, in-rate 11,242, acc 4.94; B5 cycle 24.93 ms, TTFT
67.5 s, in-rate 11,182, acc 4.91. B3-c1 is VOID on the SPEC 4.3 rule
(`acc_len=1.03`, match 64, in-rate 6,282 at preempts 0 and bg 0): one cold 988k
prefill whose drafter accepted nothing. It is content, not the machine, and it
shows the accept-collapse lottery can hit a cold cell on any boot.

Carrier branch taken (SPEC 3.1): B1 read 44.88 ms, inside the shipped band
42.23-45.34, so the counter carrier is free and **arms stay on the counter
tip**. B7 on shipped read 41.89 ms on the same salt, inside the same cloud.

Pool was 5,340,298 tokens on all seven boots, boot cost 185-189 s, error lines
0, no CUPTI route on any boot, no drop-in on any boot of this phase.

### 2. Kill switch: STOP-NOTICE

`sigma.json` (`n7.cycle_ms` over B1..B6, 10,000-resample bootstrap of the median):

| quantity | value |
|---|---|
| control median | 44.66 ms |
| cloud lo / hi | 42.20 / 46.76 ms |
| spread | **10.21%** against a 4.0% gate |
| bootstrap 95% CI | [42.555, 45.915], half-width 3.762% |
| draws kept in the matched class | 6 of 6 (tok/cycle median 34.1, all within 4%) |

Six boots, one tree, one salt, one night, and the plateau cycle ms spans 10.2%.
SPEC 6.4 closes this out: *"the campaign has no test at any arm count. That
outcome is a stop, and the next spec is about the instrument."* Verdict:
**STOP-NOTICE. No arm may be judged on cell timing.**

What the cloud is made of, since it matters for the next spec:

- The structure is perfectly stable. The plateau no-op share is 0.500 on all six
  boots (spread 0.000%), pool identical, boot cost identical.
- The phase reads are tight: TTFT spread 0.87%, cell wall 2.5%, in-rate 2.6%.
- The rate reads are wide: calls/s spread 11.1%, gen tok/s 13.2%, sust 10.9%,
  win 8.3%, and they move together with tok/cycle (6.4%). `cycleC` is
  `4000 / calls_per_s` of one 5-second sample, so it inherits that sample's
  noise, and nothing in the cell averages it.
- Cross-check on the one CSV that survived per boot: integrating the whole
  30.2 s all-decode run of A1 gives 43.03 ms, while its single-sample read gave
  41.87 ms. A single 5 s sample mis-reads that boot by 2.7%.
- Salt 167401 reused across boots did NOT reduce the spread to the level the
  arm-1 prediction needs (-4.3%): the re-anchor bills the machine, not the
  content.

Per-metric medians, CIs and half-widths: `logs/smoke-container/0005A/sigma.json`.

### 3. Thresholds for later arms, as the SPEC formula gives them

From `sigma.json`, `beats_controls_thresholds`:

1. `tok/cycle` within 5% of the control median 34.1, else the draw is content
   and reads as a count only.
2. An arm beats controls on plateau cycle ms only if the cut exceeds the CI
   half-width **3.762%** over the B1..B6 cloud. No extra floor is bolted on.
3. `win avg`, `sust agg`, ms per emitted token: reported, never gate.
4. Counts (residents, preempts, no-op share, pool, boot seconds, match, bg)
   stay single-draw usable.

These numbers are only meaningful after the instrument is fixed: the cloud
spread (10.21%) is larger than the half-width (3.76%), so the CI understates
what one boot can do. Read rule 2 together with rule 5 of this section: the
stop-notice is the gate.

### 4. ARM0, the kernel pricing (the real product; CUDA graph replay, median of 11 rounds of 20)

On the arm1 tree (`79ed7854fd`, tree verified, identity boot `P`, endpoint idle,
outside any cell, one job, card 3). `r` is bf16 time divided by int8 time.
`t2` prices `cutlass_scaled_mm` on a twin it was handed, which is what tier T2
pays. `t0` prices `scaled_int8_quant` plus the same GEMM, which is what T0 and
T1 pay.

| site | layers | r at M=5 | 10 | 25 | 35 | r weighted M<=35 | t0 weighted M<=35 | 128 | 512 | 2048 | 9728 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `in_proj_qkvz` 16384x2560 | 36 | 1.21 | 1.17 | 1.36 | 1.28 | **1.251** | 1.16 | 1.27 | 1.55 | 1.52 | 1.54 |
| `qkv_proj` 13952x2560 | 12 | 1.49 | 1.49 | 1.37 | 1.26 | **1.397** | 1.33 | 1.27 | 1.46 | 1.51 | 1.52 |
| `gate_up_proj` 1280x2560 | 48 | 1.32 | 1.21 | 1.11 | 0.77 | **1.063** | 0.92 | 1.09 | 1.59 | 1.69 | 1.61 |
| `out_proj` 2560x6144 | 36 | 1.79 | 1.90 | 1.76 | 1.07 | **1.566** | 1.50 | 1.35 | 1.22 | 1.99 | 1.69 |
| `o_proj` 2560x6144 | 12 | 1.83 | 1.91 | 1.75 | 1.07 | **1.573** | 1.50 | 1.31 | 1.21 | 1.98 | 1.67 |

The `t0 weighted M<=35` column is what patch 13 built: quant plus GEMM. It is
below 1 on `gate_up_proj` (0.92), which is 48 of the 147 claimed GEMMs, and it
is the arithmetic behind that attempt's -2.3% against a -12.7% model.

- `o_proj` is context only: SPEC 7 leaves it bf16, no producer can emit its twin.
- One standalone `scaled_int8_quant` costs 4.76-4.86 us at every decode row
  class, and 53-123 us at 9728 rows. Against a 12-66 us GEMM that is the
  SPEC 1.3 story confirmed on this box: the launch, not the bytes.
- The bf16 baseline is not starved: at M=5 it streams weight at 528-1276 GB/s
  (in_proj 1276, out_proj 975, gate_up 528), so these ratios are not a win
  against a throttled opponent.
- The 35-row class is where int8 stops paying on every shape (0.77-1.28).
  SPEC 5.2 flagged that the captured lattice serves 5, 10, 25 and 35 rows at
  C7. At 35 rows the arm is at break-even or worse on the two most valuable
  families.
- NO-GO check (SPEC 6.4 first bullet, r below 1.15 on two or more shapes at
  the served classes): the answer depends on how the rule is read, and both
  readings are on the record. One shape per row class, taking each shape's
  weighted r over M = 5, 10, 25, 35: only `gate_up_proj` is below 1.15 (1.063),
  so the rule does not fire. Counting the shape and class pairs that fall below
  1.15: `gate_up_proj` at 25 and 35 rows (1.11, 0.77) and `out_proj` at 35 rows
  (1.07), which is two shapes, so the rule fires. The decision below does not
  rest on it.

Producer twins, the two section 7 deltas, us per call:

| op | M=5 | 10 | 25 | 35 | what it replaces at M<=35 |
|---|---|---|---|---|---|
| `hc_gate_mix` plain | 4.86 | 4.81 | 4.81 | 4.81 | today's kernel |
| `hc_gate_mix` EMIT_INT8 | 7.01 | 7.01 | 7.27 | 7.32 | delta +2.15 to +2.51 us |
| quant of that row, alone | 4.86 | 4.81 | 4.81 | 4.76 | the T1 alternative |
| net vs plain+quant | -27.9% | -27.1% | -24.5% | -23.5% | **the hc twin pays for itself** |
| served gated norm | 4.97 | 4.86 | 4.86 | 4.81 | `fla_rms_norm_gated` |
| gated norm + quant | 6.04 | 6.35 | 6.61 | 6.91 | the T1 alternative |
| gated norm with twin | 32.05 | 33.02 | 33.74 | 33.79 | **delta +27 to +29 us: 6.4x the op, 5.3x the pair** |

- Both producer outputs and both twins are contiguous at every row class, so
  patch 13's 93 staging copies were never a stride problem: SPEC 5.6's open
  question closes as "the copy is a no-op on these producers", and `x.contiguous()`
  in the T0 path costs nothing beyond its launch.
- `hc_gate_mix` in emit mode costs +2.3 us per call and saves a 4.8 us quant:
  the T2 design is right on that producer.
- The GDN gated-norm twin is wrong as built. It launches `num_tokens` programs
  (5 at M=5) and each program loops over all 48 heads twice, so the card is
  nearly idle and the kernel costs 32 us against the 4.9 us norm it rides. It
  is not a second store from the same program at that grid; on this shape it is
  a serial row reduction.
- Repeat: the pricing is steady across the three pricing boots. Weighted
  `gate_up_proj` r read 1.049, 1.041, 1.063, and the 35-row class reproduced its
  collapse each time (0.806, 0.777, 0.774). `out_proj` at 35 rows read 1.077,
  1.078, 1.072. Kernel time is repeatable here in a way the cell numbers are not.

### 5. Arm 1 prediction recomputed on the measured numbers

SPEC 7 predicted dw = -1.89 ms (-4.3%) at r = 1.4 with 5.286 GB claimable and
zero twin cost. Plugging in what arm 0 measured (`sigma.json`
`arm1_prediction_from_measured_r`):

| input | value |
|---|---|
| r, decode classes, wired shapes, weighted by bf16 time | **1.333** |
| r, prefill classes, wired shapes, weighted | 1.555 |
| claimable dense per real call | 5.286 GB |
| GEMM saving at C7 (2 real calls per cycle) | 1.654 ms of wall |
| `hc_gate_mix` twin cost, 96 calls per real step | +2.329 us per call, 0.224 card-ms |
| gated-norm twin cost, 36 calls per real step | +28.518 us per call, 1.027 card-ms |
| twin cost per cycle at phi 1.867 | **1.339 ms of wall** |
| predicted dw at C7, as the tree stands | **-0.315 ms, -0.72%** |
| predicted dw, gated-norm twin rewritten to cost like the hc twin | -1.325 ms, -3.03% |
| predicted dw, out_proj left bf16 (hc twins only) | -0.926 ms, -2.12% |
| predicted dstep at c1, as the tree stands | -3.49% |

### 6. GO / NO-GO

Per SPEC 6.4 and SPEC 3.2, reading arm 0 and R005-A together:

- **Arm 1: NO-GO as built.** Two independent reasons. First the instrument:
  the control cloud is 10.21% wide and `beats controls` needs a cut above
  3.76%, while the as-built prediction is -0.72%. No draw can decide this.
  Second the kernel: the gated-norm twin eats 62% of the GEMM prize before any
  cell is run.
- Arm 1 is also not shippable yet for a reason arm 0 did not price: on the box
  the T2 boot **wired zero of its 147 claimed GEMMs** (section 7).
- Arm 2 and arm 3: not reachable this campaign. Their increments (0.49 ms and
  0.38 ms at r = 1.45/1.50) sit inside the same dead instrument, and arm 2
  carries the `lm_head` quality burden for a prize that is now smaller.
- What is worth doing next, in order: (1) fix the instrument, (2) fix the two
  kernel-side defects named below, (3) re-price, and only then (4) boot an arm.

### 7. AC and census results, and the two code defects arm 0 exposed

T2 boot gates (A2, `79ed7854fd` with `arm=1 min_m=1 twin=1` from a drop-in,
restarted through `qwen38-fn deploy` on the same sha; the same-sha deploy is a
no-op checkout plus a restart, and it worked):

| check | result |
|---|---|
| eligibility claim line | present on all five enable sites: `M=1: 39 of 151`, `36 of 138` x2, `33 of 128`, draft `3 of 14` |
| claimed GEMM counts | 39/36/36/33 + MTP 3 = **147**, identical to the certified boot, so patch 7's guards did not move |
| tier T2 wiring | `producer-emitted twins wired for 0 of 33 claimed linears` (and 0 of 36, 0 of 36, 0 of 39, 0 of 3): **0 wired of 147**, SPEC 7 expects 134 |
| pool | 5,173,134, **-3.130%** against the -0.5% SPEC 5.9 gate |
| boot | 188 s, 0 error lines, 0 tracebacks, mns 8, grid [1..8], groups unchanged, no CUPTI |
| AC5 engine census | not reached: the coverage gate aborted the boot before its cell |
| identity boot A1 (env off) | clean: no claim line, counter metric present, pool unchanged, canary cell 41.87 ms at tok/cycle 34.6, no-op share 0.500, preempts 0, bg 0 |

Defect 1, the wiring. `enable_qwen4exp_dense_w8a8(self)` runs inside
`Qwen4ExpForCausalLM`, but the served model wraps that class: on the box every
`layer.prefix` is absolute (`language_model.model.layers.N.linear_attn.in_proj_qkvz`,
read straight out of `current.log`), while `_wire_int8_twins` looks its producer
up in `dict(module.named_modules())`, whose keys are relative to `module`
(`model.layers.N.attn_hyper_connection`). Every lookup misses, `armed` is 0, and
every claimed linear falls back to bf16. All five sites said so: `0 of 33`,
`0 of 36`, `0 of 36`, `0 of 39`, `0 of 3`. The CPU suite cannot catch this:
`_fake_block("model", ...)` in `test_dense_w8a8.py` builds a tree whose
`named_modules` keys and whose `prefix` attributes are the same string, so the
namespace split is invisible to it. `GatedResidual` takes a `prefix` argument and
does not keep it as an attribute, so the fix is to resolve the producer by
relative name (strip leading segments until a `named_modules` key matches) and
to add one test whose tree carries a wrapper prefix.

Defect 2, the gated-norm twin grid (section 4). One program per row with all 48
heads inside it, so at decode row classes it costs 32-34 us against the 4.9 us
kernel it rides.

Consequence for the pool: with 0 of 147 wired, the int8 weight caches are built
and never read, so the served pool pays -3.13% for nothing. SPEC 7 accepted
that cost to keep the claim counts invariant; measured at this size it is a
real production cost, and building the cache only for claimed-and-wired GEMMs
is the cheap fix.

Also recorded: production ships `VLLM_QWEN4EXP_PP_INT8_HOP=1` from
`serve-4x-1m.sh`, and `VLLM_QWEN4EXP_DENSE_W8A8=0` with `_MIN_M=1`. Any gate
that counts env *lines* instead of values fails a control boot. This session's
reader maps values (`arm=0 min_m=1`), which is what caught the A2 wiring line.

### 8. Not run, and why

- C11 leg. SPEC 3.1's R005-A run card carries C7 on six boots and C1 on three,
  and no C11. The C11 sigma is R005-B (SPEC 3.3, three boots on the arm-B
  launcher config, mns 12 and the 55 lattice entry). Skipped, and the
  ambiguity in the session brief is resolved against the run card.
- R005-A2, the shipped G3-G8 quality reference (battery, deep-context, needles,
  greedy panel, logprob fingerprint): a separate 25-min fire, not in this
  session, and still owed before any candidate reads a quality floor. The B7
  boot here was a timing-and-counts sample only.
- `accept_window`, standalone, and the G7/G8 panels on any boot.
- Any CUPTI census boot. With CUPTI off, AC5's launch count is read through
  calls/s and the no-op share; AC1 stays with the CPU launch-budget test.

### 9. Artifacts

Box: `~/stacks/qwen38-fn/logs/0005A/` (`STATUS.log`, `rows.tsv` per fire,
`boot-*.txt`, `deploy-*.log`, `pool-*.csv`, `n7-*.log`, `c1-*.log`,
`arm0-t2-*.json`, `microbench-*.log`, `sessionA.tgz`).
Local: `logs/smoke-container/0005A/`, thresholds in `sigma.json`.
Scripts: `benchmark/experiments/0005-session-A.sh`,
`0005-arm0-microbench.py`, `0005-session-A-analyze.py`. The script carries
`--selftest` and `--cellstub`; the stub runs 22 offline assertions over the
cell parse, the kill-switch classes, the AC5 verdicts, the boot gates, the
env-value mapping, and the analyzer.
