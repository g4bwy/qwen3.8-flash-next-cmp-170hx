# 0005B: int8 prefill lane spec (arm P, follows 0005 FINDINGS session A)

Status: design only, written on local CPU. No box operation, no boot, no deploy went into this
file. Inputs read in full: `0005-int8-dense-SPEC.md`, `0005-int8-dense-FINDINGS.md` (session A),
`THEORY.md`, `results.md` 380-400 (the four-SM clock entry), `results.md` 1255-1335 (the first
profiled 1M prefill, the family table), `results.md` 2294-2332 (Boot B, 0016 dense W8A8, the one
live measurement of this exact arm), `results.md` 2740-2790 (patch 13 at the decode floor),
`results.md` 4413-4417 (the posture closure), `README.md` 316 and 423-431 (patch 8 and patch 9
rows), `OPS-AGENT.md`, `GOTCHAS.md`, and the session A artifacts
(`0005-session-A.sh`, `0005-arm0-microbench.py`, `0005-session-A-analyze.py`) plus the fetched
artifacts in `logs/smoke-container/0005A/` (three `arm0-t2-*.json`, `rows.tsv`, `sigma.json`, two
sampler CSVs). Code read at `55caef5ca1` (counter tip, tree `2245512fb5`) and `bb199515da` (shipped,
tree `c76a5004b9`).

One sentence of intent: session A stopped the decode arm because its prize (0.7% of the cycle)
sits inside a 10.2% instrument, and the same table of kernel prices says the prefill prize is 4.7%
of a column whose control draws land 0.45% apart. This spec designs the prefill arm, called **arm P**
below, which is the shipped quantize-per-call path plus a batch floor, with no new kernel and no
new code.

## 0. Why this arm and not arm 1

Session A's verdict on the arm-1 (tier T2, producer twins, decode floor) tree was STOP-NOTICE on the
instrument and NO-GO on the kernel, for reasons that do not reach arm P.

| 0005 finding | does it bind arm P? | why |
|---|---|---|
| control cloud 10.21% wide on C7 plateau cycle ms, CI half-width 3.762%, prediction -0.72% | no | arm P's prize is on prefill columns: TTFT cloud 0.45% (C1) and 0.87% (n7), and its decode prediction is exactly zero |
| the gated-norm twin costs +28.5 us against the 4.9 us kernel it rides (62% of the prize) | no | arm P builds no twins. The activation quant is a separate launch, and at 9728 rows it costs 1.6-9.2% of its own GEMM, measured (section 2) |
| the T2 boot wired 0 of its 147 GEMMs (absolute-vs-relative module prefix, defect 1) | no | arm P resolves nothing by module name. `enable_qwen4exp_dense_w8a8` walks `module.modules()` and swaps the method class, which is name-free |
| tier T0 was pre-registered as a predicted non-result (SPEC 4.1b) | yes, and this is the argument that overturns it | the T0 rejection is arithmetic about launches: 240 added launches at 4.58 us = 1.10 card-ms against a 1.52 card-ms prize at decode M. At M=9728 the same 147 launches are 0.67 ms against a 123.6 ms prize, 0.5%. The launch floor is fixed and the prize scales with M, so T0 is the right tier for prefill and the wrong tier for decode |

Session A's own next-steps list is the six items below. The brief calls them the session-B needs.
Four of the six are T2 work and arm P does not touch them.

| # | item, as recorded in 0005 FINDINGS | arm P needs it |
|---|---|---|
| 1 | fix the instrument (the cycle-ms estimator, section 2 of FINDINGS) | yes, as a non-regression instrument for the decode columns (section 6.1) |
| 2 | rewrite the gated-norm twin grid (32 us for a 4.9 us op) | no, no twins |
| 3 | build the int8 weight caches only where a GEMM will read them | no, and section 3.4 shows the guard cannot help this arm |
| 4 | fix the twin wiring (resolve producers by relative name, add a wrapper-prefix test) | no, no twins |
| 5 | R005-A2, the shipped G3-G8 quality reference, still owed | yes, and it is the first thing session B runs (section 5.1) |
| 6 | re-price, then boot | yes: the `t0` column at the prefill classes is in the JSON and was never transcribed, and one shape at one class is bimodal (section 6.3) |

## 1. What arm P is, and the trap in its name

Arm P is patch 7's `Qwen4ExpDenseW8A8LinearMethod` with its batch floor at or above 512 rows. The
`r_t0` column of session A's microbench prices exactly this path (one `scaled_int8_quant` of the
activation, then `cutlass_scaled_mm`), and 0005 SPEC 1.1b's replay prices its scope: 5.664 GB of
claimed dense weight per real call, 39/36/36/33 GEMMs plus the MTP layer's 3.

It is not new code. `vllm/models/qwen4_exp/nvidia/dense_w8a8.py` is byte-identical at the two
trees this campaign can boot (`55caef5ca1` and `bb199515da`, same blob hash), and `vllm/envs.py`
ships `VLLM_QWEN4EXP_DENSE_W8A8_MIN_M: int = 512`. This is the configuration README row 8 shipped
and rolled back to default-off on 2026-10-26 for posture, not for evidence (results.md 4413-4417).

**The trap.** `serve-4x-1m.sh:90` exports `VLLM_QWEN4EXP_DENSE_W8A8_MIN_M=${...:-1}`. A drop-in that
sets only `VLLM_QWEN4EXP_DENSE_W8A8=1` therefore boots the decode-floor arm at `min_m=1`, which is
0005's rejected tier and a different lossy surface, and it boots silently. The arm-P drop-in is two
lines, and G1 reads both values, not lines:

```
VLLM_QWEN4EXP_DENSE_W8A8=1
VLLM_QWEN4EXP_DENSE_W8A8_MIN_M=2048      # or 512, section 2.4
```

Session A already built the reader that maps values (`arm=0 min_m=1` in its STATUS lines) and
FINDINGS section 7 already records why line-counting is wrong. The arm-P boot must read
`arm=1 min_m=2048`.

No `VLLM_QWEN4EXP_DENSE_W8A8_TWIN` line: that env exists only on the arm1-lab tree, and the counter
tip has no such attribute to set.

## 2. Business case, from the measured kernel prices

### 2.1 The prices

From `logs/smoke-container/0005A/arm0-t2-*.json`, all three pricing boots, CUDA graph replay, median
of 11 rounds of 20, one card, endpoint idle. `bf16` is `F.linear` on the served shape, `t0` is
`scaled_int8_quant` plus `cutlass_scaled_mm` (what arm P pays), `t2` is the int8 GEMM alone. Times
are per call, summed over the layers of that family across all four ranks, for one forward of M rows.

| site | N x K | layers | bf16 us at 9728 | t0 us at 9728 | r_t0 at 512 / 2048 / 9728 | t0 spread across the 3 boots at 9728 |
|---|---|---:|---:|---:|---|---|
| `in_proj_qkvz` | 16384 x 2560 | 36 | 5362 | 3569 | 1.54 / 1.50 / 1.51 | 0.9% |
| `out_proj` | 2560 x 6144 | 36 | 2037 | 1306 | 1.11 / 1.74 / 1.57 | 0.6% |
| `qkv_proj` | 13952 x 2560 | 12 | 4570 | 3070 | 1.16-1.67 / 1.49 / 1.49 | 0.6% |
| `o_proj` | 2560 x 6144 | 12 | 2033 | 1305 | 1.11 / 1.74 / 1.56 | 1.3% |
| `gate_up_proj` | 1280 x 2560 | 48 | 464 | 344 | 1.33 / 1.35 / 1.34 | 0.7% |
| **sum, bf16-time weighted** | 5.664 GB | 147 | **367.9 ms** | **244.2 ms** | **1.36 / 1.55 / 1.51** | |

Two readings of this table matter more than the headline.

- The composition is coherent at the prefill classes. `t0 - (t2 + quant)` sits inside
  -3.4% .. +1.1% at 9728 rows and -1.2% .. +6.4% at 2048. At 512 the `qkv_proj` row is **bimodal**:
  boots 1 and 3 read `t2` 176.1 and 143.2 us with `t0` 143.2 and 179.6 us, which is the same pair of
  CUTLASS algorithms chosen in opposite orders in different processes. `r_t0` for that shape reads
  1.16 to 1.67 across boots. Any claim built on the 512 class is a kernel-selection lottery until it
  is re-priced (section 6.3).
- Achieved rates, so the ratio is not a win against a starved opponent (SPEC 5.2's rule): bf16 runs
  150.2-152.2 TFLOPS on these shapes at 9728 rows against a 161.8 derated ceiling, which is 93% of
  it, and int8 runs 231-253 TFLOPS against 296.3 for the autotuned probe and 208.0 for the cuBLASLt
  heuristic. Arm P buys the int8 rate that CUTLASS actually reaches, 1.5x, not the 2x a byte count
  promises.

### 2.2 The prize

Saving per forward at the class the cells actually run (M = 9728) = 367.85 - 244.25 =
**123.60 ms of card time, summed over the four ranks**, which is 12.71 card-us per prefill token,
or **3.18 us of wall per prefill token** with four cards pipelined. It is an absolute cut, so the
faster the machine already is, the bigger the fraction:

| prefill class | r_t0, weighted | card-ms saved per forward | us of wall per token |
|---|---:|---:|---:|
| 512 | 1.358 | 5.78 | 2.82 |
| 2048 | 1.554 | 29.69 | 3.62 |
| 9728 | 1.506 | 123.60 | 3.18 |

Sanity check against an independent route. The cold C1 cell runs 68.2 us of wall per prefill token
(67.2 s for 985,703 tokens), so a chunk of 9728 costs 663 ms of wall and 2.65 s of 4-rank device time.
The claimed set's bf16 card time is 367.85 ms of that, 13.9%, and the whole dense family it sits in
(7.484 GB against the claimed 5.664 GB) is 18.3%. results.md 1273 measured the dense-GEMM bucket at
14.4% of 4-rank device time in a profiled prefill, in an era that ran 2048-token chunks. The two
routes therefore bracket the claimed family at 11% to 17% of device time, and they do not agree
better than that, so the model does not use a share at all: the prize is an absolute card-time cut
measured on the served shapes at the served row count, and the share is an output. What the share
check buys is order-of-magnitude confidence, and the c column in 2.3 is where the residual risk
lives.

### 2.3 Predicted deltas, and what clears the instrument

Conversion assumption: prefill chunks pipeline across the four stages, so wall = device time / 4 and
the cut converts at c = 1.0. The unpriced term is the pipeline wait that results.md 1271 measures at
35.6% of device time, so every row also carries c = 0.85 and c = 0.70. The instrument column is
session A's measured cloud, not a guess.

| cell | metric | control (session A) | predicted arm P, c=1.0 | band c=0.70..1.0 | instrument (measured spread) | ratio |
|---|---|---|---|---|---|---|
| cold C1, salt 1809xx | TTFT | 67.2 / 67.3 / 67.5 s | 64.1 s, **-4.7%** | -3.3% .. -4.7% | **0.45%** over the 3 draws | 10x |
| cold C1 | in-rate | 11,242 / 11,182 | 11,658, **+3.7%** | +2.6% .. +3.7% | 0.54% over 2 draws | 7x |
| cold C1 | plateau cycle ms | 24.50 / 24.93 | unchanged, 0.0% | 0.0% | 1.74% over 2 draws | non-regression |
| cold C1 | acc len | 4.94 / 4.91 | unchanged (section 3.3) | -0.15 allowed | 0.02 over 2 draws, n=2 | see section 3.3 |
| n7 C7 | TTFT | 263.6-265.9 s, median 265.3 | 254.4 s, **-4.1%** | -2.9% .. -4.1% | 0.87% over 6 boots | 4.7x |
| n7 C7 | in-rate | 12,961-13,285 | 13,543, **+4.3%** | +3.0% .. +4.3% | 2.6% over 6 boots | 1.7x, not decisive alone |
| n7 C7 | plateau cycle ms | median 44.66 (single-window estimator) | unchanged, 0.0% | 0.0% | 10.21%, blind | regression only |
| boot | pool tokens | 5,340,298 | 5,173,134, **-3.13%** | -2.4% .. -3.6% is the gate | exact count, single-draw usable | price, section 3.4 |
| boot | boot seconds | 185-189 | 185-189 (session A built 147 caches and read 188 s) | 0.0% | 2.1% | free |

The prior live read of this same arm, which is the reason the business case is not carried by the
model alone: results.md 2294-2332, Boot B on 2026-10-23, tree 10-patch series plus experiment 0016,
dense W8A8 at the 512 floor and nothing else changed. Cold trio TTFT **85.5 / 85.4 / 85.4 against a
90.2-90.6 reference, -5.3%**, cold in-tps +5-6%, 100/4 in-tps +6% with a 1.5% spread, pool -2.5%,
accept-window 4.998 against 4.992 and 5.000, needles pass, values +0.7 pp over that boot's own
floor. That boot ran with the chunk budget at 2048, where this table predicts 3.62 us per token, and
at a baseline wall of about 91 us per prefill token, which is -4.0%. The measured -5.3% is
1.3x the predicted -4.0%, so the model is on the conservative side of the one measurement that
exists. At today's faster baseline (68 us per prefill token) the same absolute cut reads -4.7%.

Verdict on the brief's question: the arm clears the C1-tight instrument by 7x to 10x on the two
columns that carry the prize. The 0005 STOP-NOTICE does not apply to it. The instrument work in
section 6.1 is still required, because the arm's *promise* is that decode does not move, and the
column that must show that (plateau cycle ms) is the broken one.

### 2.4 MIN_M 512 versus 2048, the part the cells cannot decide

Both variants run the identical code path, and at the shapes this campaign measures they are
numerically identical. A cold C1 prompt of 985,703 tokens is 101 chunks of 9728 plus one tail of
3,175, so **every forward in the deciding cell is at or above 2048 rows and both variants quantize
all of it**. The predicted deltas in 2.3 are the same number for both. An n7 cell (7 x 660,375,
shared 9728 budget) puts its tails at about 7 partial chunks per cell, of which roughly one lands in
[512, 2048), carrying about 1,400 prompt tokens of 4.62 M, which is 0.03% of the prefill and
0.0004% of the cell wall.

| consequence | MIN_M=512 | MIN_M=2048 |
|---|---|---|
| predicted C1 TTFT | -4.7% | -4.7% (identical: no forward in the band) |
| extra token coverage beyond the cell | prompts and tails of 512-2047 rows, which is the short-prompt agent traffic this box serves and no cell here measures | none |
| r_t0 where it differs (the band) | 1.36, and bimodal on `qkv_proj` (1.16-1.67 across boots) | n/a, band stays bf16 |
| historical quality certification | the 2026-10-23 Boot B config and the shipped env default | a strict subset of that surface, so Boot B's gates cover it |
| lossy surface | larger: it adds every forward of 512-2047 rows, which for agent traffic is the common single-call prompt | smaller, and it excludes the class with the worst and least repeatable price |

**Recommendation: boot `MIN_M=2048`.** The cells cannot tell the two variants apart, the 512 class is
where the kernel choice is unstable, and 2048 is the narrower lossy surface that inherits the
historical certification. If the owner wants the short-prompt surface, the path is the re-price in
6.3 plus a short-prompt cell (a fill shape under 2048 tokens per call, which no current cell
produces), and that is a third session, not a knob turn inside this one.

## 3. The lossy surface, exactly

### 3.1 Which forwards change

The branch in `dense_w8a8.py:114-126` is decided by `x.shape[0] >= min_m` per call, so the surface
is: every engine call whose total scheduled rows reach the floor.

| call type | rows | int8 at MIN_M=2048 |
|---|---|---|
| chunked prefill, budget 9728 | up to 9728 | **yes**, this is the whole arm |
| mixed prefill plus decode (only at n7 and above, while streams are still arriving) | 9728 + rows | **yes**, and the decode rows inside that call ride the int8 GEMM |
| pure decode / verify step at c1 (MTP-4, 1 stream) | 5 | no |
| pure decode / verify step at n7 | 10 and 25 on the split cadence, 35 at the C8-C12 lattice | no |
| no-op calls | 0 padded | no |
| MTP draft forward | rows per request, <= 4 x residents | no |
| the tail chunk of a prompt under the floor | 1..2047 | no |

So the brief's question resolves as: **prefill yes, verify no.** With MTP-4 the verify batch is
rows x 5, which is 35 at n7 and 40 at C8, two orders of magnitude below the floor. The one exception
is a mixed call, where decode rows are inside a prefill-sized GEMM. That happens only when at least
two streams share a step and one of them is still prefiling, so the cold C1 cell (single stream) has
no mixed calls at all and is a clean prefill-only arm.

The floor is stamped once at enable time (`:160-162`) so a captured graph cannot flip branches.
Static invariant worth pinning (G10): the largest captured decode bucket x (1 + num_speculative)
is 8 x 5 = 40 rows on the shipped grid `[1..8]`, and even the arm-B lattice grid up to 80 requests
reaches only 400 rows, which is 22% below a 2048 floor and 4x below 512. No captured decode graph
can ever bake the int8 branch at either floor.

### 3.2 What the perturbation touches, and for how long

Unlike the decode-floor arm, this one perturbs state that outlives the call.

1. The attention K/V written during prefill comes from int8-scored `qkv_proj` / `in_proj_qkvz`.
   Those pages are resident for the whole life of the sequence, so every later decode step attends
   to a memory the bf16 path never produced. At c1 cold that is 988k tokens of K/V, and at n7 it is
   660k per stream.
2. The GDN recurrent state written by the chunked GDN path is likewise perturbed, and it is not
   addressable per token: it is a fixed state per sequence per stage.
3. The hidden states that cross the pipeline wire at every chunk boundary (`VLLM_QWEN4EXP_PP_INT8_HOP=1`
   is already in production, `serve-4x-1m.sh:78`, and it is independent of this arm) arrive at rank 3
   changed, so the prefill's final hidden state, the one that produces the first sampled token and
   seeds the drafter, differs from the shipped path.
4. `o_proj` on the QSA layers is in scope for this arm and out of scope for the T2 tree, because at
   prefill sizes the row amax is computed per call by `scaled_int8_quant` and the split-K producer
   problem that cost 13 of 147 claims in arm 1 does not exist here. The brief's CHECK resolves:
   patch 7's own quant pass works fine at big M, and the twin machinery existed only to avoid
   launches at tiny M.

### 3.3 The drafter pairing risk, priced

The MTP head is trained against bf16 target states. Item 3 above hands it a state from a different
numerics path at exactly the moment it starts drafting, and item 1 keeps feeding it perturbed K/V on
every verify. The drafter's own kernels stay bf16, so nothing in the draft *computation* changes.
Acceptance can still move, and acceptance moves every rate column (0005 SPEC 3.2 rule 3, r = -0.819
between `tok/cycle` and `win avg`). This is 0005 SPEC 5.7's risk, restated for the arm that actually
reaches the logits-adjacent state, and it is the reason `accept_window` is a first-class measurement
on this boot rather than a box in a checklist.

Two measured facts about how big this risk is, and how well it can be seen.

- Prior read, one boot: 0005 Boot B, the identical arm, accept-window 4.998 (n=3, fixed salt 7770)
  against a shipped 4.992 and 5.000. The prior price on the pairing risk is about +0.005 tau, not a
  loss. That is n=1 boot.
- Prior read on the decode-floor sibling: patch 13's third cell accepted 4.70 where the control
  accepted 4.85 on the same prompt (results.md 2743-2751). That arm changed decode numerics, which
  this one does not, and the record reads it as logits steering the greedy path elsewhere.
- Resolution, and it is the weak point. On session A's six same-tree same-salt counter boots the n7
  in-cell `acc win` spans **4.78 to 4.98 with a median of 4.83** (0.20 wide, 4.1%), and the two valid
  C1 draws read 4.96 and 4.94, a median of 4.95, which is OPS-AGENT's `>=4.90, dev95 reads 4.94`
  band. A floor of 4.85 is therefore 2% below the C1 control median and 0.4% above the n7 control
  median, so it is not a no-worse-than-control test in either direction, and one arm draw at 4.80 is
  not separable from a control draw at 4.78. Session B must read acceptance at least six times on the
  arm boot (3 C1 cells plus `accept_window` x2 plus the n7 cell), judge the median of the four
  C1-class reads against the control reads, and say plainly that a 0.15 claim sits inside the
  same-tree spread it is being compared with. The C1 leg is the better instrument here, because its
  acceptance column moved 0.02 across boots while the n7 leg moved 0.20.

The tolerance stays as pre-registered: tau floor 4.85 (the control median), OPS-AGENT's absolute
floor 4.6 as a hard stop, and the -0.15 maximum. What changes is the shape of the test, in section 7.

### 3.4 The pool price, and why the guard does not pay for it

The int8 copy lives beside the untouched bf16 weight (`dense_w8a8.py:92-94, 102-106`, which is the
code behind results.md 4413's posture note and behind the brief's "keep both weight sets"), so a
decode call at 5 rows replays the shipped bf16 GEMM on the shipped graph. That is what makes 3.1's
table true, and it is also what makes the cache permanent: the caches are built at
`process_weights_after_loading` for all 147 claimed linears regardless of the floor, and all 147 are
read by prefill, so FINDINGS' item 3 (build caches only for GEMMs that will use them) buys this arm
nothing at all. The 2.832 GB of int8 weight is the cost of the win.

Measured twice and consistently: -3.130% on the session A T2 boot (5,340,298 to 5,173,134, with the
caches built and, because of defect 1, nothing reading them) and -2.5% on Boot B (5,086,567 to
4,958,208) with the same 147 caches and this arm live. In capacity terms that is 5.40 down to 5.23
residents at 1M, one fewer 1M stream per replica at the margin, against -4.7% cold TTFT.

**Two numbers on the record are wrong and must not be inherited.** 0005 SPEC 5.9 estimates "about
0.2 GB per stage" (which is 0.8 GB total, 3.4x below the measured 2.832 GB per four stages) and sets
a gate of "pool move no worse than -0.5%", and SPEC 4.3 makes that gate a boot-abort. A correct
arm-P boot moves the pool by -3.1% and would abort itself. Section 5.4 re-bases the gate. Do not
soften it by patching the cache guard in: that is FINDINGS item 3, and it cannot help an arm whose
caches are all in use.

## 4. Reconciling results.md:399, the "compute-bound phases gain nothing" claim

results.md 395-399 records the 2026-10-22 experiment that returned four masked SMs (70 to 74 per
card): prefill and TTFT stayed flat, peak 10.4k against 10.3k tok/s and full-window TTFT 91.9 s
against 92.2 s, and the entry draws the rule "Four more SMs sharing a fixed 200 W clock lower;
compute-bound phases gain nothing measurable."

That claim is about **clock and capacity at fixed power**, and it does not transfer to a dtype
change. The mechanism in that entry is that 6% more SMs on the same 200 W contract simply clock down
to spend the same budget, so the delivered FLOPs are unchanged. An int8 GEMM is a different
transaction on the same silicon: the tensor cores double their per-cycle rate at a lower switching
energy per result, so effective FLOPs per joule rise without asking the power budget for anything.
Say it plainly: the :399 experiment changed the number of units contending for a fixed power budget;
arm P changes what each unit does per joule. The first is a null by construction, and the second is
measured at 1.51x on the served shapes at the served row count, with the bf16 opponent already at
93% of its derated ceiling.

Three further points, all already in the file:

- THEORY 1.1: the memory clock is flat at 1728 MHz in every state and compute derates with the SM
  clock. A byte cut therefore does not fight the cap at all, and a rate cut on the tensor cores
  fights it less than an SM count increase does.
- THEORY 5 already carries the same conclusion as a ceiling: "Upper bound with the dense lane at the
  autotuned int8 rate: 35,962 tok/s at 988k, 1.83x the bf16 ceiling", and THEORY 10 gap 3 lists the
  int8 dense lane as one of two live prefill options, quoting Boot B's 90.4 to 85.4 s read.
- The derating caveat, stated so nobody re-reads :399 as vindicated: every `r` in this spec was
  measured on a quiescent card, and the probe clock band is 1470 MHz against 1215-1305 under load.
  The clock sag is roughly common-mode in a ratio, but the ratio under load is not measured. The arm
  boot's own TTFT is the load-time measurement, and that is the point of running it.

## 5. Gates, in order, all before any timing draw

Everything from 0005 section 2 applies with the substitutions below. 0005 section 6.4 cites "G3 to
G11" while its own table stops at G9, so G10 and G11 are defined here (they are not defined anywhere
in 0005, which is a defect in that file, not in this one).

### 5.1 First, and owed since session A: R005-A2

No arm boot runs G7, and no quality floor is readable, until the shipped reference exists. Session A
ran B7 as a timing-and-counts sample only and recorded the debt in its section 8. This is part 1 of
session B, on production `bb199515da`, stored as `reference-shipped-<date>/`:

| gate | content | cost |
|---|---|---:|
| G3 | `tool_call_battery.py --salt 152001 --n 3 --min-valid 100 --stream`, nine families | 5 min |
| G3-deep | the same nine families at 4k-token prompts, section 6.2 | 6 min |
| G4 | `tool_call_battery.py --only long_context --deep-tokens 650000 --stream --n 1` | 4.3 min |
| G5 | `prefix_state_check.py`, 3 serial plus 4 concurrent | 4.2 min |
| G8 | 24 fixed prompts, `temperature: 0`, 256 tokens | 3 min |
| G7 | `logprob_capture.py` twice on this boot (the within-boot floor) plus `--depths` (section 6.2), one fingerprint | 5 min |

27.5 min of cells plus deploy and artifact writes, which is the 31 box-minutes in section 7. 0005
SPEC 3.3 costed this fire at 25 min, and the difference is G3-deep. G6 (`accept_window`) does not run
on the reference boot: the arm's tau is judged against the control draws at the same salt, and 0005
SPEC 3.1 already rules the standalone tool out of the anchor boots.

### 5.2 Identity, idle, and boot

G1 as written, plus the two-line env value read `arm=1 min_m=2048`, plus the claim line at the new
floor on all five sites: `Dense bf16 linears scored as W8A8 int8 via CUTLASS from batch M=2048: 39 of
151` and `36 of 138` twice and `33 of 128` and draft `3 of 14`. Eligibility does not read the floor,
so the counts must be the certified 147, and a moved count means the arm is not the arm (SPEC 4.3).
There is no `tier T2 wired` line on this tree, and its presence means the wrong bundle was deployed.
G2 as written. G3, G4, G5, G7, G8 as written, with the 6.2 depth fixes.

### 5.3 G10, the capture invariant

Read the capture grid and the spec depth from the boot banner's engine-args line (argv, not
`/proc/<MainPID>/environ`, which carries only the env), and assert
`max(cudagraph_capture_sizes) x (1 + num_speculative_tokens) < MIN_M`. On the shipped config that is
8 x 5 = 40 < 2048. This is what proves decode cannot inherit the arm, in a form that survives someone
raising `--max-num-seqs` or the spec length later.

### 5.4 G11, the arm-is-live proof, and the pool re-base

Session A's arm 1 passed its counts gate and wired nothing: caches built, 0 of 147 GEMMs int8, pool
-3.13% for a null. A count gate is not a liveness gate. Arm P needs one positive readout that the
int8 branch executed inside a real prefill, and the cheap version is a census boot that carries no
timing claim (0005 SPEC 4.0b): one boot of the arm tree, one cold prefill at 300k depth with
`VLLM_RPC_TIMEOUT` raised (results.md 1252-1264, the crash rule), a torch profiler window over it,
and `cutlass_scaled_mm` present in the prefill slice at the claimed count. Cost 15 min. The
profiler-free weak form is the claim line at `M=2048` plus `max_num_batched_tokens: 9728` plus the
code fact that the branch is `shape[0] >= floor`; accept the weak form only for the boot that also
shows the 2.3 TTFT move, and never as the sole G11 pass.

Pool gate for this arm: **within -2.4% to -3.6%**, with anything outside it an abort, and
`POOL_BAND` in the session script carries the arm value rather than 0005's -0.5%. Record the override
in the FINDINGS row, since 0005 5.9 and 4.3 both say -0.5%.

### 5.5 G9, inverted

0005's G9 is a prefill *non-regression* gate, sized at +-1.5% because for arm 1 prefill was the thing
being protected. For arm P prefill is the thing being changed, and 1.5% is below the instrument.
Replace it: G9' passes when cold C1 TTFT improves by more than the sigma threshold AND the C1 plateau
cycle ms does not worsen by more than the C1 cycle CI half-width AND the W8A16 signature (results.md
2793-2795: TTFT +10% with in-tps -7.7%, dequant cost moving work into the wrong kernel) is absent.

## 6. Instrument pre-requirements, before any timing draw is read

### 6.1 The integrated-cycle estimator

Session A proved the current cycle read is an order statistic, not a measurement: `cycleC` is
`1000 x 4 / calls_per_s` from the single 5 s sample with the highest generation rate, the plateau
yields about six such samples in an n7 C7 cell, and taking the best of six biased the read low by
2.68% on the one boot where both are computable (arm1 identity boot: best window 41.87 ms against the
integrated 43.03 ms over its 30.2 s all-decode interval, within-boot window range 41.87 to 43.71 ms,
4.27% wide). A large share of the 10.21% cloud that stopped 0005 is that bias, not the machine.

Definition, pre-registered, and it is the same form the brief asks for:

```
calls(interval)   = Delta(vllm:iteration_tokens_total_count)
                  + Delta(vllm:zero_token_steps_total)
cycle_ms_int      = 1000 * PP_CALLS * interval_s / calls(interval)        PP_CALLS = 4
```

over one contiguous interval, not one sample, where the interval is chosen as follows. Take the
highest-generation-rate window as the seed. Extend both ways while every window satisfies
`running == target`, `Delta(prompt_tokens) == 0`, and `gen_rate >= 0.7 x seed_rate`. Require the
result to span at least 10 s and 200 calls, else the column prints `-` and the draw carries no cycle
claim. Report alongside it: the interval seconds, the call count, the median of the non-overlapping
2 s sub-window estimates (a stability read, never a gate), and the number of windows. Keep `cycleC`
as a legacy column marked non-deciding, so the 0005A cloud stays readable.

The detector must not use `Delta(prompt_tokens) == 0` alone. The archived B7 series shows
`prompt_tokens` stalling for 55 s at a time while a 7-stream fill prefills 4.6 M tokens (the counter
flushes per stage completion), so the prompt-delta test passes through the middle of prefill and the
rate floor is what excludes it.

Two patches, and neither touches the model:

1. `bench.py`: the sampler that already collects `(t, drafts, accepted)` at 0.5 s
   (`gen_sampler`, `counter_samples`) also appends `iteration_tokens_total_count` and
   `zero_token_steps_total` from the same `/metrics` read, so no extra request. `run_cell` then
   returns `cycle_int_ms` over `[decode_start, decode_end]`, the same bounds `acc_window_len`
   already uses, as a new JSON key and a new table column. Resolution 0.5 s over a 30 s plateau, 60x
   finer than the sampler series.
2. The session script: an `integrate_cycle <csv> <target>` reader over the existing 5 s pool CSV that
   applies the definition above. This is the cross-check, and it is also the only route to step 0.

**Step 0, before any box minutes.** The per-boot sampler series from session A are on the box at
`~/stacks/qwen38-fn/logs/0005A/pool-<label>-<salt>.csv` (the script writes them per label), while
the local copy holds only three files and `sessionA.tgz` fetched as a 0-byte file. Fetch the six
`pool-B*-167401.csv` and three `pool-B*-c1-180901.csv` series and re-run step 0: compute
`cycle_ms_int` for B1..B6 and the C1 draws, and get the integrated cloud spread for free. If the
C7 integrated spread lands at or below 2%, the 0005 campaign's C7 test comes back and the C7 re-anchor
shrinks to the three paired-salt boots below. If it does not, C7 stays blind, arm P is decided at C1
alone (which 2.3 shows is sufficient), and the C7 boots in the card are run as regression only. This
is the cheapest decisive action available in this campaign and it goes first.

Salts: new bases, since 167401-167403 and 180901 are spent and the arm needs controls at its own
salts. Reserve 167410 to 167470 and 180910 to 180940 (0005 SPEC 6.2 blocks), use 167410, 167411,
167412 for C7 and 180910, 180911, 180912 for C1, and read the 24 h maximum from the box before every
fire. Fixed salt per shape across control and arm is the design (SPEC 3.1), so the paired-salt table
in section 7 is what makes the arm's rate claims and its tau claims comparable.

### 6.2 The gates that would pass vacuously on an M>=512-only arm

- `tool_call_battery.py` builds eight families from prompts far under 512 tokens, one
  (`long_arguments`, 400 words) at about 520 tokens, one (`long_context`) at 19.5k tokens, and
  `--deep-tokens` rewrites only the `long_context` case (`build_cases`, `:334-341`). At conc 1 the
  scheduled rows are the prompt rows, so a G3 pass on this arm clears eight of nine families
  **without ever entering the int8 branch**, which is precisely the certification gap the 10-26
  incident named: a clean 27/27 clears seven of nine families without entering the branch.
  Instrument work: a `--deep-min-tokens N` flag (or a loop of `--only` runs) that
  pads every family's prompt past the floor, and the run card uses it at about 4k tokens per family
  plus the existing 650k `long_context`.
- `logprob_capture.py` defaults to `--depths ""`, which samples corpus windows only, and the corpus
  windows are short. Run G7 with
  `--depths 8200,16400,49152` (its own documented example) so the fingerprint includes prompts whose
  prefill crosses the floor, and record the reference side with the same flag. Boot B's note that
  the within-boot floor itself moved +1 pp (8.725 against 7.743) when dense numerics changed stands
  as the warning: read the excess against the candidate's own floor, exactly as 0005 G7 says.
- The greedy panel (G8) must use prompts at or above the floor, or its zero-divergence result means
  nothing for this arm.

### 6.3 Re-price the t0 tier at the prefill classes, standalone, no deploy

The 512-class bimodality (2.1) and the untranscribed `t0` columns are the two open kernel reads. Run
`0005-arm0-microbench.py` again on the arm-P tree (it needs the counter tip checked out, since it
imports from the served tree) with the algo identity printed per timing line, 21 rounds instead of
11, and a fresh process per M class so a per-process algorithm choice cannot hide. This is 15 box
minutes with the endpoint quiescent and it prices MIN_M=512, which is otherwise unknown. It is not a
pre-condition for the 2048 boot, whose class is stable in the existing data.

### 6.4 Session A defects that must not be inherited

Recorded here rather than silently fixed. See section 9 for the full review list.

- `census()` in `0005-session-A.sh` treats a missing anchor median as `-999%` and prints
  `CENSUS-FAIL ... is -999.00% against the anchor median`. It fired on the A1 identity boot in
  `STATUS.log`. A session-B fire that starts without carried-over cloud rows will fail AC5 on a
  healthy boot. Do not read A1's AC5 line as evidence about any tree, and guard the sentinel.
- Per-boot CSVs are named `<shape>-<label>-<salt>.log` / `pool-<label>-<salt>.csv` in the script, but
  the local archive holds `n7-167401.log`, `c1-180901.log` and `cell-167401.json` without labels.
  Whatever the cause, the surviving local series cannot be re-integrated per boot, so session B must
  verify after each fire that `pool-<label>-<salt>.csv` exists locally with more than 40 rows, and
  refuse to close a   fire that did not archive them. The re-anchor without its series is a spend with
  no re-analysis path, which is what happened here. The surviving C1 series makes the loss concrete:
  it integrates to 24.71 ms, between B1-c1's recorded 24.50 and B5-c1's 24.93, and nothing on disk
  says which boot it came from.
- `0005-int8-dense-FINDINGS.md` section 3 refers to "rule 5 of this section" and lists four rules.
  Its section 6 lists four next steps while the brief and this spec count six needs. Both are stale
  cross-references in an artifact that is now committed.

## 7. Run card, session B

Two fires, each wrapped by the session A exit trap (restore shipped, drop-in removed, health 200,
`last_good` back on `bb199515da`), plus one optional fire. Every boot: G1, G2, the claim line, the
pool read, `emit_row`, and a per-boot sampler CSV verified on disk.

| # | fire | boots | content | box-min |
|---|---|---:|---|---:|
| 0 | (local, no box) | 0 | section 6.1 step 0: fetch the 0005A `pool-*.csv`, re-integrate, write `sigma-int.json`, publish the C7 and C1 integrated spreads and the thresholds | 0 |
| 1 | R005-A2 | 1 | shipped `bb199515da`, the G3 to G8 quality reference of 5.1, stored as the campaign's only readable floor | 31 |
| 2 | re-anchor v2 | 6 | counter tip `55caef5ca1`, shipped launch config, no drop-in. Three C7 boots at 167410, 167411, 167412 and three C1 boots at 180910, 180911, 180912, one draw each, integrated estimator plus legacy column. This is the sigma table AND the arm's paired control set | 46 |
| 3 | arm P2048 | 1 | counter tip plus the two-line drop-in. Order: G1 to G5, G10, the deep battery and `--depths` G7 and G8, then C1 at 180910, 180911, 180912 (the deciding draws), then `accept_window` x2, then n7 at 167410 (counts, TTFT, in-rate; cycle is regression) | 53 |
| 4 | G11 census | 1 | arm tree, 300k cold prefill under a profiler window with `VLLM_RPC_TIMEOUT` raised, `cutlass_scaled_mm` counted in the prefill slice, no timing claim | 15 |
| 5 | (conditional) arm P512 | 1 | only if the owner wants the short-prompt surface, and only after 6.3 re-prices the 512 class: the same boot as fire 3 with `MIN_M=512`, C1 x3 plus the paired draws, no new gates | 24 |

Total for the session as scoped: fires 1 to 4 = **145 box-minutes**, two nights at the 90-minute
ceiling (77 + 68), and 169 with fire 5. Fire 2 is the only
item that 0005 already paid for once, and it is cheaper here because the deciding draws are the C1
leg (88 s per cell) and because step 0 may delete half of it.

Abort rules from 0005 4.3 with one change: pool outside -2.4% to -3.6% is an abort (5.4), bootmark
change inside a cell, `bg` non-zero, `preempt` non-zero, and any ERROR or Traceback after the banner
remain aborts, `acc len` under 4.6 remains an abort, and `match` remains content and never an abort.

## 8. GO / NO-GO, pre-registered now

Read `sigma-int.json` for every threshold. No script in this campaign hard-codes a percentage
(0005 SPEC 3.2), and the numbers below are the plan, derived from session A's measured spreads.

**Ship-recommended** requires all four:

1. Business case. Paired by salt against fire 2, the median cold C1 **TTFT improves by more than
   2.8%** (60% of the 4.7% prediction, the SPEC 6.4 rule) and by more than the C1 TTFT CI half-width,
   and the n7 TTFT improves in the same direction by more than its own CI. A result between 1.0% and
   2.8% is not a win: run fire 5's boot as a repeat draw before any claim, and if the repeat lands in
   the same band, write it as a smaller-than-modelled win and let the owner weigh it against 3.4.
2. Non-regression. C1 and C7 plateau cycle ms (integrated) unchanged within their CIs, no-op share
   0.500 at n7, pool inside the 5.4 band, boot seconds inside 1.1%, `tok/cycle` within 5%.
3. Pairing, priced not gated. Six or more acceptance reads on the arm boot. **GO requires the median
   of the four C1-class reads (3 cells plus the first `accept_window` run) at or above 4.85 against a
   control median of 4.95 at those salts, the two `accept_window` means at or above 4.85, and no
   single read below 4.6.** If the median is at or above 4.6 but below 4.85, the arm is
   **LOSSY-BUT-GATED**: write the tau drop, the six reads, the control reads at the same salts, the
   G7 excess and the G8 divergence positions into FINDINGS, and hand the owner a decision memo with
   the pool cost of 3.4 in it. A tau drop larger than 0.15 against the matched controls is not a
   memo, it is a stop: the pairing risk 3.3 named has then been priced, and the price exceeds what
   the win pays. Never ship silently (0005 section 2).
4. Quality. G3 and G3-deep at 27/27 with every family at 100%, G4 1/1, G5 ok=9, G7 excess at or
   below +1.0 pp over the candidate's own within-boot floor at `--depths`, G8 divergences only at
   positions whose shipped margin is under 0.05 nats, and G10 and G11 both green.

**NO-GO, close the prefill int8 lane**, on any of:

- improvement below 1.0% with G11 proving the branch executed: the byte-and-FLOP model is wrong for
  prefill at 9728 chunks, THEORY 10 gap 3's int8 option closes with it, and Boot B's -5.3% becomes an
  unexplained historical read that the current tree no longer reproduces. Say which of those two it
  is, because they have different follow-ups.
- G11 unable to show `cutlass_scaled_mm` in a live prefill while TTFT moved: the arm did not run and
  the move is noise. Re-run, do not conclude.
- G3 or G4 or G3-deep failing on any family at any floor: the lane returns to default-off with a
  named failing family instead of a hypothesis, which is the outcome 0005 section 2 was built to
  produce.
- acceptance median below 4.6, or G7 excess above +1.0 pp, or a G8 divergence at a large shipped
  margin, or pool outside the 5.4 band.

One asymmetry to keep in view: 0005 SPEC 5.1 pre-registered the large negative result for the decode
lane (the byte model being wrong at C7). Arm P does not test that model, because it does not touch
the split cycle. A null on arm P says nothing about weight bytes at C7, and a win on arm P does not
revive arm 1.

## 9. Review of the session A artifacts, committed as they stand

Reviewed: all three run offline as advertised (`bash 0005-session-A.sh --cellstub` passes its
assertion set on this host and self-cleans, both Python files compile), the arithmetic in the
analyzer reproduces `sigma.json` (control median 44.66 from the B1..B6 matched class, spread 10.21%,
bootstrap half-width 3.762%), and the analyzer's kill-switch class filter, pool-band logic,
env-value mapping and boot-flag exclusions all match 0005 sections 3.2, 4.3 and 4.0b. The verdict is
sound: the two readings of the r-below-1.15 NO-GO rule are both on the record, both agree arm 1 is
not shippable, and the FINDINGS says so without choosing. Issues found, none fixed here, all either
noted above or harmless to the conclusions:

1. Two different control medians. `beats_controls_thresholds.control_median_cycle_ms` is 44.66 over
   B1..B6, and `arm1_prediction_from_measured_r.inputs.control_median_cycle_ms` is 43.675, which is
   the median of every n7 row on disk including the shipped B7 and the arm1 identity A1. The -0.72%
   prediction is stated on a different base than the threshold that judges it. Effect is 0.02 points
   here, and it would matter for a 60%-of-prediction rule. Session B must pick one base per number
   and name it.
2. The `census()` -999 sentinel bug in `0005-session-A.sh` (6.4).
3. The published arm-0 table carries `t0` only for the decode classes. The prefill-class `t0` column,
   which is the whole arm-P business case, exists in the JSON and was never in the FINDINGS text, and
   it is the column with the bimodal shape. Both are in 2.1 and 6.3.
4. `sicko:keep` marker comments in `0005-session-A.sh` (about 20 lines, and one of them, the
   `A2`/`MICRO` block, is inside a comment column so it reads as a continuation of prose that was
   cut). They are review-pass residue, not code, and the file's own header explains the convention.
   Left as committed.
5. `sessionA.tgz` in the local archive is 0 bytes, and the per-boot sampler series that would let
   anyone re-derive a cycle number did not survive the fetch (6.4).
6. The FINDINGS' section 3 rule-5 dangling reference and the four-vs-six count of its own next steps
   (6.4).

## 10. What this spec does not do

- It does not unfreeze arm 1, arm 2 or arm 3. All three stay NO-GO for the reasons in 0005 FINDINGS
  sections 6 and 7, and the twin wiring bug stays open and unfixed.
- It does not touch `lm_head` or the draft head. Both are arms 2 and 3 in 0005's ladder and both are
  judged on decode columns this campaign still cannot read.
- It does not schedule the C11 shape. That is 0005 R005-B, it is arm B's capacity decision, and
  THEORY's note that the fixed read is paid once per token-bearing call means C11 is where arm P
  would pay most, which is an argument for measuring it there later, not for assuming it now.
- It does not decide the pool-for-TTFT trade. 3.4 prices it and section 8 hands it to the owner.
- It does not re-open the int8 QSA KV lane (GOTCHAS.md 55-63) or the hyper-connection and `down_proj`
  families below patch 7's floors (0005 SPEC 1.2).
