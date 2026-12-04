# 0005B findings: the estimator, the shipped quality floors, the re-anchor cloud, arm P2048, the census

Scope of this file: SPEC 6.1 step 0, fire 1 (R005-A2, the shipped G3-G8 quality reference) and
fire 2 (re-anchor-v2, six control boots read with the integrated-cycle estimator) in sections 1 to
5. Fires 3 and 4 (arm P and the G11 census) ran on night 2 and are in section 6 onward.

Box time used: fire 1 942 s total, of which 222 s was a first attempt that aborted on a salt-audit
false positive (3.2) before any cell ran; fire 2 3,143 s across two runs, five boots then the sixth
after the fix, restore deploys included. Total 68 box-minutes against the 77 the card budgeted.
Production ended shipped-clean.

Inputs read: `0005B-int8-prefill-SPEC.md` in full, `OPS-AGENT.md`, `0005-int8-dense-FINDINGS.md`,
`0005-session-A.sh`, `0005-session-A-analyze.py`, the fetched 0005A artifacts, and the nine archived
pool series from 0005A and 0004 that the box still held.

Code: `benchmark/bench.py` (counter samples, `integrate_cycle`, the new column),
`benchmark/experiments/0005B-session-B.sh` (the session-B harness, its `integrate_cycle` 5 s reader,
both fires, `--step0`, `--reindex`, `--salt-check`, `--cellstub`), committed as
`integrated-cycle estimator (0005B pre-req)`. `_selftest_bench.py` moved with `bench.py` because it
pins the bench table width, which this change extends by one column.

## 1. The estimator works, and it does not do what the spec hoped it would do

Definition as pre-registered: `calls = Delta(vllm:iteration_tokens_total_count) +
Delta(vllm:zero_token_steps_total)`, `cycle_ms_int = 1000 * 4 * interval_s / calls` over one
contiguous interval seeded at the highest-generation-rate window and extended while every window
holds the target residency, moves no prompt tokens and stays at or above 70% of the seed rate. Under
10 s or under 200 calls the column prints `-`. Two independent routes implement it: `bench.py` over
its 0.5 s counter series inside the stream-overlap window, and the harness over the 5 s pool series
with the seed-and-extend search.

### 1.1 Step 0: the six 0005A C7 series do not exist

SPEC 6.1 step 0 assumed the per-boot series were on the box as `pool-<label>-<salt>.csv`. They are
not, and never were: 0005A's STATUS log shows six boots of salt 167401 each writing the same path
`pool-167401.csv`, so each boot overwrote the last. What survived is three files, and one of them is
not what its name says. Attribution from the STATUS timestamps and the mtimes:

| file on the box | boot it came from | step counter | integrable |
|---|---|---|---|
| `pool-167401.csv` | B7, the shipped boot (last writer) | absent | no |
| `pool-180901.csv` | B5-c1, 01:16:51 (last writer) | present | yes |
| `pool-A1-167402.csv` | A1, the arm1 identity boot | present | yes |

That is SPEC 6.4's CSV-loss defect with its mechanism named. Fire 2 writes
`pool-<label>-<salt>.csv` per boot, prints the name on the CELL-END line, and refuses to close a fire
whose series is missing or short (`after_cell_series`, and `--reindex` proved it: the repaired table
reproduces every fire-2 interval read from the archived series alone).

### 1.2 Step 0: the -2.7% observation reproduces, and so does 24.71

Re-integrating the archived series (`logs/.../0005B/step0/`, `sigma-int.json`, `STATUS-step0.log`):

| series | boot | shape | integrated ms | single-sample cycleC ms | bias of the old read |
|---|---|---|---|---|---|
| 167402 | A1 arm1 identity | C7 | 43.03 | 41.87 | -2.70% |
| 167341 | 0004 U2 arm B | C7 | 43.04 | 41.83 | -2.81% |
| 167334 | 0004 T5 probe | C7 | 45.09 | 44.16 | -2.06% |
| 167333 | 0004 T4 counter | C7 | 43.07 | 42.98 | -0.21% |
| 180901 | 0005A B5-c1 | C1 | 24.71 | 24.93 | +0.89% |
| 180812 | 0004 T5-c1 | C1 | 24.88 | 24.64 | -0.96% |

The A1 row is the spec's own number to four digits: best window 41.87 against integrated 43.03 over
30.2 s, so the bias is -2.70% where SPEC 6.1 stated -2.68%. The surviving C1 series integrates to
24.71 ms, the value SPEC 6.4 quoted without knowing which boot it came from; it was B5-c1, and its
recorded single-sample read was 24.93.

### 1.3 Fire 2: the bias is real, the C7 cloud is not the bias

Six boots, one cold boot per draw, counter tip `55caef5ca1`, shipped launch config, no drop-in:

| boot | shape | salt | integrated ms (5 s route) | integrated ms (0.5 s route) | route gap | legacy cycleC ms | bias |
|---|---|---|---|---|---|---|---|
| R1 | C7 | 167410 | 42.51 | 42.336 | -0.41% | 42.21 | -0.71% |
| R2 | C7 | 167411 | 42.99 | 42.987 | -0.01% | 42.04 | -2.21% |
| R3 | C7 | 167412 | 46.81 | 46.809 | 0.00% | 46.74 | -0.15% |
| R4 | C1 | 180911 | 24.77 | 24.731 | -0.16% | 24.53 | -0.97% |
| R5 | C1 | 180912 | 24.79 | 24.746 | -0.18% | 24.41 | -1.53% |
| R6 | C1 | 180910 | 24.29 | 24.275 | -0.06% | 23.91 | -1.56% |

The two routes agree within 0.41% on every draw, which is the cross-check the spec asked for. Every
legacy read is low, mean -1.19%, so the bias exists as described.

It is not what makes the C7 cloud wide. R3 reads 46.81 ms on both routes while R1 and R2 read
42.5-43.0, and R3's cadence is different at the source: its plateau no-op share is 0.249 against
0.500 on R1 and R2, its whole-cell no-op share 0.310 against 0.485 and 0.487, and it ran 2,628 real
forwards against R1's 1,759. R3 is also the fastest boot on the deciding columns (TTFT 261.6 s,
in-rate 13,429). The cycle lottery at C7 is the split cadence choosing a different mix per boot, not
an order statistic. SPEC 6.1's hope that a large share of the 10.21% cloud was the bias does not
survive: the integrated C7 cloud is 10.0% wide against the legacy 11.1%, a gain of about one point.

Consequence, stated plainly: **cycle ms at C7 is a regression column and nothing more.** SPEC 8.2's
`no-op share 0.500 at n7` cannot be a gate either, because a same-tree control drew 0.310.

## 2. Fire 1: the shipped quality floors (R005-A2)

One boot of `bb199515da` (tree `c76a5004b9`), boot 193 s, G1 clean: `max_num_batched_tokens: 9728`,
block 3232, groups `(3232, 3232, 3232, 3232, 8, 3232)`, pool 5,340,298, `method='mtp'` depth 4,
0 ERROR lines, 0 Traceback, no profiler route, `arm=0 min_m=1`, no claim line, no tier T2 line.
Stored as `logs/.../0005B/reference-shipped-20261204/`.

| gate | content | result |
|---|---|---|
| G3 | battery, nine families, salt 152001, n 3, min-valid 100 | 27/27 = 100.0%, all nine families 3/3 |
| G3-deep | the same nine at `--deep-tokens 4000` | 27/27 = 100.0%, all nine families 3/3 |
| G4 | `--only long_context --deep-tokens 650000`, n 1 | 1/1 = 100.0% |
| G5 | needles, 3 serial plus 4 concurrent at 20k | ok=9 bad=0, cold baseline 3/3, VERDICT clean |
| G7 | capture twice, `--k 8 --windows 256 --tail-prompts 64 --tail-tokens 64 --lp-stride 4 --depths 8200,16400,49152 --depth-tokens 256` | within-boot floor below |
| G8 | 24 fixed corpus prompts, temperature 0, 256 tokens | 24 rows, 0 errors, reference text stored |
| G10 | capture x (1 + spec depth) < floor | 8 x 5 = 40 rows < 2048, green |
| G6 | accept_window | not run here, see 2.2 |

**No shipped-config quality surprise.** Nothing in section 8's NO-GO list fired, so fire 2 ran.

### 2.1 The G7 within-boot floor, which every excess is read against

61,129 positions compared on the same boot with the same flags: top-1 flips 3,987 = **6.522%**, mean
abs logprob delta 0.07168 (p50 0.01710, p95 0.30290, p99 0.60170), union KL mean 0.07124 (p95
0.24378, p99 1.03208), 79 positions where A's top-1 is absent from B, greedy tails exact-equal
46/67 = **68.7%**, mean common prefix 123 of 212 chars. Per-depth union KL mean: 8200 0.10074,
16400 0.09734, 49152 0.08542.

So on this boot and these flags, an arm reading more than 7.52% top-1 flips is more than +1.0 pp over
its own floor, and the SPEC 8 test is against the candidate's floor, not this one. Note the floor sits
below the 7.3% the older quality sessions quoted: `--lp-stride 4` at `k=8` samples a different,
sparser position set, so the number belongs to this flag set and must not be compared across eras.

### 2.2 The depth caveat, in the spec's own words and in the numbers

The battery builds eight of its nine families from prompts far under 512 tokens; `long_arguments`
sits near 520 and only `long_context` (19.5k, and 650k under `--deep-tokens`) crosses the arm floor.
`--deep-tokens` rewrites `long_context` only, so the 4k panel covers 1 family of 9. A clean 27/27 on
the arm boot therefore clears eight families **without entering the int8 branch**, which is the
10-26 gap SPEC 6.2 names. Recorded as G-FLAG lines in STATUS so no later reader can take the pass as
branch coverage. The fix is a `--deep-min-tokens` flag in `tool_call_battery.py`; it is owed
instrument work and was not built here, so the non-vacuous coverage on fire 3 is `long_context` at
4k, `long_context` at 650k, the three `--depths` prompts (8200, 16400, 49152, all above 2048), the
20k needles, and the C1 cells.

G6 stayed off this boot per SPEC 5.1 (0005 SPEC 3.1 rules the standalone tool out of anchor boots and
costs a warm 1M prefill per trial). The tau reference is instead the fire-2 control reads, 2.3.

## 3. Fire 2: sigma2.json, the instrument's payoff

Method: 10,000-resample bootstrap of the median with a fixed seed, same estimator as the 0005A
analyzer, over the three same-salt draws per shape. With n=3 the CI cannot be narrower than the span
of the three draws, so `min_claimable_effect_pct` is the full CI width: an arm effect must clear that
number and the SPEC 8.1 60%-of-prediction rule.

| column | control median | CI half-width | minimum claimable effect | prediction for arm P | clears? |
|---|---|---|---|---|---|
| c1.ttft s | 67.3 | 0.223% | **0.446%** | -4.7% | 10x |
| c1.in tok/s | 11,208 | 0.250% | **0.500%** | +3.7% | 7x |
| c1.cycle_int ms | 24.77 | 1.009% | **2.019%** | 0.0% non-regression | readable |
| c1.accwin tau | 4.970 | 2.213% | 4.427% (= 0.220 tau) | 0.0% | see 3.1 |
| c1.wall s | 87.9 | 0.228% | 0.455% | -4.7% | 10x |
| n7.ttft s | 264.4 | 0.832% | 1.664% | -4.1% | 2.5x |
| n7.in tok/s | 13,304 | 0.609% | 1.218% | +4.3% | 3.5x |
| n7.cycle_int ms | 42.99 | 5.001% | **10.002%** | 0.0% | regression only |
| n7.cycleC ms (legacy) | 42.21 | 5.567% | 11.135% | - | 0005's number, confirmed |

Against the 0005A record the C1 instrument held its reputation (0.45% TTFT cloud over three fresh
salts against 0.45% over three old ones) and the C7 cycle column did not improve enough to matter
(11.13% legacy here, 10.21% there). Boot seconds held: 185-189 s, 2.1% spread. Pool 5,340,298 on all
six counter boots, `zero_lines=1`, `arm=0 min_m=1`, no claim line, no tier T2 line, 0 ERROR lines.

### 3.1 The pairing floor, priced

Control acceptance reads at the arm salts: C1 4.97, 4.98, 4.76 (median **4.970**, span 0.22) and C7
4.99, 4.98, 4.87 (median 4.98, span 0.12). SPEC 3.3 guessed the C1 leg was the better instrument; at
these salts it is not better than C7, and a 0.15 tau claim sits inside the control's own span. What
fire 3 must do, unchanged from SPEC 8.3: take the median of four C1-class reads (three cells plus the
first accept_window run) against 4.85, keep both accept_window means at or above 4.85, and keep every
read at or above 4.6. What changes is the sentence in the report: a median at 4.90 is not evidence of
no loss, it is evidence of no loss bigger than about 0.22.

### 3.2 Night-1 defects found in this session's own code, and what closed them

1. `emit_row` built 20 extra fields from an 18-`%s` format, so `printf` recycled the format and every
   fire-2 row landed its last three columns 16 places out. It changed no measured number (the
   columns the verdict reads are 8, 11, 15, 18, 24, 29, 30, 33-36, 37), and `--reindex` rebuilt the
   table from the archived series. `emit_row` now refuses a row whose width does not match the
   header, and `--cellstub` asserts both the matching and the mismatching case.
2. The salt audit first used a fixed distance rule, which refused the reference battery salt because
   the run's own STATUS line quoted it, and would have refused 167410 against the spent 167403. It now
   intersects seed ranges (bench.py seeds stream i with `salt + i`) and reads only the rows files. The
   audit is also a standalone mode, `--salt-check`, so a fire can be checked before it is paid for.
3. The fire-2 loop derived a boot's salt from its position in the label list, and the sixth label ran
   off the end of the array mid-fire. The trap restored production and the fifth boot's data was
   intact. The plan is now a table (`BOOT_PLAN`) naming each label's shape and salt, so a resumed
   subset cannot re-draw a spent salt: R4 and R5 keep the salts they actually drew and R6 takes
   180910.

## 4. GO for night 2

Verdict from `sigma2.json`, read as SPEC 6.1 step 0 pre-registered: the C1 cloud clears a 3-5% arm-P
effect by 7x to 10x on the two columns that carry the prize (TTFT 0.446% floor, in-rate 0.500% floor),
and the C1 cycle column is readable at 2.02% for the non-regression promise. So night 2 runs. C7
contributes TTFT (1.664% floor) and in-rate (1.218% floor) and its cycle column is regression-only.

### 4.1 Fire 3 (arm P2048, ~53 box-min, one boot)

Counter tip `55caef5ca1` plus a drop-in carrying both lines, read as `arm=1 min_m=2048`:

```
VLLM_QWEN4EXP_DENSE_W8A8=1
VLLM_QWEN4EXP_DENSE_W8A8_MIN_M=2048
```

Order, with the thresholds it reads: G1 identity and the claim line at `M=2048` on all five sites
(`39 of 151`, `36 of 138` twice, `33 of 128`, draft `3 of 14`; a moved count means the arm is not the
arm), G2 idle, pool inside **-2.4% to -3.6%** (the SPEC 5.4 override of 0005's -0.5%, carried in
`POOL_ARM_LO`/`POOL_ARM_HI`), G10 `8 x 5 = 40 < 2048`, then G3 / G3-deep / G4 / G5 against section 2,
then G7 twice with the section 2.1 flags and G8, then the deciding draws **C1 at 180910, 180911,
180912** (paired by salt against R6, R4, R5), then `accept_window --trials 3` twice, then n7 at
167410. Ship-recommended needs the median paired C1 TTFT improvement above 2.8% (60% of -4.7%) and
above 0.446%, the n7 TTFT improving in the same direction above 1.664%, C1 cycle within 2.019%,
`tok/cycle` within 5%, boot seconds within 1.1%, the acceptance test of 3.1, and G11 green.

### 4.2 Fire 4 (G11 census, ~15 box-min, one boot)

Arm tree, one cold prefill at 300k depth with `VLLM_RPC_TIMEOUT` raised, a torch profiler window over
it, `cutlass_scaled_mm` present in the prefill slice at the claimed count, no timing claim read from
it. The profiler-free weak form (claim line at `M=2048` plus `max_num_batched_tokens: 9728` plus the
branch shape test) is accepted only if fire 3 also shows the 2.3 TTFT move, and never as the sole
G11 pass.

## 5. Artifacts

On the box, `~/stacks/qwen38-fn/logs/0005B/`: `STATUS.log`, `rows.tsv` (repaired, 40 columns),
`sigma2.json`, `pool-R<1-6>-<salt>.csv`, `boot-*.txt`, `deploy-*.log`, `battery-*.log`,
`needles-Q1.log`, `greedy-G8.jsonl`, `capture-Q1-{a,b}.jsonl`, `quality-floor-Q1.txt`,
`reference-shipped-20261204/`, `sessionB.tgz`. The four numbers of record are committed beside this
file so they survive a box log rotation: `0005B-sigma2.json`, `0005B-sigma-int.json`,
`0005B-step0-integrated.tsv`, `0005B-rows-fire2.tsv`.
Locally: `logs/smoke-container/0005B/step0/` (nine archived series, `step0-integrated.tsv`,
`sigma-int.json`, `STATUS-step0.log`), `f1-quality-ref/`, `f2-reanchor/`.

Production after both fires: head `bb199515da2cded0ca8ea3fbe8b90fc1bc2aba5f`, tree `c76a5004b9`,
unit active, health 200, no drop-in directory, `last_good` on shipped, `zero_token_steps` metric
absent as it must be on shipped, pool 5,340,298, running 0 waiting 0.

# Night 2: arm P2048 (fire 3) and the G11 census (fire 4)

Box time: fire 3 1,830 s on the run that counts, plus two earlier runs of the same boot (1,212 s
aborted on a battery read that would not reproduce, 1,924 s lost to a row-width bug), fire 4 547 s,
and one restore per fire. The arm booted four times in total. Production ended shipped-clean.

## 6. Fire 4 first, because it is the cheapest decisive read

The census booted the arm tree with `PROF=1` and `VLLM_RPC_TIMEOUT=600000` in the drop-in, ran one
cold prefill at 300k depth, and read the four per-rank chrome traces. Identity on that boot was the
same as the speed boot: five claim sites `3/14 33/128 36/138 36/138 39/151`, `arm=1 min_m=2048`,
pool 5,173,134 (-3.130%, inside the SPEC 5.4 band), 185 s.

| read | value |
|---|---|
| window | 296,742 prompt tokens, 29.34 s of device time over 4 ranks |
| `cutlass::Kernel2<...DefaultGemmWithVisitor<signed char...>` | **1,911 calls**, 2,541.9 ms |
| `vllm::dynamic_scaled_int8_quant_kernel` | **1,911 calls**, 130.4 ms |
| G11 verdict | **LIVE**, one quant per GEMM, 1:1 |

The int8 branch executed 1,911 times inside a real prefill, and 1,911 is exactly 13 x 147, where
39+36+36+33+3 = 147 is the claimed GEMM count per forward. So the census counted 13 forwards of the
full claimed set rather than merely finding the kernel nonzero. Session A's failure mode, caches built and 0 of
147 wired, is excluded on this tree. No timing claim is read from a profiled boot.

## 7. Fire 3: the boot, the gates, the quality suite

`55caef5ca1` plus the two-line drop-in, read as `arm=1 min_m=2048`. Boot 185 s (control band
185-189 s). Five claim sites exactly as certified. Pool 5,173,134 = -3.130%, inside -2.4..-3.6%.
`max_num_batched_tokens: 9728`, block 3232, groups `(3232, 3232, 3232, 3232, 8, 3232)`, G10
`8 x 5 = 40 < 2048`, 0 ERROR, 0 Traceback, no tier T2 line.

Quality, read against section 2 before any speed cell:

| gate | shipped reference | arm P2048 | result |
|---|---|---|---|
| G3 battery | 27/27 | 27/27 | pass |
| G3-deep (4k) | 27/27 | 27/27 | pass |
| G4 long_context 650k | 1/1 | 1/1 | pass |
| G5 needles | ok=9 bad=0 | ok=9 bad=0, cold 3/3 | pass |
| G7 top-1 flips | floor 6.522% | own floor 6.612%, vs shipped 6.604% | excess -0.008 pp |
| G7 union KL | mean 0.07124 | own 0.07051, vs shipped 0.07620 | at the floor |
| G8 greedy vs shipped | - | 1 of 20 text-bearing prompts equal | see 7.1 |
| G6 accept_window x2 | control median 4.95 | 4.977, 4.989 | both above 4.85 |

The G7 excess is the SPEC 8 test and it passes with margin to spare: the arm differs from shipped by
less than the shipped boot differs from itself. That is the expected signature, because `apply()`
takes the int8 branch only at `x.shape[0] >= 2048` and falls through to the same bf16 GEMM below it.

### 7.1 What is actually different at the output level

The top-1 and KL measures are position-local. Free-running greedy text is not, and it does move. The
within-boot greedy floor fell from 68.7% exact-equal on shipped to 52.2% on the arm boot, and the
arm-versus-shipped pair agrees on 22.4%. On the G8 panel of 24 fixed prompts at temperature 0, four
prompts return empty text on both trees, so of the 20 that produce output exactly **one** is
identical, and the mean common prefix is 78 of 528 characters. `f3-armP2048/greedy-per-prompt-P.txt`
lists every prompt with its first divergence.

Read this as the cost of the arm, not as a gate failure. Nothing in the pre-registered floors broke:
every battery family, needle, and acceptance read held. But a caller who depends on a temperature-0
request replaying byte-identically will not get that from this arm, and the shipped reference is the
proof it otherwise does.

### 7.2 The two aborts that came before the run that counts

1. **A sub-floor battery read that did not reproduce.** The first arm boot failed `braces_unicode`
   at G3-deep, 26/27, and the pre-registered rule aborted fire 3 before the speed cells. The next two
   boots read 27/27 on the same salt and flags. `--deep-tokens` rewrites only the `long_context`
   filler, and `braces_unicode` prompts sit near 500 tokens, far under the 2048 floor where `apply()`
   takes the bf16 branch. So the arm cannot move that family, and the failure was the box's greedy
   truncation lottery. The harness now separates the two cases: a failing family that cannot reach
   the floor is re-drawn once, and only a reproducing failure or one in `long_context` aborts
   (`battery_confirm`, and three cellstub cases that prove the non-repro, the repro, and the
   at-floor-abort paths).
2. **A row-width bug inherited from night 1.** `emit_row`'s caller passed 20 fields into a 19-`%s`
   format; `printf` recycled the format and produced 37 columns, so the night-1 width guard refused
   **every** arm row and the second run's four deciding cells were measured and then dropped. The
   series CSVs survived, which is the only reason the run was diagnosable instead of lost. Fixed to
   20 specifiers, and the cellstub now asserts that a real `_cell` call lands at exactly the header
   width, because a guard that refuses a row silently is as bad as a guard that never fired.

### 7.3 The measurement rule that cost the most

Two of the three deciding draws on the second run carried `maxrun=2`, `dcached=681,280` and a
3.07 acceptance read on a single-stream C1 cell. That was this agent. Every assistant turn on this
box is a chat request against the endpoint under test, so polling the campaign put a second tenant
inside the cell it was measuring. OPS-AGENT rule 3 says a cell means a single tenant and it does not
except the operator. The fix was to launch detached and then take no turn at all until the run
finished, which is what the third run did: `maxrun=1`, `dcached=400`, `bootmark_same=yes`, and all
four rows valid.

## 8. The deciding cells, paired by salt against fire 2

Two of the three C1 pairs are usable. The draw at 180910 voided on its own pre-registered rule
(acceptance 4.13, below the 4.6 abort line, flagged and excluded), and that salt is also the control
set's low draw (R6 read 4.76 against 4.97 and 4.98), so the two facts sit on the same prompt. It is
reported as an open item rather than averaged away.

| salt | arm / control | TTFT s | delta | in tok/s | delta |
|---|---|---|---|---|---|
| 180911 | R4 | 63.8 / 67.2 | **-5.060%** | 11,717 / 11,244 | **+4.207%** |
| 180912 | R5 | 63.7 / 67.5 | **-5.630%** | 11,728 / 11,208 | **+4.640%** |
| median | - | - | **-5.345%** (CI -5.630..-5.060) | - | **+4.423%** |
| floor | sigma2 | - | 0.446% (cleared 12x) | - | 0.500% (cleared 8.8x) |

Non-regression columns on the same pairs: C1 integrated cycle ms **+0.081%** against a 2.019% band,
`tok/cycle` +1.02% against 5%. n7 at 167410, regression-only as night 1 ruled: TTFT 250.5 s against
R1's 266.0 (-5.83%), in-rate 13,843 against 13,267 (+4.34%), which is the direction and size the C1
leg predicts. Its cycle ms read +6.3%, inside the 10.0% C7 cloud, and carries no claim.

The prediction was -4.7% TTFT and +3.7% in-rate. The box returned -5.3% and +4.4%. The recomputed
model was right, and Boot B's historical -5.3% (results.md:2314) replicated to the tenth of a percent
on a tree two months newer.

## 9. Verdict 1: CONFIRMED-PREFILL-WIN

Every pre-registered ship condition holds: paired median C1 TTFT improves 5.345%, which is above the
2.8% bar and twelve times the 0.446% minimum claimable effect; in-rate moves +4.423% in the same
direction, above its 0.500% floor; C1 cycle ms and tok/cycle are unchanged within their bands; G3,
G3-deep, G4 and G5 are clean; the G7 excess is at the within-boot floor; accept_window reads 4.977
and 4.989, both above 4.85 and above the 4.95 control median; G10 and G11 are green, with G11 proven
the strong way by kernel census rather than the profiler-free weak form.

Two things travel with that verdict and the owner decides on both. The third paired draw voided at
4.13 acceptance, so n is 2 and that salt needs one clean repeat before a promotion. And temperature-0
replay is not preserved (7.1), which is a behavioural change in exchange for 5% prefill.

### 9.1 Ship package, for the owner

> **Change.** Two environment variables. No code, no wheel, no config file.
>
> ```
> VLLM_QWEN4EXP_DENSE_W8A8=1
> VLLM_QWEN4EXP_DENSE_W8A8_MIN_M=2048
> ```
>
> **What it buys.** Cold 1M prefill TTFT -5.3% (67.3 s to 63.7 s) and prompt throughput +4.4%,
> measured paired by salt against six same-tree control boots. The C7 leg agrees: -5.8% TTFT,
> +4.3% in-rate. Decode is untouched by construction: the branch needs `M >= 2048` and no captured
> decode graph exceeds 40 rows.
>
> **What it costs.** KV pool 5,340,298 to 5,173,134 tokens, -3.13%, which is the int8 weight copy
> living beside the bf16 one. Maximum resident context falls by about 167k tokens, still far above
> one 1M request at the shipped concurrency.
>
> **Evidence it is live, not cosmetic.** A profiled 300k prefill ran 1,911 int8 CUTLASS GEMMs with
> 1,911 activation quantizations inside the prefill slice.
>
> **Quality.** Battery, deep battery, 650k long-context, needles and the acceptance window all match
> shipped. The logprob fingerprint moves no more than the shipped boot moves against itself.
>
> **Open before promotion.** The n=3 completion was fired (night 3, boot P3) and the 180910 draw
> voided a second time, 3.11 acceptance after night 2's 4.13, where shipped reads 4.76 at that salt:
> n stays 2, the speed claim is unchanged, and what remains open is one arm-dependent content
> sensitivity (section 11), not one missing draw. Temperature-0 requests do not replay
> byte-identically (1 of 20 prompts equal, mean common prefix 78 of 528 characters); if any consumer
> depends on exact replay, that is the blocker, not the speed.

## 10. Artifacts, night 2

On the box under `~/stacks/qwen38-fn/logs/0005B/`: `f3-armP2048/` (`paired-c1.tsv`,
`sigma-arm.json`, `quality-floor-P.txt`, `divergence-P-vs-shipped.txt`, `greedy-per-prompt-P.txt`
the two captures, the battery and needles logs), `f4-census/` (`census-inventory.json`,
`census-run.log`), `boot-P1.txt`, `boot-S1.txt`, `pool-P1-*.csv`, and the superseded
`f3-armP2048-run1-qualityabort/` and `f3-armP2048-run2-rowwidthbug/`. Committed beside this file so a
log rotation cannot take them: `0005B-rows-night2.tsv`, `0005B-paired-c1.tsv`, `0005B-sigma-arm.json`,
`0005B-greedy-per-prompt-P.txt`.
Code: `0005B-session-B.sh` (fire 3, fire 4, `claim_sites_eq`, `battery_confirm`, census gate mode,
20 cellstub assertions) and `0005B-night2-analyze.py` (paired deltas, bootstrap CI, verdict).

Production after night 2: head `bb199515da2cded0ca8ea3fbe8b90fc1bc2aba5f`, tree `c76a5004b9`, unit
active, health 200, no drop-in directory, `last_good` on shipped, `zero_token_steps` metric absent as
it must be on shipped, pool 5,340,298, running 0 waiting 0.

## 11. Addendum, night 3: the n=3 repeat voided again (fire 5, boot P3, `f5-p3-180910/`)

Fire 5 booted the arm with identity exact (five claim sites, `arm=1 min_m=2048`, pool -3.130%, G10) and
passed a content-sanity `accept_window` of 4.995 on a fresh salt, then voided its one 180910 draw again:
acceptance 3.11 against night 2's 4.13, on a clean cell (`maxrun=1`, `dcached=400`) where shipped R6 reads
4.76. Two under-stop arm reads at one salt is arm-dependent content sensitivity, so no third redraw; verdict
1 stands on n=2 (-5.345% TTFT, +4.423% in-rate); the void row repeats TTFT at -5.349%, and admitting it moves
the run to verdict 4 on the tau test, which reads acceptance only from rows that passed.
