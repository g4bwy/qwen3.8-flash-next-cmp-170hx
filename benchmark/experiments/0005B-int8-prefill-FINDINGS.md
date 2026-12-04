# 0005B night 1 findings: the estimator, the shipped quality floors, the re-anchor-v2 cloud

Scope of this file: SPEC 6.1 step 0, fire 1 (R005-A2, the shipped G3-G8 quality reference) and
fire 2 (re-anchor-v2, six control boots read with the integrated-cycle estimator). Fires 3 and 4
(arm P and the G11 census) are night 2 and are only priced here, not run.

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
