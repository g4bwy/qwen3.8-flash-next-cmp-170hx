# 0042: draft-head A/B on tree 286b4172a7

Purpose: test whether patch 2's vocab-truncated draft head still earns the about 9 percent single-stream saving at 49,508 rows. The README sentence and the patches table row both trace to an October read on a 40,000-row head, 39,532 rows as built.

Toggle: one rename inside the model directory, `mv $MODEL/mtp_draft_vocab_ids.pt $MODEL/mtp_draft_vocab_ids.pt.0042-off`, plus a reboot. `vllm/models/qwen4_exp/nvidia/mtp.py:536-539` gates the head on `os.path.exists` at model init, so the choice is baked per boot and one boot cannot host both arms. With the name gone `draft_lm_head` stays None, `load_weights` drops every `draft_lm_head` name, and `compute_logits` scores the target head installed by `load_eagle_model`. Arm B has no positive marker: `MTP drafter scores a 49508-token draft vocabulary` at mtp.py:563 is the only line that separates the arms, so its absence is the proof.

Run: 2026-12-18 17:21:52Z to 17:39:16Z, HEAD e814cd0a26, tree 286b4172a7, DIRTY 0, wheel 254f5daec0, serve sha 82d9ff4fdf71 on every boot. Arm A borrowed the 0039 cert boot, MainPID 14347, since the shipped lane already is arm A. Renamed, rebooted 146 s to arm B at MainPID 39903 with claim count 0 and gates green, then cold at salt 302101, n7 at 302201, accept window at 302101. Restored and rebooted 143 s to the shipped arm at MainPID 45760 with the claim line present. The symlink returned with inode 117965086, target `vocab/mtp_draft_vocab_ids.pt` and sha 5de6cf378bf8, equal to the phase 0 record. 11 STATUS lines rc 0 for this campaign, no ABORTED file, no owner action; the file's 12th line, `IDENTITY-FAIL rc=2`, is the 16:35:35Z attempt that stopped at its identity gate before any toggle. Evidence `/tmp/probe-1218/draft-head2/0042-draft-head/`. Durable copies of the run directories cited in this record are under `benchmark/experiments/evidence-1218/`, which stays untracked. The `/tmp/probe-1218/` paths are the origins.

| cell | arm | plateau cycle ms | tok/cycle |
|---|---|---:|---:|
| cold-302101 | B | 23.17 | 4.42 |
| cold-300101 | A | 22.88 | 5.00 |
| cold-300301 | A | 22.79 | 4.98 |
| n7-302201 | B | 45.22 | 32.43 |
| n7-300401 | A | 43.01 | 31.50 |
| n7-300501 | A | 39.71 | 30.22 |

Filter defect: the verdict block's cleanliness guard keeps only rows with `tail_match_frac >= 1.0`, which discarded every n7 row on this tree, arm A included, because no n7 draw here has ever exceeded 0.857. It also dropped the arm B cold draw at match 0.625 and the cert's 300201 outlier at 0.0. Both deciding columns printed NO-READ. The NO-READ came from the filter rather than from the data.

Recomputed offline with `/tmp/probe-1218/analysis1218.py`, the rule that reproduces the four published arm A cycle figures 43.01, 39.71, 40.38 and 39.51. Arm B's n7 plateau is real: 96 ticks over a 34.72 s window, median rate 717.15, cycle 45.22 ms at 32.43 tok/cycle, clear of the 10 s floor. Paired to the nearest arm A tokens per cycle, B 45.22 against 300401 at 43.01 and 31.50, arm B is 5.15 percent slower raw and 2.12 percent slower normalised to matched tok/cycle. Both are under the 7 percent single-draw floor, so neither is a read. Cold reads 23.17 against 22.88, 1.26 percent, void on an 11.6 percent tok/cycle gap; pairing to cold-300301 reads 1.65 percent. Arm B's 32.43 tok/cycle also sits outside the design's 34.0 to 34.9 read band.

What arm B gained, both costs of the patch. Accept window A MEAN 4.950 against B MEAN 4.982 at n=3 each, 0.65 percent. The truncated head covers 49,508 of 248,320 ids, 19.94 percent, and scores 5.02 times fewer candidates per draft step, so the 198,812 dropped ids are worth about 0.032 accepted tokens. Pool A 5,373,134 against B 5,423,880, plus 50,746 tokens on arm B. The shipped figure reproduced digit for digit on the return boot, so the delta is a config difference and not boot scatter, and the design's expected flat pool line did not hold.

Calibration, the durable result. Removing the 49,508-row head frees 49,508 x 2,560 x 2 = 253,480,960 bytes, and 253,480,960 / 50,746 measured tokens = 4,995 bytes per KV token. The repo priced capacity at 4,260 bytes per token, taken from one rank's `Available KV cache memory` display under an assumed rank identity, so it over-predicts a token gain: the same 1,017,917,440-byte difference prices at 238,948 tokens at 4,260 against 203,787 at the calibrated 4,995, and the gap 238,948 - 203,787 = 35,161 is 35,161 / 203,787 * 100 = 17.25 percent on the corrected base and 35,161 / 238,948 * 100 = 14.72 percent on the larger over-predicted base. The plan's 238,948 token and 4.45 percent reading of that difference becomes 203,787 tokens and 3.79 percent. Read 4,995 as a one-pair calibration, not a constant of the geometry.

Verdict: NOT-MEASURED. The about 9 percent and 8.7 percent figures are October reads on a 40,000-row head. No surviving read on this tree at 49,508 rows exceeds about 2 percent.

Next measurement, designed but not run: repeat the n7 pair on arm B at salts 300551 and 301001 against the certified arm A draws at those salts, 40.38 ms at 34.0 tok/cycle and 39.51 at 34.1. Same salt on a fresh boot cancels the content lottery and forces matched tok/cycle, so it is the only design that can put this gain above or below the floor. Two reboots, about 22 minutes at the boot walls seen here.

## Same-salt follow-up

Run: 2026-12-18 18:12:31Z to 18:31:48Z, tag `ss1`, mode same-salt, tree 286b4172a7, HEAD e814cd0a26, DIRTY 0, wheel 254f5daec0, serve sha 82d9ff4fdf71 on every boot. Arm A was not fired. It is the four transcribed constants of the boot pid 14347 pair and cert draws, read again here at the two design salts. Arm B booted once at pid 48667, 143 s wall, claim count 0, pool 5,423,880, gates green, and fired n7 at 300551 in 431 s and n7 at 301001 in 433 s. The return boot is pid 57186, 146 s, claim line present, pool 5,373,134, artifact back at inode 117965086 with the recorded target and sha. 10 STATUS lines rc 0, no ABORTED file. Both cells bg drafts 0 before and after, preemptions 0, `BOOTMARK-SAME=yes`. This mode fires the n7 cell only and skips the accept-window phase, so the 4.90 acceptance floor was not read. Evidence `/tmp/probe-1218/same-salt/0042-draft-head-ss1/`.

| salt | arm A cycle ms | arm A tok/cycle | arm B cycle ms | arm B tok/cycle | arm B acc win | arm B plateau s | arm B median rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| 300551 | 40.380 | 34.01 | 44.360 | 33.40 | 4.7710 | 35.23 | 752.85 |
| 301001 | 39.509 | 34.13 | 46.327 | 31.47 | 4.4953 | 34.72 | 679.24 |

Result: arm B is slower on both salts, same direction, both outside the 7 percent single-draw floor. Two framings of one pair of differences, and they differ by the denominator. Cost of removing the patch, over arm A: 3.980 / 40.380 = 9.86 percent and 6.818 / 39.509 = 17.26 percent. What the patch buys, over arm B: 3.980 / 44.360 = 8.97 percent and 6.818 / 46.327 = 14.72 percent, pair mean (8.97 + 14.72) / 2 = 23.69 / 2 = 11.84 percent. The figure of record is about 12 percent.

Caveat on the cadence column: cycle ms here is derived, `1000 * concurrency * acceptance / median_rate`, and it is not timed. The direct instrument needs `vllm:zero_token_steps_total`, which `experiments/0005-int8-dense-SPEC.md` places on the counter tree only, and this base publishes no such counter, so both JSON rows carry `cycle_int_ms: null` with basis `no-cycle-interval`. Cadence and throughput are one measurement, so the sustained column adds no independent evidence. The normalised ms-per-token column reduces to 1000 / median_rate, and the verdict block's combined +19.53 percent, (11.87 + 27.18) / 2 = 39.05 / 2, is a rate ratio that acceptance dominates. It is not the head's cost, and this record quotes the cycle framings above.

Floor, no draws involved: the truncation skips 248,320 - 49,508 = 198,812 rows of 2,560 columns at 2 bytes = 1,017,917,440 bytes per pass, times the 4 draft passes per step = 4,071,669,760 bytes, and 4.0717 GB / 1,330 GB/s = 3.06 ms per step, which is 3.06 / 40.380 = 7.58 percent of an arm A cycle. The measured deltas 3.980 ms and 6.818 ms both clear it. 1,330 GB/s is the measured pure-read ceiling at the idle probe clock, and 895 GB/s is the in-situ rate in THEORY.md 3.3, so read 3.06 ms as the optimistic end.

Limit on confidence: boot aliasing. Arm A is four constants transcribed from boot pid 14347 and arm B is one fresh boot pid 48667, so arm and boot cannot be separated, and the 7.1 percent cycle-ms spread documented across four shipped boots applies in full. The defensible statement is about 12 percent, 11.84 - 7.1 = 4.7 to 11.84 + 7.1 = 18.9 percent. The filter is no longer the limit. The artifact's own caveat puts it plainly: RESOLVED here means above the floor in both pairs, and it says nothing about boot noise.

Acceptance is unstable and stays reported as unstable. The full head should draft at least as well. The accept-window cell reads arm B higher by (4.982 - 4.950) / 4.950 = 0.65 percent at n=3, and these n7 draws read arm B lower by (4.7710 - 4.857932) / 4.857932 = -1.79 percent and (4.4953 - 4.875376) / 4.875376 = -7.80 percent. Three reads, two directions. The 0.65 percent from the only cell that measures acceptance is the figure of record, and the two n7 deltas are content. The same-salt mode never touched the accept window, so this run holds no acceptance floor.

Window-rule check: recomputing both arm B plateaus over a fixed 20 s window taken from the head of the tick series reads 45.150 ms and 46.853 ms, so 4.770 / 40.380 = 11.81 percent and 7.344 / 39.509 = 18.59 percent, and anchoring the same window at the adaptive window start reads 11.46 and 18.32 percent. Direction and size survive the anchor, so the 70 percent rule is not the source of the effect.

Why the first run landed at 2.12 percent: its single draw read 45.222 ms at 32.43 tok/cycle, which against the arm A pair mean (40.380 + 39.509) / 2 = 39.9445 is 5.278 / 39.9445 = 13.21 percent. The pairing rule matched it onto n7-300401 at 43.01 ms and 31.50 tok/cycle, the nearest tok/cycle, and that draw's acceptance sat at 4.50 off the control band, which `experiments/0041-n7-pair.md` already records as not comparable. The rule, not the draw, produced the small figure. Any future arm B read against a cert-era tok/cycle match inherits that trap.

Next, to break the aliasing rather than to add draws at one boot. Option 1: 4 boots, both salts on each arm twice, 8 cells and 3 reboots, about 75 minutes at the plan's 9 minute cell wall and the 143 to 146 s boots measured here, which reaches roughly plus or minus 3 percent. Option 2: 4 boots with one cell each and the arms alternating, 4 cells and 3 reboots, about 40 minutes, which settles the sign and estimates the boot term and leaves the interval alone. Option 2 is the cheaper answer to the question the docs actually need.

Verdict: MEASURED, about 12 percent of decode step time, sign fixed in the same direction on both salts, provisional to the boot term. This supersedes the NOT-MEASURED line above for the gain. The 0.65 percent acceptance cost, the 50,746 pool tokens and the 4,995 bytes-per-KV-token calibration stand unchanged. [SUPERSEDED 2026-12-19 by the Crossed confirmation below: the 12 percent figure is the one this block corrects, and the boot term it was provisional to is now measured.]

## Crossed confirmation, 2026-12-19

Purpose: break the boot aliasing rather than add draws at one boot, which is what the previous two blocks left open.

Run: 2026-12-19 11:54:19Z to 13:01:30Z, 4031 s, tag `x1`, mode crossed, tree 286b4172a7, HEAD e814cd0a26, DIRTY 0, wheel 254f5daec0, serve sha 82d9ff4fdf71 on every boot. Five boots, four reboots of 142 s, 147 s, 148 s and 146 s. Eight cells, 8 of 8 read, every STATUS line rc 0, no ABORTED file, no owner action, shipped state asserted on boot 4. Evidence `/tmp/probe-1218/crossed/0042-draft-head-x1/`, box copy `~/stacks/qwen38-fn/logs/0042-draft-head-x1/`.

Schedule: `0:A:2 1:B:2 2:A:2 3:B:2 4:A:0`, both salts on two boots per arm, verification boot with no cell at the end. Boot 0 is the live boot, adopted with no reboot, banner 2026-12-18 18:29:38. The toggle is read at model init, so the arms alternate across reboots, and each boot-matched pair compares the arms on adjacent boots. This mode fires the n7 cell only, with no cold cell and no accept-window phase, so the 4.90 acceptance floor is not read again.

| boot | arm | cells | pid | claim count | pool tokens | file |
|---|---|---:|---:|---:|---:|---|
| 0 | A | 2 | 57186 | 1 | 5,373,134 | `boot-0-A.txt` |
| 1 | B | 2 | 68505 | 0 | 5,423,880 | `boot-1-B.txt` |
| 2 | A | 2 | 76939 | 1 | 5,373,134 | `boot-2-A.txt` |
| 3 | B | 2 | 85507 | 0 | 5,423,880 | `boot-3-B.txt` |
| 4 | A | 0 | 94020 | 1 | 5,373,134 | `boot-4-A.txt` |

Claim count and pool are independent proofs of the arm and they agree on all four measurement boots: the claim line at mtp.py:563 plus pool 5,373,134 on A, the absent claim line plus pool 5,423,880 on B. Gates green on every boot, `BLOCK3232_COUNT=4`, `max_num_batched_tokens': 9728`, `'num_speculative_tokens': 4`, `ERROR_COUNT=0`, `BOOTMARK-SAME=yes` per cell, bg drafts 0 before and after, preemptions 0. The artifact returned at inode 117965086 with target `vocab/mtp_draft_vocab_ids.pt` and sha 5de6cf378bf8, equal to the phase 0 record.

Paired differences in plateau cycle ms, arm B minus arm A, positive meaning arm B costs more per decode cycle. Each cell has 1 qualifying plateau row.

| salt | pair | arm A boot and cycle ms | arm B boot and cycle ms | division | percent | ms |
|---|---|---|---|---|---:|---:|
| 300551 | 1 | boot 0, 43.674 | boot 1, 44.998 | (44.998 - 43.674) / 43.674 * 100 | +3.032 | +1.324 |
| 300551 | 2 | boot 2, 43.437 | boot 3, 47.023 | (47.023 - 43.437) / 43.437 * 100 | +8.256 | +3.586 |
| 301001 | 1 | boot 0, 41.485 | boot 1, 44.562 | (44.562 - 41.485) / 41.485 * 100 | +7.416 | +3.077 |
| 301001 | 2 | boot 2, 42.378 | boot 3, 45.298 | (45.298 - 42.378) / 42.378 * 100 | +6.889 | +2.919 |

All four carry the same sign. Within salt 300551 the pairs are 5.225 points apart, within salt 301001 they are 0.527 points apart.

Statistics. E = (+3.032 + +7.416 + +8.256 + +6.889) / 4 = +25.593 / 4 = +6.398 percent. sd of the four differences = 2.314 points on 4 - 1 = 3 degrees of freedom. Half-width from the differences = 3.182 * 2.314 / sqrt(4) = 3.182 * 2.314 / 2.000 = 3.682 percent. Boot term R, the same arm on its own two boots = (0.545 + 2.129 + 4.401 + 1.637) / 4 = 8.712 / 4 = 2.178 percent. One-boot sigma = 2.178 / 1.128 = 1.931 percent, so half-width from the boot term = 2 * 1.931 = 3.862 percent. H takes the wider, 3.862. Interval = 6.398 +/- 3.862 = +2.537 to +10.260 percent. Verdict as printed: sign agreement at both salts, flat test |+6.398| + 3.862 = 10.260 < 7.1 no, over its interval 6.398 > 3.862 yes, over the boot term 6.398 > 2.178 yes, so RESOLVED. Four boots contributed cells, and the boot term rests on two boots per arm, one degree of freedom each, so a figure tighter than about twice the observed boot term is out of this design's reach.

Boot-noise calibration. OPS-AGENT documents a 7.1 percent plateau cycle-ms spread across four shipped boots of one tree, and the crossed read against it is 6.398 / 7.1 = 0.901, with bounds 2.537 / 7.1 = 0.357 and 10.260 / 7.1 = 1.445, so the interval is not wholly outside that borrowed figure. This run measures its own boot term at 2.178 percent, which is the number to use going forward at this shape. The same calibration explains the previous block: arm A at salt 300551 reads 43.674 here on pid 57186, 43.437 here on pid 76939, and 40.380 on the reference boot pid 14347 whose constants the same-salt pair used. Against the mean of this run's two arm A boots, (43.674 + 43.437) / 2 = 87.111 / 2 = 43.555, that reference is (43.555 - 40.380) / 43.555 * 100 = 3.175 / 43.555 * 100 = 7.29 percent faster, or 3.175 / 40.380 * 100 = 7.86 percent on its own denominator. Boot by boot, (43.674 - 40.380) / 43.674 * 100 = 7.54 percent and (43.437 - 40.380) / 43.437 * 100 = 7.04 percent. Same tree, HEAD, wheel and serve sha on all three boots, so the gap is the boot, and the same-salt pair charged a fast boot to the head. That is why 11.84 percent was too high.

Floor tension. The skipped traffic is 198,812 rows of 2,560 columns at 2 bytes over 4 passes = 4,071,669,760 bytes per step, which prices at 4,071,669,760 / (1,330 x 1e9) = 3.061 ms per step at the pure-read ceiling, and 3.061 / 42.744 * 100 = 7.16 percent of this run's arm A cycle mean (43.674 + 41.485 + 43.437 + 42.378) / 4 = 170.974 / 4 = 42.744 ms. The measured mean gap is 2.727 ms, which is 2.727 / 3.061 * 100 = 89.1 percent of the floor, so the cross-check did not clear and the head does not cost its full byte weight in wall time. 3.061 ms is the smallest defensible floor, because a lower read band raises it, and the 895 GB/s in-situ rate of THEORY.md 3.3 puts the same traffic at 4,071,669,760 / (895 x 1e9) = 4.549 ms, further above the measured gap. Read every byte-model estimate of a draft-step saving on this box as an upper bound.

Columns that carry no weight. Every row prints `cycle_int_ms: null` with basis `no-cycle-interval`, because the direct instrument needs `vllm:zero_token_steps_total`, which `experiments/0005-int8-dense-SPEC.md` places on the counter tree only and this base does not publish. Cycle ms stays derived as `1000 * concurrency * acceptance / median_rate`, so cadence and throughput are one measurement and the artifact's rate-ratio column is algebraically 1000 / median_rate. `tail_match_frac` spans 0.508 to 0.956 here, prints on every row, gates nothing. The accept-window phase was skipped again, so 0.65 percent, (4.982 - 4.950) / 4.950, from the 2026-12-18 accept-window cell stays the only acceptance measurement of record, and the pool delta stays 5,423,880 - 5,373,134 = 50,746 tokens.

Verdict: on tree 286b4172a7 the vocab-truncated draft head is worth about 6 percent of decode step time, E = 25.593 / 4 = 6.398 percent with interval +2.537 to +10.260 percent, slower per decode cycle for the full head on all four boot-matched pairs, and that is the figure of record in place of 11.84 percent. This supersedes the `MEASURED, about 12 percent` line above. The 0.65 percent acceptance cost, the 50,746 pool tokens and the 4,995 bytes-per-KV-token calibration stand unchanged. Nothing further is owed on the aliasing question; the design that answered it is this one.
