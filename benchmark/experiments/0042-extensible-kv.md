# 0042: Extensible KV cache re-test on tree 286b4172a7 (E1)

Purpose: measure the extensible KV cache allocator on the shipped lane with everything else held at shipped values, and settle whether the lane's standing `--no-enable-extensible-kv-cache` is a live decision or a stale one. This is E1 of `experiments/0042-followups-plan.md`, and it is the owner's question Q4. The script is `experiments/0042-extensible-kv.sh`, fired once on the box at 2026-12-19 14:44:26Z and complete at 15:09:52Z, 1526 s, one campaign, one launch with no adopt, all 13 STATUS lines rc 0, no ABORTED file, no owner action.

Hypothesis, as funded. On this base, with `--gpu-memory-utilization 0.9453` held fixed, the extensible allocator gives a pool within 1 percent of 5,373,134 tokens or larger, and costs no more than 2 percent of single-stream decode. If both hold, OFF is a stale deviation from an upstream default and should be dropped. The extensible allocator is vLLM's virtual-memory path, where the KV pool is committed through driver page mappings instead of one contiguous `cudaMalloc`.

Why the question was still open. The lane turned the allocator off on 2026-11-03 on tree dev541 and dev542, and the serve script kept the opt-in hook open for exactly this re-test, with the comment `EXT_KV=1 opts back in for future measurement only` at line 148 and the gate at line 152. That November read sits 783 commits back, on a different pool era, and the lane recorded it two ways, a -7.2 percent step against the dev65 band and a 10.6 percent gap against the paired OFF mean. The November note itself closed with the condition that the probe gets redone. Separately, nobody had ever proved whether the virtual-memory path runs at all on the CMP 170HX with the community-patched driver. Only a boot answers that.

## Design

Three boots, one toggle, no file edits.

1. Control on the live shipped boot, no reboot. Cold 988k and one n7 draw, which is the Phase A control folded into this campaign.
2. Arm. A systemd user drop-in `~/.config/systemd/user/qwen38-fn.service.d/0042-extkv.conf` holding `[Service]` and `Environment=EXT_KV=1`, written by this run, with `systemctl --user daemon-reload` on the way in (`daemon-reload-create-20261219T145442Z.log`, rc 0) and on the way out (`daemon-reload-remove-20261219T150725Z.log`, rc 0). The run created the directory and removed it at the end. The removed conf is kept as evidence at `extkv/0042-extkv-e1a/0042-extkv.conf.removed-20261219T150725Z`. `EXT_KV` is read by the serve script through `${EXT_KV:-0}`, so no serve file is written and no file under the stack changes.
3. Shipped return, drop-in gone, one `deploy --no-git` boot, then the shipped-state assertions.

Both reboots are `deploy <head> --no-git` to HEAD `e814cd0a26`, tree `286b4172a7`, wheel `254f5daec0`, never `--wheel`, because the live boot runs the Rust frontend and holds `vllm-rs` open. The serve sha is `82d9ff4fdf71` (shipped form) on all three boots, and this run wrote no serve file.

Salts. Cold 303401 and n7 303701, the same two salts on both measurement boots. Reuse across a reboot is deliberate, because the prefix cache dies with the boot, so the same salt is cold on both, and OPS-AGENT names the same salt on another boot as a valid cross-boot comparison. Redraw slots 303501 and 303801 were not used.

One lane-state note before the fire. Phase 0 of this script refuses a lane carrying E2's staged serve copy at `logs/0042-serve-4x-1m.sh.repo`, and that copy was still on disk after E2, so the pre-flight renamed that single file to a timestamped name. It is one rename of one file by the runner under a narrow exception, not a change to any serve or stack file, and it is the same file E3's leftovers gate refuses on. E1's own leftovers gate is the reason it was needed. The artifacts record the resulting state only, `E2_STAGED_SERVE_PRESENT=no` in `IDENTITY.txt`, so the rename itself is the runner's statement and not something this capture proves.

## Boots

Each boot is placed by its own `enable_extensible_kv_cache` label on `/metrics`, read from the `vllm:cache_config_info` body captured per boot.

| boot | reboot | EXT_KV in serving tree | label | MainPID | worker pids PP0 PP1 PP2 PP3 | num_gpu_blocks | pool tokens |
|---|---|---|---|---:|---|---:|---:|
| control (live, no reboot) | 0 | `<absent>` | False | 100051 | 100428 100431 100429 100430 | 1800 | 5,373,134 |
| extkv arm | 1 (143 s) | `EXT_KV=1` | True | 107877 | 108257 108255 108256 108258 | 1784 | 5,325,373 |
| shipped (return) | 2 (143 s) | `<absent>` | False | 113922 | 114301 114303 114304 114302 | 1800 | 5,373,134 |

The label is the gate, not a log string. The boot-log dump line `'enable_extensible_kv_cache': False` can only exist where False is non-default, so on the arm the key is absent from the dump and its absence proves nothing. Four readings place a boot, the metric label, the executor warning `Disabling the extensible KV cache:`, the serving-tree `EXT_KV` read at MainPID and direct-children level, and the boot window. The arm read `ARM_STATE=ON`, the two OFF boots read `ARM_STATE=OFF_UNTOGGLED`, and cells fired only on the boot that read ON.

Geometry was flat on all three boots, which is what makes the pool number comparable. Group sizes `(3232, 3232, 3232, 3232, 8, 3232)`, `kv lcm block sizes 3232`, `block_size="3232"` on the metric labels, `gpu_memory_utilization="0.9453"`, `'block_size': 1616`, `'prefix_match_unit': 16`, `BLOCK3232_COUNT=4`, `max_num_batched_tokens': 9728`, `'num_speculative_tokens': 4`, `kv_cache_host_pinned=False`, `prefix_cache_retention_interval=0`, and `ERROR_COUNT=0` on each boot. Per-rank weight loads are identical on all three boots, PP0 34.18 GiB, PP1 and PP2 30.41 GiB, PP3 33.36 GiB, so the toggle moved no bytes into or out of the model.

## The hardware question, settled yes

The virtual-memory path runs on these cards. On the arm boot all four ranks report the allocator extending the pool, at `extensible_kv_cache.py:569`, one line per rank with its own GiB figure: PP0 `Extended KV cache to 1784 blocks (22.00 GiB)`, PP1 and PP2 `(17.53 GiB)`, PP3 `(23.37 GiB)`. The four ranks also print `Memory after warmup:` at `extensible_kv_cache.py:726`, PP0 27.47 GiB free, PP1 31.25, PP2 31.27, PP3 28.08, each with 0.02 to 0.03 GiB committed to the KV cache and 1.76 to 1.9 GiB kept for transient. There is no refusal and no fallback. `Disabling the extensible KV cache:` reads ABSENT with count 0, the FABRIC decline warning at `utils/vmm_driver.py:416` reads ABSENT, both IMEX lines read ABSENT, `Remapping the KV cache from` reads ABSENT, and the arm gate's `FALLBACK_REASON=ABSENT`. Two of those absences were designed for. Both IMEX lines need `EXPORTS_FABRIC` in the KV-cache access set, which a lane with no KV connector does not have, so they cannot fire here.

One warning did fire, and it is the whole capacity story: `gpu_memory_utilization=0.9453 caps this instance at 59.93 GiB, keeping 1.73 GiB of free device memory out of the KV cache`, printed once, by Worker_PP0. The shipped util is a ceiling the extensible path honours, so it holds back memory that the path can see and would otherwise use.

## Result

| reading | control | arm | shipped return |
|---|---:|---:|---:|
| label | False | True | False |
| pool tokens | 5,373,134 | 5,325,373 | 5,373,134 |
| num_gpu_blocks | 1800 | 1784 | 1800 |
| maximum concurrency at 1M | 5.37x | 5.33x | 5.37x |
| PP0 `Available KV cache memory` | 23.08 GiB | 23.36 GiB | 23.08 GiB |
| cold sustained tok/s | 226.47 | 202.24 | not run |
| cold TTFT s | 60.81 | 60.74 | not run |
| cold acceptance window | 4.947 | 4.914 | not run |

Capacity, the primary reading and not a timing column. The arm pool against the control pool moves `5,325,373 - 5,373,134 = -47,761` tokens. As a share of the control reading that is `-47,761 / 5,373,134 * 100 = -0.89 percent`. The block count moves 16 blocks, from 1800 to 1784, and 16 blocks at the 3232-token block size is 51,712 token slots, of which 47,761 are usable pool at this geometry.

Explaining the block count, which item 4 of the design requires before any pass or fail call. The arm's 1784 against 1800 is not a geometry change, since every geometry literal reads flat on both boots. It divides cleanly: `5,373,134 / 1800 = 2,985.07` tokens per block on the control and `5,325,373 / 1784 = 2,985.07` on the arm, so the two pools differ only by block count, and `16 * 2,985.07 = 47,761` to the token is the whole loss. The 3232 literal is the lcm block size across the six groups, not the tokens per block of the aggregate pool. The two paths size that block count from different measurements. The shipped path takes the static util estimate and reports 23.08 GiB available on PP0. The extensible path sizes from memory actually measured after warmup and CUDA graph capture, and on this boot that route reported PP0 at 23.36 GiB available, so it found more room in its own accounting and still settled on 16 fewer blocks. The only sizing decision the arm printed that the control printed nowhere is the caps warning, which holds PP0 to 59.93 GiB and keeps 1.73 GiB of free device memory out of the cache, so the shipped util is honoured as a ceiling on a path that can see the memory it is told to leave. The byte arithmetic behind those 16 blocks is not in this capture and does not reduce to PP0's 1.73 GiB, because the block count is equalized across four ranks that price the same 1784 blocks at 17.53 to 23.37 GiB, so the binding rank is not identified at INFO.

Pre-declared bars, fixed before the fire:

- Interesting, `+1 percent at 5,373,134 * 1.01 = 5,426,865` tokens. The arm read 5,325,373. NO.
- Sixth 1M resident, needs 6,000,000 tokens. The arm read 5,325,373. NO.
- Cold decode sustained at or above `225.3 * 0.98 = 220.8` tok/s. The arm read 202.24. FAIL.
- Cold TTFT at or below `60.90 * 1.02 = 62.12` s. The arm read 60.74. PASS.
- Restore-boot pool equals control-boot pool, 5,373,134 equals 5,373,134. YES, and this is the toggle-clean check, not a gain.

Cold decode, one draw per arm at the same salt on two boots. Sustained aggregate control 226.47 against arm 202.24. The division is `(202.24 - 226.47) / 226.47 * 100 = -24.23 / 226.47 * 100 = -10.70 percent`. Acceptance window 4.947 against 4.914, a gap of 0.033, which is inside the script's `ACC_MATCH_TOL = 0.1`, so the two draws are matched at the acceptance term and the rate comparison is not a content artefact. TTFT 60.81 against 60.74, `(60.74 - 60.81) / 60.81 * 100 = -0.07 / 60.81 * 100 = -0.11 percent`. Guards on both draws: bg drafts 0 before and after, preemptions 0, `tail_match_frac` 1.0, `BOOTMARK-SAME=yes`, `delta_tokens=998669` on both, `delta_drafts` 847 against 853.

The block's own verdict on sustained is RESOLVED REGRESSION against the 220.8 bar, and its stated resolution basis is in the verdict block. The measured acceptance-matched cold spread across the captured draws is 2.57 percent, the measured boot term is 2.178 percent, and OPS-AGENT puts one draw's floor at 7.0 percent. The observed gap of 10.70 percent clears the 7.0 percent floor, so one draw per arm is enough to read this column at this size. TTFT is the one cold column whose bar is resolvable on one draw on its own terms, because its measured draw-to-draw spread is 0.74 percent and the 2 percent bar sits above that noise.

Cadence, n7 at concurrency 7, one draw per arm, derived and not measured. `cycle_int_ms` is null in every captured cell on this base with basis `no-cycle-interval`, because the direct instrument needs `vllm:zero_token_steps_total`, which this tree does not publish. The cycle figure is therefore `1000 * tokens-per-cycle / median window rate`. Control `ctl-n7-303701.json` reads acceptance 4.990, tok/cycle 34.93, median window rate 883.2 tok/s over a 30.2 s plateau of 64 ticks, which gives `1000 * 34.93 / 883.2 = 39.549 ms`. Arm `exkv-n7-303701.json` reads acceptance 4.982, tok/cycle 34.87, median window rate 833.9 over 32.2 s of 69 ticks, which gives `1000 * 34.87 / 833.9 = 41.824 ms`. The gap is `(41.824 - 39.549) / 39.549 * 100 = +2.275 / 39.549 * 100 = +5.75 percent`. The design withdrew any bar on this column before the fire, and the column decides nothing here for two reasons. The 5.75 percent sits under the 7.0 percent one-draw floor, and the control tok/cycle of 34.93 sits off the 34.0 to 34.9 band, which makes it a report rather than a read. Because cycle ms is derived from the rate, this column is the same measurement as the sustained column and adds no independent evidence.

November corroboration, established from the record rather than asserted. The earlier ON-arm cold decode figures are in `benchmark/results.md:4559`, sustained 189.5 on the dev541 boot and 184.7 to 184.8 on dev542, against the OFF arm at 207.7 and 210.8 on the same 9-patch series with the flag removed. The percentage the lane recorded then is -7.2 percent, at `benchmark/results.md:4516` and again at `:4565`, where the verdict reads `the -7.2% decode step of the dev541 boot was the extensible KV page mapping`. That figure is anchored on the dev65 band, computed as `(204 - 189.5) / 204`. The plan re-derives the same cells against the paired OFF mean, `benchmark/experiments/0042-followups-plan.md:328-329`, ON mean 187.1 against OFF mean 209.25, which is `22.15 / 209.25 * 100 = 10.6 percent`.

Two independent bases do reproduce the regression. Base one is November's data, a different tree 783 commits back at a different util and pool era, reading a 7.2 to 10.6 percent decode loss depending on the anchor. Base two is this run's data, same tree, same serve script, matched acceptance, reading 10.70 percent. They agree in sign and land in the same size class, and this run's figure is nearer the paired framing than the band framing. There is no third independent base in this run, because the cadence column is derived from the same rate the sustained column reports. Two framings of one November cell set are also not two bases.

## Limits of this read

This compares one candidate boot against one control boot on the same tree with the same serve script. The design gives each arm one boot, and the boot term needs two boots per arm, so this run cannot fully separate an arm effect from a boot effect. The crossed run of 2026-12-19 measures that term at 2.178 percent for one arm on its own two boots at this shape, and the observed decode gap of 10.70 percent is five times that term, which is why the column reads as resolved rather than as noise. The gap is not, however, a point estimate. Treat it as a sign and a size class. The run certifies nothing and changes no shipped default. That call is the owner's.

What the run does not measure. It does not read the accept-window phase, so the standing acceptance figure of record stays where the draft-head work left it. It does not run the redraw slots. It does not test the extensible path at `gpu_memory_utilization` 1.0, which is the pairing November found largest, at pool 5,468,656, and the design held util fixed on purpose, so the 1.73 GiB that the 0.9453 cap keeps out of the cache is still unpriced here.

## Cost against the budget

The plan budgets E1 at 29 minutes, plus 14 minutes for the Phase A control cells that this campaign folded in, so 43 minutes for the work the campaign actually did, and 43 minutes again as its own worst case with one cold and one n7 redraw. The run took 1526 s, which is 25 minutes 26 s. Against 43 planned that is 17.7 minutes spare, and against the E1-only line of 29 minutes it is 3.6 minutes spare. The two 143 s reboots account for 286 s of it, and no redraw slot was fired.

## Restore and shipped-state assertions

The run put the box back and asserted it. `DROPIN_PRESENT=no`, `DROPIN_DIR_PRESENT=no` with the directory empty, `UNIT_DROPIN_PATHS=DropInPaths=` and `UNIT_ENV=Environment=` both empty on the return boot, and the removed conf archived. The final boot re-asserted HEAD `e814cd0a26`, tree `286b4172a7`, `DIRTY=0`, wheel `254f5daec0`, serve sha `82d9ff4fdf71` in the shipped form that this run never wrote, `EXT_KV=<absent>` on the serving tree, `ARM_STATE=OFF_UNTOGGLED`, label `enable_extensible_kv_cache=False`, pool back to `5,373,134` with `num_gpu_blocks=1800`, `EXTENDED_TO_LINES=0`, `DISABLE_LINES=0`, `ERROR_COUNT=0`, `PARTITION_VALUES_LIVE=13,12,12,11`, `PP transport: NCCL`, the Rust frontend line with no `Frontend selection:` line, and the int8 arms still off. Health 200, `state/last_good` promoted on the return boot at `20261219T150948Z`.

Conclusion: the allocator works here and costs decode, so it does not earn a place in the lane. The virtual-memory path is proven on the CMP 170HX patched driver, which closes the hardware question that no offline read could reach. It buys no capacity at shipped util, since the pool fell 0.89 percent and cleared neither the +1 percent bar nor the sixth-resident bar, and it costs 10.70 percent of single-stream decode on the same tree that serves production, reproducing the November read on a second independent basis. The lane keeps the allocator OFF. `EXT_KV=1` stays in the serve script as the opt-in hook, and it is now a probe with a measured answer behind it rather than an untested door. What would reopen this: an upstream change to the mapping locality that the November note named as the mechanism, or a decision to run at util 1.0, where the 1.73 GiB cap warning disappears and the pool side of the trade has never been measured on this base.

Evidence: durable copy `experiments/evidence-1218/extkv/0042-extkv-e1a/`, kept untracked, with the campaign log, the idle samples and the local start stamp alongside it at `experiments/evidence-1218/extkv/`. The `boot-window-control.log` is gzipped at 234,825 bytes from 6,829,536, and the whole tree is 844 KB against 7.2 MB at the origin. Box copy `~/stacks/qwen38-fn/logs/0042-extkv-e1a/`. The `/tmp/probe-1218/extkv/` path is the origin. Design of record: `experiments/0042-followups-plan.md`, E1 section.
