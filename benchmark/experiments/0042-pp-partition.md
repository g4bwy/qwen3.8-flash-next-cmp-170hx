# 0042: PP layer partition probe on tree 286b4172a7 (E2)

Purpose: test whether the shipped `13,12,12,11` layer split still earns its KV pool. This is E2 of `experiments/0042-followups-plan.md`. The script is `experiments/0042-pp-partition.sh`, run detached on the box once, fired 2026-12-19 13:25:38Z to 13:33:42Z, pid 96194, exit 0, one campaign, all 11 STATUS lines rc 0.

Hypothesis, as funded. The pool caps at the one stage that has the least memory per KV byte after its weights load. One stage binds the pool while another keeps most of its card budget unused. The plan moved a resident layer from the binding stage to a stage with slack and expected the pool to rise. The funded candidate was `12,12,12,12`, which takes layer 12 off PP0 and gives it to PP3, the plan's reading of a stage with slack. Predicted direction was up, magnitude `between 0 and +10.6 percent from the weight term alone (2.45 / 23.08)`. That prediction put the binder at PP0.

## Design

Three changes on the box, in this order, then two reboots, then a full restore.

1. Sync of serve script `patchset/serve-4x-1m.sh` from the reviewed repo copy. The shipped line 54 hard-codes the split, so a systemd drop-in cannot beat it. The reviewed copy rewrites that line once to `export VLLM_PP_LAYER_PARTITION="${VLLM_PP_LAYER_PARTITION:-13,12,12,11}"`, so an outer environment value now wins and the default does not change. The sync is one code line, recorded as `serve-sync-code.diff`, and the full serve diff is `serve-sync.diff` (`DIFF_HUNKS=3 CODE_HUNKS=1`). Before the sync the box serve sha is `82d9ff4fdf71` (shipped, line 54 in the old form); after the sync it is `81cb90fdb4d4` (reviewed). `BOX_AFTER_SHA` line and `SERVE_SHA` on the candidate boot both read `81cb90fdb4d4`.
2. A drop-in `~/.config/systemd/user/qwen38-fn.service.d/0042-partition.conf` holding `[Service]` and `Environment=VLLM_PP_LAYER_PARTITION=12,12,12,12`, written by this run, then `systemctl --user daemon-reload` once on the way in (`RELOAD-create rc=0`) and once on the way out (`RELOAD-remove rc=0`). The run created the directory (`DIR_PREEXISTING=no`) and removed it at the end. The removed conf is kept as evidence at `partition/0042-ppart/0042-partition.conf.removed-20261219T133112Z`.
3. Two reboots: candidate (143 s wall) and shipped return (145 s wall), each `deploy --no-git` to HEAD `e814cd0a26`, tree `286b4172a7`, wheel `254f5daec0`, health 200.

The split is proven, not assumed. `12,12,12,12` is also the engine's own default at 48 layers and PP=4, so a pool number on its own cannot tell an applied candidate from a dropped toggle. The gate reads the live value instead: `partition_env` takes `VLLM_PP_LAYER_PARTITION` from `/proc` for the serving pid and its direct children, and `partition_rank_count` reports `4 of 4` only when that reading equals the wanted value and four serving workers are alive. On the candidate boot the tree carried `97292 12,12,12,12 / 97503 12,12,12,12 / 97619 12,12,12,12` with `WORKER_PIDS_ON_candidate=4 DISTINCT_RANK_IDS=4 [0,1,2,3]` and `PARTITION_RANKS_ON_candidate=4 of 4 want 12,12,12,12`. The four worker processes do not carry the value. EngineCore starts from a scrubbed environment and the workers are its children, so the value is read at the serving pid and direct-children level and the four ranks are proven separately by the process table. This is a hard gate taken before the boot is counted.

## Boots

| boot | reboot | partition carried | MainPID | worker pids PP0 PP1 PP2 PP3 | claim rank | pool tokens | num_gpu_blocks |
|---|---|---|---:|---|---|---:|---:|
| control (live, no reboot) | 0 | 13,12,12,11 | 94020 | 94403 94404 94405 94406 | PP3 94406 | 5,373,134 | 1800 |
| candidate | 1 (143 s) | 12,12,12,12 | 97292 | 97669 97668 97671 97670 | PP3 97670 | 4,791,044 | 1605 |
| shipped (return) | 2 (145 s) | 13,12,12,11 | 100051 | 100428 100431 100429 100430 | PP3 100430 | 5,373,134 | 1800 |

The claim line `MTP drafter scores a 49508-token draft vocabulary` is present once on each of the three boots, and on all three it is printed by the `Worker_PP3` process (`mtp.py:563`). The `Available KV cache memory` line is `info_once`, so each boot logs one rank's figure, and on all three boots that rank is PP0. Geometry was flat on every boot: group sizes `(3232, 3232, 3232, 3232, 8, 3232)`, `kv lcm block sizes 3232`, `gpu_memory_utilization="0.9453"`, `enable_extensible_kv_cache="False"`, `ERROR_COUNT=0`, health 200.

## Result

| reading | partition | pool tokens | concurrency | num_gpu_blocks | PP0 available KV |
|---|---|---:|---:|---:|---:|
| control | 13,12,12,11 | 5,373,134 | 5.37x | 1800 | 23.08 GiB |
| candidate | 12,12,12,12 | 4,791,044 | 4.79x | 1605 | 25.6 GiB |
| shipped return | 13,12,12,11 | 5,373,134 | 5.37x | 1800 | 23.08 GiB |

The candidate pool against the control pool moves `4,791,044 - 5,373,134 = -582,090` tokens. As a share of the control reading that is `-582,090 / 5,373,134 * 100 = -10.83 percent`. The sign is negative. The plan predicted a rise.

Pre-declared bars, from the script constants and the verdict block:
- Interesting, `bar +1% at 5426865 tokens`: the candidate must reach `5,373,134 * 1.01 = 5,426,865`. The candidate read `4,791,044`. NO.
- Sixth 1M resident, `needs 6000000 tokens`: the candidate must reach 6,000,000. It read 4,791,044. NO.
- Restore-boot pool equals control-boot pool: 5,373,134 equals 5,373,134. YES. This is the toggle-clean check, not a gain.

Both gain bars read NO. The third check only says the restore was clean.

Cell. One cold draw at salt 303101, shape 988k, concurrency 1, decode 4096, sanity and report-only. `cand-cold-303101 rc=0`: TTFT mean 61.10 s, wall 79.94 s, in-rate 12,328 tok/s, out-rate 51.24 tok/s, sustained aggregate 225.46 tok/s, acceptance window 4.98, match 1.0, preemptions 0, `delta_drafts=842`, `delta_tokens=998244`, `BOOTMARK-SAME=yes`. The cell carries `cycle_int_ms: null` with basis `no-cycle-interval`, which is normal for a cold draw, and one draw supports no cadence claim. The cell is a guard that the candidate boot serves traffic, not a speed result.

## Mechanism inference, not measurement

The result points at one mechanism. Read this paragraph as inference from the per-rank load figures, not as a direct measurement, because the code logs the per-stage available memory and profile detail at DEBUG and this run captured only INFO.

The per-rank `Model loading took` weights are the evidence. On the control (`13,12,12,11`) the heaviest stage is PP0 at 34.18 GiB, with PP3 at 33.36 GiB. On the candidate (`12,12,12,12`) PP0 drops one layer and falls to 31.65 GiB, and PP3 gains that layer and rises to 35.88 GiB, so PP3 becomes the heaviest stage in the boot. The moved layer shifts `34.18 - 31.65 = 2.53 GiB` off PP0 and `35.88 - 33.36 = 2.52 GiB` onto PP3. The pool fell 10.83 percent, not rose, so the stage that sets the pool is the one that got heavier, PP3, the last stage. The last stage also carries the MTP drafter, since the claim line is printed by `Worker_PP3` on all three boots, together with the target head and the embedding install. Two literals support the inference: PP3 is the top weight on the candidate boot (`35.88 GiB`), and PP0's own `Available KV cache memory` rose from 23.08 GiB to 25.6 GiB while the pool fell, so the stage that freed slack was not the stage that bound the pool. This contradicts the assumption recorded in the plan, `Guess 1: PP0 is the binding stage`, and the serve-script comment on line 52, `Rank 0 is now the binding stage`. That comment is quoted from `serve-4x-1m.sh` as this run found it on the box, and it stands here as the assumption the run tested. The repo copy of the sentence has since been corrected to match this record.

What these figures do not prove. They do not measure the binding stage directly, because the only per-rank available-memory line is PP0's `info_once` number. They do not separate the drafter, the head and the embedding install inside PP3; they show PP3 carries the drafter claim and the highest weight, not the byte split between those three. They do not confirm a card-to-rank map from the log, though this run's `nvidia-smi --query-compute-apps` puts PP3 (pid 94406) on the card with the least free memory in the control boot (62,234 MiB used), which is consistent with PP3 binding. The conclusion the run does carry is the negative one: the funded even split costs pool, so the shipped split is not beaten by it.

## Restore and shipped-state assertions

The run put the box back and asserted it. Drop-in removed (`DROPIN_PRESENT=no`, `RELOAD-remove rc=0`), serve script restored to the bytes found at start, sha `82d9ff4fdf71` recorded in `serve-sha.found`, line 54 back to `export VLLM_PP_LAYER_PARTITION=13,12,12,11`. The final boot re-asserted HEAD `e814cd0a26`, tree `286b4172a7`, `SERVE_SHA=82d9ff4fdf71` equal to `EXPECT_SERVE_SHA`, `PARTITION_BASELINE=13,12,12,11` carried on all three serving processes, pool back to `5,373,134`, claim count 1, and `DROPIN_DIR_PRESENT=no`. `UNIT_ENV=Environment=` and `UNIT_DROPIN_PATHS=DropInPaths=` are both empty on the return boot. The serve line 54 override was verified on the box while it was in effect: with the reviewed `${VLLM_PP_LAYER_PARTITION:-13,12,12,11}` form synced in and the drop-in setting `12,12,12,12`, all four ranks booted the candidate value, so the outer environment does win over line 54 in that form.

Conclusion: `13,12,12,11` and `--gpu-memory-utilization 0.9453` stand unchanged. The candidate `12,12,12,12` lost 10.83 percent of the pool, cleared neither bar, and the shipped state reproduced on the return boot. The run certifies nothing and changes no shipped default. That call is the owner's.

Evidence: durable copy `experiments/evidence-1218/partition/0042-ppart/`, kept untracked, plus the offline script `experiments/evidence-1218/analysis1218.py`. Box copy `~/stacks/qwen38-fn/logs/0042-ppart/`. The `/tmp/probe-1218/` path is the origin.
