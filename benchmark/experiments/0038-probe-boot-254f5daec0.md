# 0038: probe boot of the rebased tree on 254f5daec0

Plan, not a record. Nobody has run this. It consumes box time and needs the owner's explicit go before the first step.
One boot of the rebased chain on the serving box, taken to read the facts a CPU gate cannot produce. Nothing here certifies the lane.

## Target

- Branch `qwen38-pp-254f5daec0`, tip `e814cd0a264efc1124a80013251a5fcece042fda`, tree `286b4172a7afe016e34016b4c63a45f29b679549`. 9 patches, all pure Python.
- Wheel: base commit `254f5daec0b76f223d4e2af103099841103c4380`, stamp `0.36.0rc1.dev322+g254f5daec`, cu132, cp311-abi3.
- Expected banner after the wheel install: `0.36.0rc1.dev331+ge814cd0a2`, dev322 plus 9. `_version.py` only moves on a wheel install, so treat the deploy log HEAD and tree lines as the provenance of record.
- Stack `qwen38-fn` in container `inference`, tree `~/stacks/qwen38-fn/vllm`, CLI `~/stacks/qwen38-fn/bin/qwen38-fn`, app log `logs/current.log`.

## Rollback path, write it down first

- Live certified lane: tree `903fcbeada` on wheel `70d00f8b312e`, and `state/last_good` points at it.
- Restore: `qwen38-fn deploy 903fcbeada --wheel 70d00f8b312e`.
- A healthy probe deploy overwrites `last_good`, so a later `rollback` would restore the probe. Record the restore command and `cat state/last_good` before starting.
- Remove any experiment drop-in and run `systemctl --user daemon-reload` before a restore deploy, or the restored boot carries experiment flags.

## Transfer

- Bundle the chain from its base commit so the box only takes 9 commits: `git bundle create /tmp/qwen38-pp-254f5daec0.bundle 254f5daec0b76f..qwen38-pp-254f5daec0`, then scp that file to `/tmp/` on the box.
- On the box, inside `~/stacks/qwen38-fn/vllm`, name the commit the bundle takes as its prerequisite: `git update-ref refs/heads/base-254f5daec0 254f5daec0b76f223d4e2af103099841103c4380`.
- Fetch with an explicit refmap, no wildcard and no default refspec: `git fetch /tmp/qwen38-pp-254f5daec0.bundle refs/heads/qwen38-pp-254f5daec0:refs/heads/qwen38-pp-254f5daec0`.
- Gate the transfer before any deploy. Check the ref out detached in a scratch worktree, then `git rev-parse 'HEAD^{tree}'` must print `286b4172a7afe016e34016b4c63a45f29b679549` and `git rev-parse HEAD` must print the tip. A tree miss ends the run, it means the box holds something else. Remove the worktree.
- Deploy detached from an off-box agent, never from a session that must survive it: `ssh-detached-run -- ~/stacks/qwen38-fn/bin/qwen38-fn deploy qwen38-pp-254f5daec0 --wheel 254f5daec0b76f223d4e2af103099841103c4380 --timeout 900`.
- Expect 180 to 340 s to health. Re-read `git rev-parse 'HEAD^{tree}'` in the served tree once the deploy reports healthy.

## Facts to read

Scope every grep to after the last `version` banner in `logs/current.log`.

- `Frontend selection: frontend=`. `VLLM_USE_RUST_FRONTEND` now defaults to `auto`, so an operator must know which API server answered. Record `mode=` and the reason tail.
- `GPU KV cache size: `, `kv cache group sizes `, and `kv lcm block sizes `. Pool planning was rebuilt around pipeline stages. Every pool literal in this repo belongs to the previous base, 5,107,462 tokens and (3232, 3232, 3232, 3232, 8, 3232). Read what prints, expect nothing.
- `PP transport: `. Expected `PP transport: NCCL (PP copy engines are not usable: ` with the decline reason inside the parentheses. A `copy engines` line is news.
- GDN prefill kernel: `Using FlashInfer GDN prefill kernel (requested=auto, head_k_dim=128)` or `Using Triton/FLA GDN prefill kernel`. Which one prints needs the checkpoint's `head_k_dim` and `head_v_dim`, both 128 selects FlashInfer on SM80, and the `gdn_prefill_backend` value in `additional_config`, which defaults to `auto`.
- SM80 low-latency GEMM swap: the CuTe-DSL plan swap prints no line of its own, so silence here proves nothing. The readout is patch 7's claim count line `Dense bf16 linears scored as W8A8 int8 via CUTLASS: `, which only prints with `VLLM_QWEN4EXP_DENSE_W8A8=1`. This boot is arms-off, so a missing line is the correct result. Decide whether patch 7's premise moved from a later arms-on count against the previous base's 36 of 138.
- Drafter memory: `Model loading took ` GiB per stage, plus `MTP drafter scores a 40000-token draft vocabulary` proving the small head engaged. The draft head is installed from the target now, so per-stage totals move by design.
- Fit: `VLLM_PP_LAYER_PARTITION=13,12,12,11` and `--gpu-memory-utilization 0.9453` must still boot on that uneven split, and `Maximum concurrency for 1,000,000 tokens per request: ` must print at least 1.00x. Five 1M residents is the standing target.
- PLE host table: no `using pin_memory.` line means the exact-size registered mmap worked. `PLE table mapping failed`, `cudaHostRegister of the PLE table failed` or `CUDA did not pin the PLE table` marks the fallback path. Footprint: pid from `systemctl --user show --value -p MainPID qwen38-fn.service`, then the largest anonymous mapping in `/proc/<pid>/smaps`, read against `num_embeddings x embedding_dim x itemsize` from the checkpoint config.
- ERROR count 0 in the scoped range, and `/health` answering 200.

## Gate policy

- Hard gates that still hold: attention block size 3232 on all four workers with the pin armed, `speculative_config` reading MTP-4, and the tool-call battery in `benchmark/tool_call_battery.py`, 18 cases over nine families, 18 of 18.
- Record instead of gating: pool tokens, group sizes, lcm block sizes, frontend selection, GDN kernel line, per-stage GiB, PLE footprint, and any literal new to this base. They become the literals of record once a cert pass reads them.
- `Frontend selection: frontend=rust` does not fail this boot. It opens a follow-up decision about `qwen_xml` tool parsing, because the 2026-10-26 arm rollback blamed the Rust frontend's tool and structured-output path.

## Out of scope

- The certification battery, cold cells, n7 draws and the quality gate. Later work.
- The accept-window tau. Later work.
- The dense W8A8 arm A/B. Later work.
- Caveat for anyone reading acceptance later: per-position accounting changed upstream, so old window figures are not comparable with per-position reads.

## Standing rules

- Fire the deploy from a detached off-box script and wait on the recorded pid.
- Never `pgrep -f` or `pkill -f` with a pattern, the pattern matches your own command line.
- Never poll the server while a cell runs, and keep zero turns between firing and returning.
- Single tenant: no second engine and no side stack on the rig for the whole run.
- Write every artifact to disk the moment it is produced, so a dead agent can resume from files.
- On a failed boot, auto-rollback fires. Read `logs/failed-<stamp>-<sha8>.log`, classify the first traceback, report, and do not retry the same tree blind.
