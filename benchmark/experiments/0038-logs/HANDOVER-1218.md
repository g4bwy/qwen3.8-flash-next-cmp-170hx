# HANDOVER-1218, campaign 0038, 2026-12-18

Campaign ran once through ssh-detached-run. Probe deploy exited 0. Restore deploy exited 1.
The service is up on http://10.0.3.245:8000 with health 200, but it is not on the certified lane
state the campaign expected. No control commands were run after the campaign ended.

## Pre-state (from PRE marker and local checks)

- last_good before fire: `903fcbeada04e991856f431ace9fb07a3f5f2719 09433612f08879ed5a1a86e82fe1cfaceac7b49c 70d00f8b312e253093c9dfde9c6d8d389e97b462 20261218T081636Z`
- worktree dirty entries: `DIRTY=0`
- serve-4x-1m.sh sha256: `82d9ff4fdf713ae3f4b11d9d411a6c983adbb9a9e22ad511049401445460a2e0`
- systemd drop-in dir: `NO-DROPIN`
- bundle verify tip: `e814cd0a264efc1124a80013251a5fcece042fda`, size 39843 bytes, transferred to `/tmp/qwen38-pp-254f5daec0.bundle`
- health before fire: 200
- tree gate passed: `GOT tip=e814cd0a264efc1124a80013251a5fcece042fda tree=286b4172a7afe016e34016b4c63a45f29b679549`

## Probe boot facts (boot 12-18 08:24:26, MainProcess pid=5358)

Source: window 12-18 08:23 to 08:29 in
`/home/vllm/stacks/qwen38-fn/logs/failed-20261218T082932Z-903fcbea.log`, lines 2565619 to 2565832.
Note: the script gate window in `/home/vllm/probe-1218-probe-window.log` holds only 2 access-log
lines, because `grep -n 'version'` also matches `version=HTTP/1.1` access-log lines near the end
of the file. The facts below were read from the retained log window instead.

- banner: `version 0.36.0rc1.dev331+ge814cd0a2` (line 2565622)
- Frontend selection: `Frontend selection: frontend=rust mode=auto` (line 2565619)
- pool tokens: `Chunked prefill is enabled with max_num_batched_tokens=9728.` (line 2565633)
- GDN prefill kernel: `Using FlashInfer GDN prefill kernel (requested=auto, head_k_dim=128).` (line 2565665, Worker_PP0)
- MTP drafter: `MTP drafter scores a 49508-token draft vocabulary` (line 2565741, Worker_PP3)
- Model loading took, Worker_PP1: `30.41 GiB memory and 63.091107 seconds` (line 2565766)
- Model loading took, Worker_PP2: `30.41 GiB memory and 63.088280 seconds` (line 2565767)
- Model loading took, Worker_PP3: `33.36 GiB memory and 62.862363 seconds` (line 2565769)
- Model loading took, Worker_PP0: `34.18 GiB memory and 80.356483 seconds` (line 2565794)
- PP transport: `PP transport: NCCL (PP copy engines are not usable: RuntimeError('PP GPUs are not all directly connected'))` (line 2565795)
- attention block size: `Setting attention block size to 3232 tokens to ensure that attention page size is >= mamba page size.` (lines 2565798, 2565800, 2565802, 2565803, one per PP worker)
- GPU KV cache size: `GPU KV cache size: 5,373,134 tokens, Maximum concurrency for 1,000,000 tokens per request: 5.37x` (line 2565830)
- kv cache group sizes: `kv cache group sizes (3232, 3232, 3232, 3232, 8, 3232)` (line 2565831)
- kv lcm block sizes: `kv lcm block sizes 3232` (line 2565832)
- Dense bf16 linears: NOT FOUND in the probe window
- PLE table / pin_memory fallback / cudaHostRegister: NOT FOUND in the probe window
- ERROR count in the probe window (12-18 08:23 to 08:29): 0
- health during probe facts (PROBE-FACTS gate): `HEALTH=200`, `MAINPID=5358`
- probe deploy exit: `PROBE-EXIT=0`, promoted at `20261218T082900Z`, healthy after 300s

## Restore facts

- restore target: `903fcbeada04` with wheel `70d00f8b312e`
- wheel install failed, rc 1, tail in result.txt lines 61 to 77:
  `OSError: [Errno 26] Text file busy: './vllm/vllm-rs'` during `extract_precompiled_and_patch_package`
- `DEPLOY FAILED: wheel install for 70d00f8b312e253093c9dfde9c6d8d389e97b462 failed`
- qwen38-fn auto-rollback ran, it read last_good and that was now the probe commit:
  `last_good read: sha=e814cd0a264efc1124a80013251a5fcece042fda tree=286b4172a7af wheel=254f5daec0b7 ts=20261218T082900Z`
- rollback checked out `e814cd0a264e`, restarted, healthy after 140s:
  `ROLLED-BACK-OK: qwen38-fn.service healthy again on e814cd0a264e`
- failed deploy log kept: `/home/vllm/stacks/qwen38-fn/logs/failed-20261218T082932Z-903fcbea.log`
- restore exit: `RESTORE-EXIT=1`
- current boot (rollback boot, 12-18 08:29:50, pid=7690) from `logs/current.log`:
  - banner: `version 0.35.0rc1.dev585+g903fcbead` (line 5 of current.log)
  - Frontend selection: `Frontend selection: frontend=rust mode=auto`
  - GDN prefill kernel: `Using FlashInfer GDN prefill kernel (requested=auto, head_k_dim=128).`
  - MTP drafter: `MTP drafter scores a 49508-token draft vocabulary`
  - Model loading took: PP3 `33.36 GiB / 61.202474s`, PP1 `30.41 GiB / 62.752290s`, PP2 `30.41 GiB / 62.751401s`, PP0 `34.18 GiB / 80.515764s`
  - PP transport: `PP transport: NCCL (PP copy engines are not usable: RuntimeError('PP GPUs are not all directly connected'))`
  - attention block size: `Setting attention block size to 3232 tokens ...` (4 worker lines)
  - GPU KV cache size: `GPU KV cache size: 5,373,134 tokens, Maximum concurrency for 1,000,000 tokens per request: 5.37x`
  - kv cache group sizes: `kv cache group sizes (3232, 3232, 3232, 3232, 8, 3232)`
  - kv lcm block sizes: `kv lcm block sizes 3232`
  - ERROR count: 0, health 200, MAINPID=7690
- state after campaign (read-only `qwen38-fn status` at about 09:32 UTC):
  - unit: `active: active`, `enabled: disabled`
  - tree HEAD: `e814cd0a264efc1124a80013251a5fcece042fda`, tree `286b4172a7afe016e34016b4c63a45f29b679549`, branch `ops-deploy`, dirty 0
  - last_good: `e814cd0a264efc1124a80013251a5fcece042fda 286b4172a7afe016e34016b4c63a45f29b679549 254f5daec0b76f223d4e2af103099841103c4380 20261218T082900Z`
  - installed_wheel: `254f5daec0b76f223d4e2af103099841103c4380`
  - health: 200

## Check results against the owner's expected restore lane

- health 200: yes
- unit active: yes
- last_good starts with `903fcbeada`: no, it starts with `e814cd0a26`
- last banner window contains `g903fcbead`: yes, the running banner reads `version 0.35.0rc1.dev585+g903fcbead`
- last banner window contains `Setting attention block size to 3232`: yes
- last banner window contains `GPU KV cache size: 5,107,462`: no, it reads `5,373,134`

## What the owner must decide

- The git tree is the probe commit `e814cd0a26` while the running banner reports `g903fcbead` and
  last_good and installed_wheel are the probe values. The package metadata and the source tree
  point at different commits after the failed wheel install. Decide which commit the certified
  lane should be pinned to.
- The restore wheel install failed with `Text file busy: './vllm/vllm-rs'`. The `vllm-rs` binary
  was in use by the probe service when the install tried to replace it. Decide whether to retry
  the restore to `903fcbeada` with wheel `70d00f8b312e` after stopping the service, or to accept
  the current state.
- last_good now records the probe commit with ts `20261218T082900Z`. The pre-campaign value was
  `903fcbeada ... 20261218T081636Z`. Decide whether last_good needs to be written back.
- The KV cache size on the running boot is `5,373,134`, not the `5,107,462` the owner listed as
  expected for the certified lane. Decide whether that gap matters for this box.
- The probe chain booted with the FlashInfer GDN prefill kernel. Older certified-era logs in the
  same failed log show `Using Triton/FLA GDN prefill kernel`. Decide which kernel the certified
  lane should use.
- The campaign script gate window extraction matched access-log lines containing `version=HTTP/1.1`
  and captured only 2 lines, so the PROBE-FACTS and RESTORE-FACTS gates in result.txt carry no
  boot facts. Facts were recovered from the retained failed log. Decide whether the gate grep needs
  a fix before the next campaign.