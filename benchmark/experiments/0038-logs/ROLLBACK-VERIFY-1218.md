# Rollback verification 2026-12-18 (read-only)

BOOT OK

## Step 1
- qwen38-fn status: active / disabled, HEAD 903fcbeada04e991856f431ace9fb07a3f5f2719, tree 09433612f08879ed5a1a86e82fe1cfaceac7b49c, branch ops-deploy, dirty 0, installed_wheel 70d00f8b312e253093c9dfde9c6d8d389e97b462
- is-active: active
- is-enabled: disabled (correct by owner policy)
- MainPID: 3395
- last_good: 903fcbeada04e991856f431ace9fb07a3f5f2719 09433612f08879ed5a1a86e82fe1cfaceac7b49c 70d00f8b312e253093c9dfde9c6d8d389e97b462 20261218T081636Z
- branch: ops-deploy
- HEAD short: 903fcbeada
- HEAD tree short: 09433612f0
- status --porcelain: (empty)
- health: 200

## Step 2 (last banner line 2563053, window 2563053..EOF)
- banner = version 0.35.0rc1.dev585+g903fcbead
- max_num_batched_tokens = max_num_batched_tokens': 9728
- attention block size = Setting attention block size to 3232
- kv cache group sizes = kv cache group sizes (3232, 3232, 3232, 3232, 8, 3232)
- kv cache group sizes colon variant = NOT FOUND (correct, no colon after sizes)
- GPU KV cache size = GPU KV cache size: 5,107,462
- PP transport = PP transport: NCCL
- ERROR count = 0

## Step 3
- NRestarts=0, ExecMainStartTimestamp=Fri 2026-12-18 08:13:35 UTC, ActiveState=active, SubState=running

## Step 4
- GPU0 60582 MiB, GPU1 62368 MiB, GPU2 52512 MiB, GPU3 52512 MiB (all resident)

## Step 5
- /home/vllm/probe-1218.bundle: ABSENT
- /home/vllm/probe-1218-campaign.sh: ABSENT
- logs newest: current.log (Dec 18 08:18), clocks-fix180501.csv (Dec 10 23:41), deploy-prompt-tokens-details-20261209.result.txt (Dec 9 22:45)
- /home/vllm/.config/systemd/user/qwen38-fn.service.d/: ABSENT (no drop-in, no extra flags)

## Step 6
- model id: qwen3.8-flash-next-fp8
- finish_reason: length, completion_tokens: 8
