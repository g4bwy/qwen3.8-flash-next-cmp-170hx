---
name: qwen38-fn-ops
description: >
  Operate, restart, deploy, roll back, and benchmark the qwen38-fn vLLM stack on
  its container without breaking production or killing yourself. Use for ANY task
  that touches the serving box (10.0.3.245): deploys, boot verification, rollback
  drills, env changes, benchmark cells, diagnostics, or recovering from a dead
  agent mid-operation.
---

# qwen38-fn stack operations

Production: vLLM Qwen3.8-Flash-Next-FP8, 1M ctx, PP=4/TP=1/MTP-4 on 4x CMP 170HX
(200 W cap), inside container `inference`, as user `vllm`, systemd **user** unit.

## Access
- `ssh -i ~/.ssh/id_ed25519 vllm@10.0.3.245` (key-only, no sudo). Non-login shells
  lack PATH: use `bash -lc` or absolute paths. There is NO system python3 in the
  container; the venv is `~/stacks/qwen38-fn/vllm/.venv`.
- Stack root `~/stacks/qwen38-fn/`: `vllm/` (served tree, git), `patchset/` (docs +
  `serve-4x-1m.sh`), `bin/qwen38-fn` (CLI, use absolute path), `bin/run-server.sh`
  (launcher), `env` (MODEL, GUARD_MIN_MIB=45000), `state/last_good`,
  `logs/current.log` (APPEND - always scope reads after the LAST `version` banner),
  `logs/failed-*.log` (quarantined bad boots).
- Endpoint: http://10.0.3.245:8000 (health `/health`). The model that runs YOUR
  reasoning is served here (see THE RULE).

## CLI (the only service interface)
`qwen38-fn status | start | stop | logs | log N | deploy <ref-or-sha> [--wheel <BASE-SHA>] [--timeout <s>] [--no-git] | rollback`
- `deploy` owns the whole sequence: checkout -> (optional precompiled wheel install;
  `--wheel` takes the base COMMIT SHA, not a URL) -> stop -> wait GPU release ->
  `reset-failed` -> start -> health poll -> promote `last_good`, or auto-rollback to
  `last_good`. Boot is 180-300 s; use `--timeout 900`.
- **Text file busy**: `deploy` installs the wheel BEFORE it stops the unit, so on a base whose
  frontend is the Rust binary the live `vllm/vllm/vllm-rs` is held open and the install dies with
  `OSError: [Errno 26] Text file busy`. Sequence for any wheel install from a running
  rust-frontend boot: `stop`, then `deploy <sha> --wheel <base>`, fired detached.
- **Install-state trap**: the install decision is a string compare of `--wheel` against
  `state/installed_wheel` and never inspects an artifact, and `state/installed_wheel` is written
  only on install success. A failed install therefore leaves the file naming a wheel whose bytes
  are partly on disk, and every later deploy with that same `--wheel` silently installs nothing
  while git still reads zero dirty, because `*.so`, `vllm-rs`, `vllm/_version.py` and
  `*.egg-info` are all gitignored. Recovery: remove `state/installed_wheel`, the CLI then falls
  back to `BASE_WHEEL` and reinstalls. Proof an install really ran is the banner line and the
  `.so` and `vllm-rs` mtimes, never the state file.
- **Promotion trap**: any healthy deploy OVERWRITES `last_good`. To return to a
  previous state, `deploy <old-sha>` - never `rollback` (that re-deploys whatever is
  `last_good` now). Capture `cat state/last_good` before campaigns. Restore path to
  the previous ship: `qwen38-fn stop`, then `qwen38-fn deploy 903fcbeada --wheel
  70d00f8b312e`. The stop comes first, because the live boot runs the Rust frontend
  and holds `vllm/vllm/vllm-rs` open against any wheel install.
- Boot policy (owner decision 2026-12-03): the unit is DISABLED at container boot on
  purpose. After a server reboot the stack stays DOWN until the owner starts it.
  Never `systemctl --user enable`.
- Launcher facts: `run-server.sh` appends `--max-num-batched-tokens 9728` (a missing
  append cost -23% prefill and fooled us for hours once) and capability-gates
  `SPEC=dflash` on tree contents. Env experiments go in a drop-in
  `~/.config/systemd/user/qwen38-fn.service.d/<name>.conf` +
  `systemctl --user daemon-reload`; REMOVE the drop-in + reload before any restore
  deploy, or the restored boot carries experiment flags.

## Second stack and the switcher
The box also carries dsv41 (DeepSeek-V4.1-Flash, unit `dsv41.service`, CLI
`~/stacks/dsv41/bin/dsv41`). Both units are disabled at boot, both bind :8000,
and both want all four GPUs, so exactly one stack runs at a time. Switch with
`stack-switch qwen38|dsv41` (`~/stacks/dsv41/bin/stack-switch`, symlink in
`~/.local/bin`): it stops the active stack through its CLI, waits for every GPU
to read under 4000 MiB used (120 s budget), starts the target, polls health up
to 1800 s, and on failure stops the target and restores the previous stack.
`stack-switch --status` prints both units, the served model, and the active
stack. `~/stacks/README.md` is the one-page reference. Naming rule: `fn` means
Flash Next and belongs only to qwen3.8. qwen38-fn's CLI and unit are unchanged.

## Boot verification after every restart
Scope to after the last banner in `current.log`. Check: version banner matches the
deployed tree (`devNNN+g<sha>`, and `0.36.0rc1.dev331+ge814cd0a2` on the shipped
lane; note `_version.py` only updates on a WHEEL install - pure-python deploys keep
the old banner, so trust the deploy log `HEAD/tree` lines for provenance);
`max_num_batched_tokens': 9728`; `Setting attention block size to 3232` on all four
workers; `kv cache group sizes (3232, 3232, 3232, 3232, 8, 3232)` (no colon after
'sizes' on dev95+); `kv lcm block sizes 3232`; `'block_size': 1616`;
`'prefix_match_unit': 16`; `'num_speculative_tokens': 4` for MTP-4;
`GPU KV cache size: 5,373,134` with `Maximum concurrency for 1,000,000 tokens per
request: 5.37x` (`GPU KV cache size: 5,107,462` was the previous base 70d00f8b31, so
do not gate on it); `PP transport: NCCL` with the copy-engine decline;
`Launching Rust frontend:` present with no `Frontend selection:` line;
`speculative_config` matches intent; ERROR count 0; tool-call battery 18 of 18;
`state/last_good` updated (or unchanged on rollback).

## THE RULE (why agents die here)
This endpoint serves the reasoning of every agent working on it. Consequences:
A stack switch stops this endpoint for 5 to 10 minutes, so run `stack-switch`
from a detached box-side script (ssh-detached-run), never from a session that
must continue.
1. Never stop the server outside `qwen38-fn`, and never from a session that must
   continue afterwards: run state-changing operations via
   `/home/gab/.local/share/toolsmith/tools/bin/ssh-detached-run` (fire + wait by
   recorded pid, survives ssh death; `--adopt` resumes watching after a local
   death; `--dry-run` goes DIRECTLY AFTER THE TOOL NAME, after `--` it belongs to
   the child). An agent whose endpoint goes down mid-turn LOSES THE SESSION with no
   cleanup: the failed campaign of 2026-12-03 ended how it did because the agent
   pkilled `vllm serve` to "restart cleanly".
2. Never `pgrep -f`/`pkill -f` with a pattern: the pattern matches your own command
   line. Wait on recorded pids only (`kill -0`), or use ssh-detached-run.
3. Cells measure this endpoint: single tenant (no parallel agents at all while a
   cell runs - every agent turn is a chat request on the box), in-call idle gates
   via `/home/gab/.local/share/toolsmith/tools/bin/vllm-cell-gate` (running==0 AND
   waiting==0 held in-call; snapshots counters + bootmark; `BOOTMARK-SAME=no` means
   the endpoint restarted under you: kill the battery), fresh salts (never reuse,
   keep bases >100 above the 24 h max), bg must read 0 in every recorded cell.
   Same-boot salt spacing rule: cells of one family on one boot need salts at least
   100 apart, because bench.py stream seeds span about 100 - an adjacent salt reads
   warm (TTFT near 13 s, in-rate above 20,000) and carries no cold claim.
   accept_window read rule: a run at a salt whose prompt has not been warmed loses
   trials to the snap-missing race and can print n=1 or no MEAN at all; only a run
   that returns n=3 is a read.
   n7 sustained rule (0004 session 1): `--decode 1024` gives an 8-15 s all-decode
   plateau and `sust agg` (best-three 0.5 s samples) drifts ~10% between identical
   controls - use `--decode 4096` for n7 timing cells, or judge on `win avg` /
   accept_window; two same-session shipped controls must agree within 2% before any
   arm's timing is trusted, else the session is a re-anchor, not an experiment.
   n7 column rule (0004 session 4, four shipped boots of one tree in one night): the
   2% pair gate is unreachable on any decode-rate column at this shape. Spread was
   20.7% on wall per emitted token, 19.5% `sust agg`, 14.8% `win avg`, 7.1% plateau
   cycle ms, against 4.9% `wall`, 4.9% in-rate and 0.49% TTFT, because tokens per
   cycle follow the draft acceptance of the salt (corr with ms/token -0.82). Judge a
   decode-cadence arm on plateau cycle ms with `tok/cycle` printed beside it, and read
   it against the control draw whose `tok/cycle` matches, or against the same salt on
   another boot. One draw resolves nothing below ~7%. Cross-night medians of the same
   column (1.227, 1.363, 1.365 ms/token) track that night's lottery, not the box.
   `bench.py tel=` reports the machine running bench.py, not the DUT, when run
   remotely - do not compare across setups. Chat traffic inside a fill mimics the
   missing-9728 prefill signature (~10.2k/91s): contamination looks like
   regression; suspect it first.
4. Write every artifact to disk the moment it is produced; assume you may die before the
   next step, and make each step resumable from files.
5. A LOCAL process is your hostage: when the harness tears your session down (endpoint
   death mid-turn), everything you spawned locally dies with it - including "detached"
   nohup orchestrators - mid-sequence. Multi-phase sequences that touch the service must
   live ON THE BOX: write a campaign script, scp it, run it via ssh-detached-run. The
   script is nobody's child; service restarts cannot orphan it. Two campaign agents died
   2026-12-03 exactly this way (local orchestrator gone in the stop gap; service stayed
   down; owner started it by hand - twice).
6. Not even one-shot `pgrep -f`: for the serving pid use
   `systemctl --user show --value -p MainPID qwen38-fn.service`. The 2026-12-03
   verification command that read the wrong /proc/environ was pgrep -f head -1 matching
   its own ssh shell.
7. ZERO TURNS between firing a campaign and the tool returning: your polling is a
   second tenant inside the measurement (0005B night 2: an agent turn entered a
   conc-1 cell - maxrun=2, 681k cached tokens, acc 3.07 - and the guards voided the
   draw). Fire, wait for the blocking return, then collect.

## Failure playbook
- Deploy failed -> auto-rollback fires: verify the rolled-back boot against the
  checklist (it is proven), read `logs/failed-<stamp>-<sha8>.log` (quarantined),
  classify the first traceback, report. Do not retry the same tree twice blind.
- Agent died mid-op -> box state is on disk: `qwen38-fn status`, `state/last_good`,
  deploy log, `ssh-detached-run --adopt --pidfile <log>.pid --log <log>`.
- Unit stuck `failed` after manual fiddling -> `systemctl --user reset-failed` then
  `start` (the start-limit was burned by failed boots; the CLI does this itself).
- Weights perms: root-created model files at 600 surface as mid-load
  FileNotFoundError - `chmod -R a+rX` anything new under `/opt/ai` (owner action) or
  keep experiment weights in `~/models`.
- Local `[python3] <defunct>` zombies under searx (pid 213 tree) are unrelated
  plumbing noise; do not chase them for stack incidents.

## Numbers of record (dev331+ge814cd0a2 cert, 2026-12-18, tree 286b4172a7)
Cold 988k (fills 100, conc 1, decode 4096, cooldown 60, warmup): TTFT median
60.90 s, in-rate median 12,330 on the wall divisor, sust median 225.3, acc win
4.97-5.00 over the four usable draws, match 100, bg 0, preempts 0. Window MEAN
4.950 over 3 trials, record 4.995, floor 4.90. Tool-call battery prints 18 cases
over nine families, 18 of 18 twice on the Rust frontend with the qwen3_xml parser
(27 of 27 is a superseded battery revision). Needles 9 of 9; grown turns recompute
14 and 2902 tokens on an unpressured pool. n7 (fills 67, conc 7, decode 4096):
sust 892.1 and 905.7, in-rate 14,473.6 and 14,511.4, TTFT 239.5 and 244.8, and
those columns are lottery dominated, so they are reporting only. The old bands
880-935 sustained and 14.7-16.9k in-rate rest on two draws with no qualifying
plateau window and are not gates. Judge n7 on plateau cycle ms at matched tokens
per cycle: the certified controls on the previous tree read 42.3-46.8 ms at
34.1-34.9 tokens per cycle with sust 784-880, and this tree reads 40.38 and
39.51 ms at 34.0 and 34.1 tokens per cycle, about 7-9 % faster cadence once cycle
ms is normalized to tokens per cycle. The raw division against the median 44.0
gives 8.2 and 10.2 %, and roughly 1 to 2 points of that is mechanical because both
draws sit at or below the band floor. Judge those cadence numbers with the boot term on
the table: the crossed run of 2026-12-19 measures it at (0.545 + 2.129 + 4.401 + 1.637) / 4
= 8.712 / 4 = 2.178 % for one arm on its own two boots at this shape, and the same run's
two arm A boots, (43.674 + 43.437) / 2 = 87.111 / 2 = 43.555 ms, sit (43.555 - 40.380) /
43.555 = 3.175 / 43.555 = 7.29 % above the 40.38 ms drawn on the single reference
boot 14347 at the same salt on the same tree, HEAD, wheel and serve sha, so that reference
boot ran fast. A single-boot
cadence comparison on this lane is therefore suspect, and a cross-boot one needs the arms
alternating over boots so the boot term is measured rather than assumed. Pool 5,373,134 at
5.37x. PP transport
logs `PP transport: NCCL` (copy engines decline: GPUs not all directly
connected). Draft vocabulary 49,508 rows. GDN prefill runs on FlashInfer at
head_k_dim 128. Per-position survival 0.865, 0.766, 0.628, 0.550, cumulative since
boot across every shape on it, so a starting literal with no comparison attached.
Model load per stage PP0 34.18 GiB, PP1 and PP2 30.41 GiB, PP3 33.36 GiB; the host
PLE table shows as a 50,000,240 kB anonymous mapping on PP0 against 95 to 104 MB on
the other three. Power: 200 W hard contract
(SwPowerCap + SM ~1215-1305 MHz under load is NORMAL; never chase clocks for prefill
variance - it cost a whole evening chasing nothing once).
