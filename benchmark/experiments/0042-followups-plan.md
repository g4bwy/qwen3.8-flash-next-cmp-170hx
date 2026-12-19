# 0042. Follow-up experiments on the shipped lane (2026-12-18)

Lane under test: tree `286b4172a7`, HEAD `e814cd0a26`, base `254f5daec0`, banner
`0.36.0rc1.dev331+ge814cd0a2`, boot pid 14347 up since 2026-12-18 09:12:36 UTC.
Authority: `patchset-qwen38-pp/OPS-AGENT.md`. Nothing in this file was fired. No
command in it ran against 10.0.3.245 except read-only ones. The three scripts next
to this plan are for the owner to fire.

The dense int8 arm question is out of scope here. The owner set it aside. This
plan carries three funded experiments. All three are scripted. None is fired.

Naming. E1 below is the owner's question Q4, the extensible KV cache. E2 is Q2, the PP
partition and utilisation. E3 is Q1, the truncated draft head.

## Budget

| item | reboots | minutes |
|---|---|---|
| Phase A, control cells on the live boot, no reboot | 0 | 14 |
| E1 extensible KV cache re-test (`0042-extensible-kv.sh`) | 2 | 29 (measured 25 on 2026-12-19) |
| E2 PP partition (`0042-pp-partition.sh`) | 2 | 21 |
| E3 draft head A/B (`0042-draft-head-ab.sh`) | 2 | 36 |
| planned total | 6 | 100 |
| worst case, one cold redraw (5) and one n7 redraw (9) on E1, one redraw boot (19), two extra accept-window attempts (30) and one failed gate boot (9) on E3 | 10 | 181 |

E1's 29 minutes are 7 for the out boot, 2 for reads, 12 for the two cells, and 8 for
the restore boot with its assertions. Measured 2026-12-19: the campaign ran 1526 s, 25
minutes 26 s, and that single campaign carried Phase A's control cells as well, so the
claim to check is 29 + 14 = 43 planned against 25 measured, 18 minutes under, and 43 is
also E1's own worst case with both redraw slots fired. No estimate of 45 minutes for E1
appears anywhere in this plan. E2's 21 are 7 for the out boot, 2 for reads, 5
for the sanity draw, and 7 for the restore boot. Phase A is a 4 minute cold draw, an
8 minute n7 draw, and 2 minutes of gate overhead. E3's 36 minutes are 2 for phase 0,
8 for the arm B boot with its assertions, 5 for the cold cell, 9 for the n7 cell, 3 for
the accept-window read, and 9 for the return boot with the shipped-state assertions.
Those 36 assume the cheap path, where the first accept-window attempt returns n=3 and
no gate fails. The script keeps three attempts at 900 seconds each, and a boot that
fails its gates costs the trap's return boot on top, so the ceiling to plan against is four boots
and about 90 minutes for one E3 run.

The cap was 4 reboots and 90 minutes, set while E3 was unfunded. Funding E3 breaks it
before any redraw: 6 reboots and 100 minutes planned. OWNER: raise the cap to 6 and
100, or drop one pair to stay inside 4 and 90. If the owner trims to one pair, cut E2
and keep E1: E1 answers a question about a knob the lane deliberately turns off, and
its cells are already budgeted in Phase A. Dropping E3 instead keeps the README and the
table row unverified at 49,508 rows.

Run order: Phase A, then E1, then E3, then E2. E1 before both because it changes the
lane only through a systemd drop-in that is deleted at the end. E3 runs before E2
precisely because E2 is the campaign that changes the serve-script sha: E3 records that
sha and the other two scripts pin it, so the run that mutates it goes last. E3 still
goes after E1, because it changes what the boot loads out of the checkpoint, which is
the one change surface that no later campaign's control can undo by deleting a file.
E2's phase 0 asserts the arm A claim line, so a leftover E3 arm B boot stops E2 before
it becomes E2's control.

Budget line: 6 reboots and 100 box minutes planned, 181 in the worst case, against the
cap of 4 reboots and 90 minutes that needs the owner's sign-off.

Ranking by information per minute, and what that ranking cut.

1. E1, the extensible cache. Highest value. It costs 29 minutes for a yes or no on a
   knob the lane holds against the upstream default, and it settles on the side whether
   VMM works on this driver at all, which nobody has proved here.
2. E2, the partition. Second. It costs 21 minutes and its main product is the per-stage
   split, which no offline read can produce and which every future PP question needs.
   Its upside is capped by the arithmetic below.
3. E3, the draft head. Scripted, not run. It costs 36 minutes and 2 reboots to correct
   one number in a README, and the patch stays in the lane either way. It is the item
   that pushes the plan past the 4 reboot cap. Run it after E1 and before E2 under a
   raised cap, or fund it instead of E2 by telling me and dropping the partition pair.

## What I measured, read in code, and guessed

Every claim below is tagged. Guessed means I hold no proof and would not defend it
under a reviewer.

### Read-only evidence from the live boot (measured)

Identity and posture:

```
MainPID=14347 ActiveState=active ActiveEnterTimestamp=Fri 2026-12-18 09:12:36 UTC
ExecStart={ path=/home/vllm/stacks/qwen38-fn/bin/run-server.sh ; argv[]=/home/vllm/stacks/qwen38-fn/bin/run-server.sh ; pid=14347 }
Environment=
DIRTY=0
ls /home/vllm/.config/systemd/user/qwen38-fn.service.d  ->  (absent)
```

Launcher tail (`/home/vllm/stacks/qwen38-fn/bin/run-server.sh` line 21):

```
exec bash "$HOME/stacks/qwen38-fn/patchset/serve-4x-1m.sh" --max-num-batched-tokens 9728 --language-model-only
```

The appended flags live in the launcher, not in the unit. A drop-in that only adds
`Environment=` cannot disturb them.

Serve script on the box (`patchset/serve-4x-1m.sh`, 13445 bytes, mtime 2026-12-09):

```
54:export VLLM_PP_LAYER_PARTITION=13,12,12,11
151:EXKV_ARGS=()
152:if [ "${EXT_KV:-0}" != "1" ]; then
153:    EXKV_ARGS=(--no-enable-extensible-kv-cache)
228:    --gpu-memory-utilization 0.9453 \
```

`vllm:cache_config_info` on the live endpoint (single line, labels abridged to the
ones that matter):

```
block_size="3232", effective_attention_block_size="3232", mamba_block_size="1616",
cache_dtype="fp8", kv_cache_layout="BLNHC", num_gpu_blocks="1800",
kv_cache_size_tokens="5373134", kv_cache_max_concurrency="5.373134328358209",
gpu_memory_utilization="0.9453", enable_extensible_kv_cache="False",
_extensible_kv_cache_resolved="True", kv_cache_memory_bytes="None",
num_gpu_blocks_override="None", kv_cache_host_pinned="False",
prefix_cache_retention_interval="0", prefix_match_unit="16",
mamba_ssm_cache_dtype="float32", replayssm_buffer_len="16", use_replayssm="False"
```

Boot region of `logs/current.log` (banner at line 11739, `dev331+ge814cd0a2`):

```
3 pid=14739) Model loading took 33.36 GiB memory and 60.067843 seconds
2 pid=14737) Model loading took 30.41 GiB memory and 62.519553 seconds
1 pid=14736) Model loading took 30.41 GiB memory and 62.520548 seconds
0 pid=14738) Model loading took 34.18 GiB memory and 79.216207 seconds
[gpu_worker.py:955] Available KV cache memory: 23.08 GiB
[kv_cache_utils.py:1200] GPU KV cache size: 5,373,134 tokens, Maximum concurrency ...
Setting attention block size to 3232   (4 occurrences)
kv cache group sizes (3232, 3232, 3232, 3232, 8, 3232)
kv lcm block sizes 3232
```

`Available KV cache memory` appears once per boot in `current.log`, four times total
across the four boots the file holds. `Free memory after profiling` appears zero
times. Both are explained in code below.

Device memory at the same moment:

```
0, 65536 MiB, 61652 MiB, 70 %
1, 65536 MiB, 62286 MiB, 26 %
2, 65536 MiB, 53530 MiB, 14 %
3, 65536 MiB, 53570 MiB, 39 %
```

Draft-vocab artifacts in the checkpoint directory
(`/opt/ai/models/Qwen/Qwen3.8-Flash-Next-FP8`):

```
-rw-rw-r-- 253481064 Nov  9 08:34 mtp_draft_lm_head.safetensors
lrwxrwxrwx       28 Oct  9 13:59 mtp_draft_vocab_ids.pt -> vocab/mtp_draft_vocab_ids.pt
drwxrwxr-x          Oct  7 08:15 vocab/
  -rw-rw-r-- 16497651 model.safetensors.index.json
  -rw-rw-r-- 202403944 mtp_draft_lm_head.safetensors
  -rw-rw-r--   397693 Nov  9 08:34 mtp_draft_vocab_ids.pt
index entry: "mtp.draft_lm_head.weight": "mtp_draft_lm_head.safetensors"   (1 match)
```

Note the trap in the listing: the live root `mtp_draft_lm_head.safetensors` is
253,481,064 bytes, the one under `vocab/` is 202,403,944. The ids file is a symlink
that resolves into `vocab/`. `checkpoint/README.md:55-58` records the same asymmetry
and warns that a stale 39,532-row head sits under `vocab/`.

The sizes say which head loads, and they agree with the boot claim:

```
root head  : (253,481,064 - 104 header) / (2560 x 2) = 49,508 rows
vocab head : (202,403,944 - 104 header) / (2560 x 2) = 39,532 rows
```

The root index maps `mtp.draft_lm_head.weight` to the root file, so the served head is
the 49,508-row one, matching the boot line `MTP drafter scores a 49508-token draft
vocabulary`. The `vocab/` head is orphaned. Its ids sibling is not: the root symlink
resolves into `vocab/mtp_draft_vocab_ids.pt`, dated 2026-11-09 08:34, the same minute
as the root head. So the pair is coherent, and the stale file in that directory is
inert. Renaming the root symlink does not disturb either.

### Read in code (`/home/gab/test/wt-rebase-1218`, tree of the shipped lane)

E1, the toggle and the refusals:

- `vllm/config/cache.py:420` declares `enable_extensible_kv_cache: bool = Field(default=None)`.
  `vllm/config/vllm.py`, `_resolve_extensible_kv_cache`, sets it to True when unset
  and nothing refuses. Refusal list, in order: not CUDA-alike or XPU,
  `kv_cache_memory_bytes` set, `num_gpu_blocks_override` set, `kv_cache_host_pinned`,
  elastic EP, a connector that shares through legacy CUDA IPC, a connector that uses a
  custom mem pool, and ROCm or XPU with a registering connector. Measured labels show
  `kv_cache_memory_bytes=None`, `num_gpu_blocks_override=None`,
  `kv_cache_host_pinned=False`, no connector. So nothing refuses on this lane, and the
  upstream default is ON. The lane is OFF because the serve script passes
  `--no-enable-extensible-kv-cache`.
- `vllm/v1/worker/gpu_worker.py:1127` `extensible_kv_cache_unsupported_reason()` calls
  `vmm_unavailable_reason(...)` from `vllm/utils/vmm_driver.py:624` and all-reduces the
  answer across ranks, so every rank reaches one decision. The probe does a real
  reserve, create, map, set-access, unmap, release round trip of one granule. Whether
  it passes on a CMP 170HX with the community-patched driver is not knowable offline.
  `vllm/v1/engine/core.py:314` turns a refusal into a disable plus a reason, so the
  worst case is a boot that falls back and says so.
- `vllm/v1/worker/extensible_kv_cache.py` contains no mention of mamba, hybrid, or
  page size. `resolve_kv_cache_layout` (`vllm/v1/attention/backends/utils.py:380`)
  reads backend support lists and spec shapes, not the extensible flag. Measured
  layout is `BLNHC`. `e2b8fd7e` refuses when `len(kv_cache_groups) > 1 and
  layout.is_layer_compact`; with six groups and a block-compact layout the clause is
  not reached, and it does not care which sizing mode is on.
- `vllm/utils/extensible_tensor.py:25` `_MIN_GRANULARITY = 2 << 20` (2,097,152 bytes)
  and `granule_size()` rounds up to the driver granularity. `8cf1277362` (#65225, in
  this base) pads segments instead of rounding the block count.
- `vllm/v1/worker/gpu_worker.py:917-926`: with extensible OFF the sizing adds a
  platform floor when the profile peak is smaller, and logs `KV cache sizing keeps
  %s GiB free for serving transients (platform floor; ...)`. With the flag ON that
  block is skipped, because the cache measures its own growth after warmup.
- `vllm/v1/worker/gpu_worker.py:941` `available_kv_cache_memory_bytes = requested_memory
  - non_kv_cache_memory - cudagraph_memory_estimate`, then line 955 logs it with
  `logger.info_once`. That is why one line reaches `current.log` per boot: it is a
  per-process once-only call and the log kept the first rank to print. The line is one
  worker's number. It is not the minimum across stages, and no per-stage split of it
  reaches the INFO log.

E1, what changed since the November probe. `git log 28dd9c36b5..254f5daec0` on
`vllm/v1/worker/extensible_kv_cache.py`, `vllm/utils/vmm_driver.py`,
`vllm/utils/extensible_tensor.py` returns 26 commits. The ones that move the
capacity term or the Ampere path:

```
2cfbe17c92 Keep extensible KV cache headroom for measured allocator fragmentation (#67296)
17bcbd30e4 Exclude the compilation peak from memory profiling (#54209)
3319c629a1 release warmup's blocks before CUDA graph capture (#66523)
260b0c6d7e Size the extensible KV cache from UMA-corrected free memory (#65413)
a8e96e18b2 Fix startup illegal memory access from unaligned segments (#65554)
8cf1277362 Pad segments instead of rounding the block count (#65225)
63980fbf1e Warn when gpu_memory_utilization withholds memory (#66704)
a12e661afb Lift and restore allocator cap in release_physical/recommit (#71851)
```

None of them is a page-locality or Ampere read-path fix. That matters for the decode
axis, which is the axis that lost in November.

E2, the sizing model:

- `vllm/v1/core/kv_cache_planning.py`, `plan_kv_cache`, steps 3 to 5 in its docstring:
  project the groups onto each stage, plan a stage with the least memory any of its
  workers has, then use the smallest num_blocks among the stages for every worker.
  With TP=1 a stage group holds one worker, so the group-min clause is inert on this
  lane. The binding is across the four stages.
- Line 1352: `stage_memory = [min(chunk) for chunk in chunk_list(available_memory,
  workers_per_stage)]`. Line 1380: `num_blocks = min(memory // block_bytes for ...)`.
  So the pool is one ratio, `stage_free / stage_bytes_per_block`, minimised over four
  stages. Every stage then allocates that same block count, so a stage whose ratio is
  high keeps the difference as unused device memory.
- Line 1373 reserves one block from each stage's memory for the capacity check only;
  allocation still uses the full number.
- `_pool_bytes_per_block_from_builder` is per stage, so the two competing terms move
  in opposite directions when a layer is repartitioned: the receiving stage gains KV
  bytes per block and loses free memory, the giving stage does the reverse.

E2 arithmetic on the live numbers:

- Per-card budget from utilisation: 0.9453 x 65536 MiB = 61,951 MiB = 60.50 GiB.
- Steady-state device use: 61,652 / 62,286 / 53,530 / 53,570 MiB = 60.21 / 60.83 /
  52.28 / 52.32 GiB. Cards 0 and 1 sit at the budget. Cards 2 and 3 sit 8.2 and 8.2
  GiB under it. Card 1 reads 62,286 MiB, which is 335 MiB above the 61,951 MiB budget,
  so utilisation does not act as a hard per-card ceiling here. Unexplained, flagged.
- Per-stage `used minus weights`, taking the rank labels from the load lines and
  assuming card index equals PP rank: 60.21 - 34.18 = 26.03, 60.83 - 30.41 = 30.42,
  52.28 - 30.41 = 21.87, 52.32 - 33.36 = 18.96 GiB. PP0 and PP1 spend their budget,
  PP2 and PP3 do not.
- The one `Available KV cache memory` line per boot is a single rank's number, not a
  minimum, per the code note above. Taking it as PP0's, and PP0 as the stage that binds,
  gives 23.08 x 1024^3 / 1800 = 13,767,756 bytes per block = 13.13 MiB per block, and
  13,767,756 / 3232 = 4,260 bytes per token at the 3232 lcm block. The display value
  carries plus or minus 0.005 GiB of rounding, which is plus or minus 0.003 MB per
  block. The whole derivation rests on an assumption about which rank printed, and E2 is
  the experiment that replaces it with a measurement.
- A pool gain is only useful in whole residents. Five 1M residents need 5,000,000
  tokens and the pool is 5,373,134, which is 5.37x. A sixth needs 6,000,000, which is
  6,000,000 / 5,373,134 = 1.1167, so +11.67 percent, or +626,866 tokens. One percent
  is 53,731 tokens and buys nothing at the resident boundary. It helps only mixed
  length workloads, so a candidate must clear +11.67 percent to change admission, and
  +1 percent is the bar for "interesting, keep looking".
- Cost of one Qwen4Exp layer in weights: 512 experts x 4.9158 MB = 2,516.9 MB fp8 =
  2.34 GiB, plus about 0.11 GiB of non-expert GDN matrices (`benchmark/THEORY.md:103`
  gives 4.174 GB across 36 GDN layers). So moving one layer off a stage moves roughly
  2.45 GiB of resident weights.
- Ceiling for the E2 gain, if the binder is PP0 and if its bytes per block did not
  change: 2.45 / 23.08 = +10.6 percent, which is 570,000 tokens. That is under the
  626,866 needed for a sixth resident. The bytes-per-block term falls too when a
  KV-bearing layer leaves the binder, so the real ceiling is higher, by an amount I
  cannot compute from these reads.

Guessed, stated as guesses:

- Guess 1: PP0 is the binding stage. Grounds: largest weight load at 34.18 GiB, most
  layers at 13, embedding on stage 0, and card 0 at the budget. Contradicted by the
  same data: PP1 also sits at the budget and shows a larger `used minus weights`
  (30.42) than PP0 (26.03) while carrying one layer fewer. Either card index is not PP
  rank, or PP1 holds about 4.4 GiB of non-KV memory that PP0 does not. E2 measures
  which.
- Guess 2: the 13,12,12,11 split and 0.9453 were tuned for a base whose per-stage
  loads and group geometry differ, so they are unlikely to be optimal now. The
  rebase note records the same suspicion. No proof.
- Guess 3: `used minus weights` attributes a stage's whole steady-state footprint to
  weights plus KV. CUDA graph pools, the platform transient floor, and PP handoff
  buffers are inside that residue and are not separated by anything I read.

## E1, re-test the extensible KV cache. Funded, 2 reboots

RUN 2026-12-19, CLOSED, outcome SUPERSEDES the pass question below. The virtual-memory path
runs on these cards, proven by `Extended KV cache to 1784 blocks` on all four ranks with
`Memory after warmup:` on all four and no refusal, no fallback and no remap line. At shipped
util it buys no capacity, pool `5,325,373 - 5,373,134 = -47,761` tokens, `-47,761 / 5,373,134
* 100 = -0.89 percent`, so both capacity bars read NO, and it costs decode, cold sustained
`226.47` against `202.24`, `(202.24 - 226.47) / 226.47 * 100 = -10.70 percent` at matched
acceptance, against a bar at `225.3 * 0.98 = 220.8`. Cadence is a non-result, `+5.75 percent`
derived from the rate, under the 7.0 percent one-draw floor and off the control tok/cycle band.
The result reproduces November on a second independent basis. The lane keeps the allocator OFF
and `EXT_KV=1` stays as the probe hook. The hypothesis, the bars and the boot-read list below
stay as written pre-run. Record: `experiments/0042-extensible-kv.md`.

Hypothesis. On this base, with everything else as shipped and
`--gpu-memory-utilization 0.9453` held fixed, the extensible allocator gives a pool
within 1 percent of 5,373,134 tokens or larger, and does not cost more than 2 percent
of single-stream decode or of plateau cadence at matched tokens per cycle. If both
hold, OFF is a stale deviation from an upstream default and should be dropped.

Toggle. `EXT_KV=1` in the environment of the unit. The serve script reads it at line
152 and then omits `--no-enable-extensible-kv-cache`. No file is written. Mechanism
choice is recorded in the next section.

Prior, same lane, same serve script, measured 2026-11-03 on dev541 and dev542
(`benchmark/results.md:4424-4585`), tagged measured but 783 commits old:

| datum | extensible ON | extensible OFF |
|---|---|---|
| pool tokens at util 0.9453 | 5,182,089 | about 5,314,000 (the note says -2.5 percent) |
| pool tokens with util also dropped to 1.0 | 5,468,656 | not applicable |
| cold sustained tok/s | 189.5, 184.7 | 207.7, 210.8 |
| cold win avg | 185-195 | 212.6, 214.3 |
| cold TTFT s | 69.6-70.8 | 68.6-68.7 |

Sustained means of those pairs: ON 187.1, OFF 209.25, a gap of 22.15, which is
22.15 / 209.25 = 10.6 percent lower. Step time scales the other way:
209.25 / 187.1 = 1.118, so 11.8 percent longer per step. The note's own headline is
-7.2 percent, computed as (204 - 189.5) / 204 against the dev65 band rather than
against a paired control. Both readings are on record; I quote both.

Recorded mechanism from that note: committed KV physicals land in VMM-mapped chunks
and break the locality that the estimator's contiguous `cudaMalloc` gave the fp8-KV
decode reads. Nothing in the 26 commits since is such a fix. That is the strongest
argument for skipping E1, and it is why the pass bar is set where it is.

Cell. Cold 988k single stream, and one n7 draw. Same shape as the cert:

```
bench.py --ctx 1000000 --fills 100 --concurrency 1 --decode 4096 --cooldown 60 --warmup
bench.py --ctx 1000000 --fills 67 --concurrency 7 --decode 4096 --cooldown 60 --warmup
```

Salts. Phase A fires them on the live boot as the shipped control, E1 repeats the
same salts on the ON boot. Reuse across a reboot is deliberate: the prefix cache dies
with the boot, so the same salt is cold on both, and OPS-AGENT's cross-boot rule
names the same salt on another boot as a valid comparison.

- cold: 303401 (control on the live shipped boot, repeat on the ON boot). Redraw slot 303501.
- n7: 303701 (same pairing). Redraw slot 303801.
Revised 2026-12-19 before any fire. The salts written above, 301101 and 301401, are spent:
the 2026-12-18 runs fired 301001 and 302101 and 303101, and OPS-AGENT puts the same-boot
floor at 100 above the 24 h maximum because `bench.py` stream seeds span about 100, so
301101 sits inside the span of a salt already used. The spent ceiling is now 303101, fired
by E2, with 303301 held as E2's unused redraw slot. Spacing inside a boot stays at 300.

Boot-time reads on the ON boot, all before any cell:

- `GPU KV cache size` tokens and `Maximum concurrency` against 5,373,134 and 5.37x.
- `Extended KV cache to N blocks`, `Remapping the KV cache`, `Extensible KV cache off`,
  `VMM`, `granule`, `IMEX`, `withholds memory`, and the platform floor line. Any one
  of them is a datum about which path ran.
  Amended 2026-12-19 by the pre-fire audit. Of that list only the first three exist as log
  text on this commit. `withholds memory` is not a string anywhere in the tree. No log line
  prints `VMM` or `granule`, and the 2 MiB floor is a code constant at
  `utils/extensible_tensor.py:25`, so neither is an observable. Both `IMEX` lines,
  `Extensible KV cache off:` at `config/vllm.py:3756` and the `No IMEX channel:` warning at
  `:3765`, need `EXPORTS_FABRIC` in the KV-cache access set, which a lane with no KV connector
  does not have, so they cannot fire here. The platform floor line
  `KV cache sizing keeps` is printed only when extensible is OFF and only when the floor
  exceeds the profiled headroom, and it occurs zero times in the 372 MB capture, so its
  absence proves nothing on either arm. What the corrected script reads instead is the
  executor warning `Disabling the extensible KV cache:`, the worker line `Memory after
  warmup:`, the `caps this instance at` warning that the 0.9453 util can raise on the extensible
  path, `Extended KV cache to`, `Remapping the KV cache from`, and the FABRIC decline warning
  at `utils/vmm_driver.py:416`, each with a line count and an explicit ABSENT when it is not
  there.
- `Setting attention block size to 3232` count, `kv cache group sizes`, `kv lcm block
  sizes`. These must read exactly as shipped. If the geometry moved, the pool number
  is not comparable and the campaign voids itself rather than reporting a delta.
- `Model loading took` per rank, `Available KV cache memory`, which is one rank's figure
  because the line is `info_once`, and `nvidia-smi` per card. These are the same reads
  E2 uses for the split.
- Wall seconds from firing `deploy` to `deploy` returning healthy. The cert records a
  healthy reinstall at 140 seconds for this tree with the estimator, and the shipped
  boot reached `Available KV cache memory` 105 seconds after its banner. Startup cost
  is a side read, not a gate.
- `vllm:cache_config_info` to confirm `enable_extensible_kv_cache="True"` actually
  resolved, and `ERROR` count 0.

Pass threshold, fixed before the run.

1. Pool: the ON boot must reach 5,373,134 x 1.01 = 5,426,865 tokens. Below that, no
   capacity case. At or above 6,000,000 it admits a sixth 1M resident and is worth a
   second look whatever the decode axis says.
2. Cold decode: sustained must stay at or above 225.3 x 0.98 = 220.8 tok/s, and TTFT
   at or below 60.90 x 1.02 = 62.12 s, both against the control draws in Phase A
   rather than against the cert band.
3. Cadence: n7 plateau cycle ms must stay within 2 percent of the Phase A control at
   the same tokens per cycle, within 34.0 to 34.9. Judge it only at matched tokens per
   cycle, per the n7 column rule. A draw off that band is a report, not a read.
4. Any `Extended KV cache` line whose block count differs from 1800 must be explained
   in the record before the pass or fail call is made.

Negative result path. If VMM is refused on this driver, or the pool lands under
5,426,865, or decode drops more than 2 percent, `OFF` stands and no further boot is
owed on this axis. That outcome closes a question that has been re-asked at every
rebase since 2026-11-03, and it costs one pair of reboots. It also settles whether the
upstream default is reachable on this hardware at all, which nobody has proved.

Bars and gates as carried by the corrected script, declared 2026-12-19, before any fire. The
audit was offline against `experiments/evidence-1218/` and `/tmp/probe-1218/`, 24 captured boot
windows of 372 MB, 10 captured cell logs, 37 captured cell JSONs, one captured
`cache_config_info` body, and the source at commit `e814cd0a26`.

1. Item 1 stands. The capacity bar is `5,373,134 * 1.01 = 5,426,865` tokens, and 6,000,000
   admits a sixth 1M resident. The pool is not a timing column, so the bar is resolvable at
   one boot. Geometry must read flat on both boots, group sizes `(3232, 3232, 3232, 3232, 8,
   3232)`, `kv lcm block sizes 3232`, `block_size="3232"`, util 0.9453, or the pool delta
   means nothing and the campaign voids itself.
2. Item 2 stands as a bar, and gains a resolution rule. The sustained column is not
   resolvable at one draw per arm: across the captured cold draws at matched acceptance,
   4.97 to 5.00, sustained spans 222.15 to 227.95 on a median of 225.71, which is
   `(227.95 - 222.15) / 225.71 * 100 = 5.80 / 225.71 * 100 = 2.57 percent`, and OPS-AGENT puts
   one draw's floor at about 7 percent. A gap under 7 percent prints NOT-RESOLVED and is not
   evidence for flipping a shipped default. A gap over 7 percent is a read, and the November
   reading, `(209.25 - 187.1) / 209.25 * 100 = 22.15 / 209.25 * 100 = 10.6 percent`, is that
   size. TTFT is the exception and carries the real decode bar: across the same captured draws
   it spans 60.65 to 61.10 on a median of 60.90, which is
   `(61.10 - 60.65) / 60.90 * 100 = 0.45 / 60.90 * 100 = 0.74 percent`, so the
   `60.90 * 1.02 = 62.12 s` bar sits above the draw-to-draw noise and one draw can decide it.
3. Item 3 is withdrawn and replaced. No bar is declared on n7 cadence at one draw per arm. On
   this base `cycle_int_ms` is null in all 37 captured cell JSONs with basis
   `no-cycle-interval`, because the counter the direct instrument needs is not published, so
   the cycle figure is derived: `1000 * tokens-per-cycle / median window rate`. Its per-token
   normalisation is `(1000 * tpc / rate) / tpc = 1000 / rate`, the reciprocal of the rate, so
   it is not a cost. The 2 percent the old item asked for is below both the 7 percent
   one-draw floor and the 2.178 percent boot term the crossed run measured,
   `(0.545 + 2.129 + 4.401 + 1.637) / 4 = 8.712 / 4 = 2.178 percent`, and this design gives
   each arm one boot, so an arm difference cannot be separated from a boot difference at all.
   The column prints acceptance, tokens per cycle, median window rate, the derived figure with
   its operands, and the guard state, as one draw, and decides nothing but a gross change.
4. Item 4 stands, and the block count now has a metric cross-check, `num_gpu_blocks` and
   `kv_cache_size_tokens` from `vllm:cache_config_info`.
5. New gate, before any cell. The arm of a boot is proven from the resolved
   `enable_extensible_kv_cache` label on `/metrics`, not from a log string. The label is
   present on both arms, verified against the 2026-12-18 capture and the verbatim
   2026-12-02 dump. The boot-log dump `'enable_extensible_kv_cache': False` exists only where
   False is non-default, so on the ON arm the key is absent from the dump and absence there
   proves nothing. Four readings place a boot: the label, the executor warning `Disabling the
   extensible KV cache:` from `executor/abstract.py:176`, whether `EXT_KV` is in the serving
   tree at depth 0 and 1, and the window itself. The states are ON, OFF_FORCED_VMM,
   OFF_UNTOGGLED and OFF_SILENT. `EXT_KV=1` leaves the flag unset rather than passing
   `--enable-extensible-kv-cache`, so config resolution decides, and it can decline with no
   log line at all when `kv_cache_host_pinned` is set. Cells fire only on ON. A boot reading
   OFF_FORCED_VMM is the answer to the hardware question and costs no cell, because that boot
   is the shipped configuration and a draw on it is a duplicate control.
6. New gate, before any reboot. Phase 0 refuses a lane carrying a leftover drop-in, a
   `DropInPaths` entry that is not exactly this run's file, E2's staged serve copy at
   `logs/0042-serve-4x-1m.sh.repo`, or E3's renamed draft artifact. As of this audit the
   staged serve copy is present on the box, so the first fire will refuse until it is archived.
7. Gates replaced after the audit. The retention check moves to the `cache_config_info` label,
   because `'prefix_cache_retention_interval': 0` occurs zero times in the 372 MB capture: the
   serve script's 0 equals the vLLM default and the log dumps non-default args only. The
   shipped-state check on the int8 arms moves from the string `as W8A8 int8`, which occurs zero
   times in the same capture and so could never fire, to a `VLLM_QWEN4EXP_{DRAFT,DENSE}_W8A8`
   read of the serving tree. That read is at the MainPID and direct-children level, because in
   the captured process tree the four worker processes carry `VLLM_USE_RUST_FRONTEND` and
   nothing else: `MODEL`, `VLLM_PP_LAYER_PARTITION`, `VLLM_QWEN4EXP_DRAFT_W8A8` and `EXT_KV`
   are on 3 of 3 depth-0/1 processes and 0 of 4 workers, and `VLLM_USE_RUST_FRONTEND` is on 4
   of 4 workers. A depth-2 read therefore returns an empty signature, an empty signature
   compares equal to a later empty signature, and the shipped-state assertion would have passed
   on a contaminated boot. Absence is recorded as `KEY=<absent>`, an empty baseline is itself a
   refusal, and `tail_match_frac` is reported but is not a validity gate, because across the 21
   captured n7 draws it never reaches 1.0 and its maximum is 0.9563.

## E2, do 13,12,12,11 and 0.9453 still deserve to be the values. Funded, 2 reboots

SUPERSEDED 2026-12-19 by the E2 run. Candidate `12,12,12,12` read pool 4,791,044 against control 5,373,134, (4,791,044 - 5,373,134) / 5,373,134 = -10.83 percent, both bars NO, so `13,12,12,11` and `0.9453` stand and the last stage PP3 binds, not PP0. Record: `experiments/0042-pp-partition.md`. The hypothesis and the rank-0 binder guess below stay as written pre-run.

Hypothesis. One stage binds the pool while another keeps 8 GiB of its budget unused,
so a partition that moves resident weight bytes from the binding stage to a stage with
slack raises the pool. Candidate: `12,12,12,12`, which moves layer 12 from PP0 to PP3
and leaves PP3 the stage with the smallest KV share.

Toggle and its cost, read in code. `VLLM_PP_LAYER_PARTITION` is exported
unconditionally at serve script line 54, so a systemd `Environment=` drop-in is
clobbered and cannot carry this variable. `--gpu-memory-utilization 0.9453` is a CLI
literal at line 228. The only lever the script leaves open is `"$@"` at the end, and
the launcher already owns that position with two flags that must never be lost. So
E2 edits serve script line 54 on the box, under a backup with a sha256 assertion and a
restore trap. The script also re-asserts the shipped sha after the restore boot.

Candidates, at most two, one funded. The script validates the argument before anything
can fire: four comma-separated counts, every field digits, and the four summing to the 48
hidden layers of this checkpoint. The old glob let `12,12,12,12,12` through, where it died
inside the engine and cost a reboot.

1. `12,12,12,12`, funded. Direction up. Predicted magnitude: between 0 and +10.6
   percent from the weight term alone (2.45 / 23.08), which is 570,000 tokens, plus an
   uncomputed term from the KV bytes per block that leave PP0 with the layer. Under
   the arithmetic in the previous section this cannot reach the +626,866 tokens that a
   sixth resident needs, unless the bytes-per-block term is the larger one. Ceiling
   stated as a ceiling, not a forecast.
2. `11,13,12,12`, not funded, one boot if candidate 1 raises the pool at all. It moves
   two layers off PP0 and feeds PP1 and PP2, so the weight term is about 2 x 2.45 =
   4.90 GiB freed on the binder, which is 4.90 / 23.08 = +21.2 percent, or 1,140,700
   tokens, enough on its own bound to reach the 6,000,000 a sixth resident needs. Held
   back because it changes three stages at once, and because running it before the split
   is known would teach me nothing about which stage was binding.

Prediction discipline. Any pool number before a boot is a guess. The candidate
boots to read one number, and the campaign's value is the per-stage split that comes
with it, which no offline read can produce, because the code logs it at DEBUG
(`gpu_worker.py:941-955`) and the INFO line is a single rank's. One boot teaches
exactly these INFO readings: the pool figure, the four per-rank `Model loading took`
weights, the per-card `nvidia-smi` used figures, and one rank's `Available KV cache
memory`. There is no per-stage available-memory line at INFO, so E2 records one such
number per boot and does not claim four. The split each rank holds is read from the four
worker environments.

Cell. One cold draw at salt 303101, sanity only, report-only. The gate is a boot-time
number, so E2 spends no benchmark lottery.

Boot gates after the candidate reboot, all mandatory: HEAD `e814cd0a26`, tree
`286b4172a7`, banner `dev331+ge814cd0a2`, attention block 3232 on four workers,
`max_num_batched_tokens` 9728, `num_speculative_tokens` 4, retention 0, `kv lcm block
sizes 3232`, group tuple unchanged, ERROR count 0, health 200. Plus one new
observable that proves the partition took: the four `Model loading took` values must
no longer be the shipped set, and PP0's must fall by about 2.4 GiB.

The confounder to write down before the run: 48 layers at PP=4 makes the engine's own
default split exactly `12,12,12,12`, which is the funded candidate, so a pool gain on its
own cannot tell an applied candidate from a dropped one. The worker `/proc` environment
read settles it, and the script treats it as a hard gate taken before that boot is
counted: four of four serving workers must hold the candidate value on the candidate
boot, and four of four must hold `13,12,12,11` on the restore boot, so a lane that fell
back to the engine default cannot be recorded as shipped state. The same read gates
phase 0 and the final assertions.

Pass threshold, fixed before the run.

- Interesting: pool at least 5,373,134 x 1.01 = 5,426,865 tokens.
- Ship-worthy on capacity alone: pool at least 6,000,000 tokens, which is the sixth
  resident.
- Falsifier of the "PP0 binds" model, in writing: candidate raises the pool by less
  than 1 percent while PP0's `used minus weights` gap over PP2 or PP3 does not narrow,
  or the pool falls. Either result says the binder is not where the model puts it, and
  the whole rebalance axis closes at this geometry. Second falsifier: the pool moves
  but the per-card reading shows the receiver, not the giver, at the budget, which
  means I moved the constraint rather than removing it.
- If the candidate boot fails its gates or the deploy rolls back, E2 restores the
  shipped line, redeploys once, and stops with an OWNER ACTION. No retry, per the
  failure playbook rule about not running the same tree twice blind.

Utilisation is not touched by E2. 0.9453 and the partition are coupled through the
same min, so E2 holds util fixed and reads the split. A util probe is a separate
campaign with its own boot pair, and it is worth less: cards 2 and 3 show that util is
not what starves them.

## E3, is patch 2 still worth what the docs claim. Rationale. Design of record at the end

Two reboots and 36 minutes on the cheap path, four reboots and about 90 minutes once the
accept-window retries and a failed gate boot are priced. The owner funded it, so it is
scripted at `0042-draft-head-ab.sh`. What follows is the first sketch. The design of
record is the last section of this file, and it drops the three draws per arm in favour
of the shipped boot, so read the cell plan and the threshold list below as superseded.

What the code says, which settles the mechanism question with zero box time. The
toggle is a single file existence test, at
`vllm/models/qwen4_exp/nvidia/mtp.py:536-539`:

```
draft_ids_path = os.path.join(str(vllm_config.model_config.model), "mtp_draft_vocab_ids.pt")
if os.path.exists(draft_ids_path):
```

- It is not env-driven. `vllm/envs.py` has `VLLM_QWEN4EXP_PP_INT8_HOP`,
  `VLLM_QWEN4EXP_DRAFT_W8A8`, `VLLM_QWEN4EXP_DENSE_W8A8`, and
  `VLLM_QWEN4EXP_DENSE_W8A8_MIN_M`. There is no draft-vocab variable, and no other
  gate on this path in the tree.
- Files involved, all in the checkpoint directory. `mtp_draft_vocab_ids.pt` at the
  root, which is a symlink into `vocab/mtp_draft_vocab_ids.pt`, and
  `mtp.draft_lm_head.weight` mapped to `mtp_draft_lm_head.safetensors` by the root
  index. Only the `.pt` decides. With it absent, `draft_lm_head` stays None,
  `load_weights` sets `draft_active = False` and drops every name containing
  `draft_lm_head` (mtp.py:621-626), so the safetensors file becomes inert and the
  index entry is harmless. `compute_logits` then falls through to `self.lm_head`,
  which `load_eagle_model` installs from the target either way (mtp.py:568-572,
  606-618). That is the full 248,320-row head.
- Consequence: one `mv` of one symlink is the whole A/B. Nothing needs rebuilding,
  and no shard is touched.
- There is no runtime switch. `os.path.exists` runs once at model init, and the graph
  replay path bakes the choice at capture. One boot cannot host both arms. Two boots,
  one per arm, and the shipped lane is already one of them.
- Interaction to keep in mind: `VLLM_QWEN4EXP_DRAFT_W8A8` is read only inside the same
  `if` block (mtp.py:560-562), so moving the symlink off also disarms that arm. It is
  off in the shipped script, so today there is no interference.

Sequence as first sketched, superseded by the script.

1. Phase 0 on the shipped boot: identity gate, bootmark, 3 cold draws at salts
   302101, 302201, 302301. This is the small-head arm with zero risk. E3 takes its own
   salt base above 302000 because E1 and E2 spend the 3011xx to 3016xx band.
2. `mv mtp_draft_vocab_ids.pt mtp_draft_vocab_ids.pt.0042-off`. Rename the symlink in
   the root, not the target under `vocab/`, so the `vocab/` copy stays out of reach.
3. `deploy e814cd0a26 --no-git --timeout 900`. Absence proof: the log must NOT contain
   `MTP drafter scores a 49508-token draft vocabulary`. If it does, abort and restore.
4. 3 cold draws at the same three salts, 302101, 302201, 302301.
5. `deploy` again after the rename back, assert the claim line returns, assert HEAD,
   tree, banner, and the serve sha.

Exposure if the script dies between the move and the move back: the lane boots with
the full head and serves correctly. It is a performance and pool regression, not a
correctness one. The drafter scores 248,320 rows per draft step instead of 49,508, and
allocates the full-vocabulary logits buffer inside its decode graphs, so the pool will
read below 5,373,134. It is not an OOM risk, since the lane ran that way before patch
2 existed. Every later deploy re-asserts the claim line, and 0039-style phase 0 gates
on it, so a leftover state cannot survive one campaign unnoticed. `trap ... EXIT INT
TERM ERR` restores, and the restore itself fires the shipped boot rather than leaving
it down.

Predicted size of the effect, computed from `benchmark/THEORY.md:110-115` rather than
measured on this build. Draft head weight bytes: 248,320 x 2560 x 2 = 1,271,405,568 B
= 1.271 GB, versus 49,508 x 2560 x 2 = 253,480,960 B = 0.253 GB. In-situ dense read rate
on this box is 895 GB/s per card, THEORY.md's measured number, so one head evaluation
costs 1.42 ms with the full head and 0.283 ms with the small one. MTP-4 runs four draft
steps per cycle, so the pair costs 5.68 ms and 1.13 ms per cycle, a difference of
4.55 ms. Against the certified n7 cadence of 40.38 ms per cycle that is
4.55 / 40.38 = 11.3 percent. Against a cold single-stream cycle, which is 4.95 tokens
at 225.3 tok/s = 21.97 ms, it is 4.55 / 21.97 = 20.7 percent.

So the weight-read model puts the effect between 11 and 21 percent depending on which
cadence you normalize by, and the docs claim 9 percent on a smaller head. The model is
on the high side, most likely because part of the head stays in L2 across the four
steps, and because a real step also carries logits processing and the
`expand_draft_logits` scatter, which the small head pays and the full head does not.
Treat 11 to 21 percent as an upper bracket, not a forecast. It does say the true effect
should clear the 7 percent single-draw resolution floor named in OPS-AGENT, which is
what makes three draws per arm worth funding.

Metric and thresholds from the first sketch, superseded by the design of record.

- Cell: cold 988k single stream, 3 draws per arm, same salts across the two boots.
- Primary: `sust` median per arm, ratio R = sust_small / sust_full. Secondary: plateau
  cycle ms normalised to tokens per cycle, printed beside it, and read only against a
   control draw at matching tokens per cycle, because the two arms have different
   proposal coverage and therefore different acceptance.
- R at least 1.07: the README keeps its claim as written.
- R between 1.04 and 1.07: rewrite the row to the measured range and drop the 8.7
  percent figure, which was measured on the 40,000-row head.
- R below 1.04, or any draw with the full head reading faster: the patch no longer
  earns its artifact dependency at 49,508 rows. Keep the code, retire the claim, and
  mark the artifacts optional in `checkpoint/README.md`.
- Guard: acceptance must stay at or above 4.90 on both arms, or the pair is void and
  the draws are repeated at 302401 and 302501.

## Environment change mechanism, and which one each experiment uses

OPS-AGENT puts env experiments in `~/.config/systemd/user/qwen38-fn.service.d/<name>.conf`
plus `systemctl --user daemon-reload`, and requires the drop-in to be removed and
reloaded before the restore deploy, or the restored boot carries experiment flags.
Both scripts follow that shape, each in the way its variable allows.

- E1 uses the drop-in. `EXT_KV` is read by the serve script through `${EXT_KV:-0}` at
  line 152, so the unit env reaches it, and the shipped file is never written. The
  script creates `0042-extkv.conf`, reloads, boots, measures, deletes the file and the
  directory if it became empty, reloads again, boots back, and then proves the final
  boot has no experiment flag: `enable_extensible_kv_cache="False"` in
  `vllm:cache_config_info`, no `Extended KV cache` line in the boot window, drop-in
  directory absent, and serve script sha equal to `82d9ff4fdf71...` or, once E2 has run
  or the owner ships the reviewed copy, `81cb90fdb4d4...`. E1 writes no serve file, so
  it takes either reviewed value.
- E2 cannot use a drop-in, because serve script line 54 re-exports
  `VLLM_PP_LAYER_PARTITION` and wins over anything systemd put in the environment. It
  edits that one line instead, after copying the file to a timestamped backup and
  asserting the backup sha equals the shipped sha, with a restore trap on EXIT, INT,
  TERM, and ERR, and a final phase that re-asserts the shipped sha. Chosen over the
  alternative of a drop-in that replaces `ExecStart` with a wrapper script, which would
  leave two new files behind on a crash and move MainPID, and over adding a new gate to
  the serve script, which changes shipped code for a test.
- Neither script uses `--wheel`. Both reboots in both scripts are
  `qwen38-fn deploy e814cd0a26 --no-git --timeout 900`, which sidesteps the Text file
  busy trap and the `state/installed_wheel` string-compare trap, since no install runs.
- Neither script issues `qwen38-fn stop`, `start`, or `rollback`, and neither issues a
  systemctl control verb other than `daemon-reload`. The `daemon-reload` calls are the
  ones the OPS-AGENT drop-in rule requires. If a genuine need for a standalone stop
  ever appeared, the rule is an OWNER ACTION line and a halt, and that did not happen
  in these designs.
- E3 uses no env mechanism at all. Its toggle is one symlink rename inside the
  checkpoint directory, so it creates no drop-in, writes no shipped file, and issues no
  `daemon-reload`. Its only systemctl use is read-only `show`. Its two reboots are the
  same `deploy e814cd0a26 --no-git --timeout 900`, for the same two reasons.

## Files

- `benchmark/experiments/0042-followups-plan.md`, this file.
- `benchmark/experiments/0042-extensible-kv.sh`, E1. `--plan` prints, `--control` runs
  Phase A, no argument runs the campaign. The three scripts pass `bash -n`, and the
  python blocks inside them pass a syntax check.
- `benchmark/experiments/0042-pp-partition.sh`, E2. `--plan` prints, `--control` records
  the live boot split with no reboot, no argument runs the campaign with the default
  candidate `12,12,12,12`, and one argument selects a different partition.
- `benchmark/experiments/0042-draft-head-ab.sh`, E3. `--plan` prints, no argument runs
  the campaign. It has no `--control` mode, because arm A needs no new cell: phase 0
  harvests the arm A numbers that already exist on the box.
- Phase A lives in `0042-extensible-kv.sh --control`. It writes no config and issues no
  reboot. `0042-pp-partition.sh --control` is the same kind of read for the split, and
  costs one boot-free run if E1 does not run first.
- No script here is fired by this session. They are local files for the owner.

## Places where I reasoned from a commit subject line

- The list of 26 commits that touched the extensible path since the November probe came
  from `git log --oneline`, so I know each one's title and none of its diff. My claim
  that no commit since is a page-locality or Ampere read-path fix is a reading of those
  titles. `2cfbe17c92`, `17bcbd30e4`, and `260b0c6d7e` could still change the decode
  picture, and only a boot settles it. E1 is that boot.
- `a7969e71`, `a5fa2515`, `2ef14f90`, and `e2b8fd7e` I read as diffs, not titles, and the
  code findings above about the draft head, the layout refusal, the granule, and the
  stage min come from those diffs and from the resolved sources.
- The November extensible numbers are quoted from `benchmark/results.md`, which records
  what was seen on the box on 2026-11-03. I did not re-derive them, and I did not see
  those boots.

## What stays unknown after all of this

- Whether VMM works on the CMP 170HX patched driver. Only a boot answers it. E1 answers
  it as a side effect.
- Which PP stage binds the pool on the shipped lane. E2 settles it indirectly and the
  reading points at PP3, the last stage (`benchmark/experiments/0042-pp-partition.md`).
  A direct read still needs DEBUG logging, because the per-stage numbers are
  DEBUG-only and the INFO line is a single rank's `info_once`.
- Whether cards 0 and 1 map to PP0 and PP1. The load lines give pids and ranks, but I
  did not read the device assignment, so card to rank is assumed. One `nvidia-smi`
  `--query-compute-apps` read on the next box call closes it, and E2 records it.
- The README ~9 percent and 8.7 percent draft-head figures, until E3's two boots run.
- The reason card 1 reads 335 MiB above the 0.9453 budget. Flagged, unexplained.

## E3, draft head A/B, the design

Script: `benchmark/experiments/0042-draft-head-ab.sh`. It passes `bash -n`. Its verdict
block was compiled and then run against synthetic cell files on this workstation, so the
parse, the fallbacks, and every printed division were exercised with no box contact. The
phases that touch the lane have never run. Nothing here was fired.

This section is the design of record. It replaces the cell plan and the threshold list in
the section titled "E3, is patch 2 still worth what the docs claim".

Hypothesis. Patch 2 still earns its artifact dependency at 49,508 draft rows. Patch 2
makes the drafter score a truncated head instead of the target head once per draft step.
The README claims about 9 percent, one table row claims 8.7 percent single stream, and
both were measured when the head held 39,532 rows. Two things moved since: the head grew
25.24 percent, and `2ef14f90` changed how the drafter obtains a head, so it installs the
target's rather than allocating its own. Test: run the shipped lane as arm A, run the same
tree with the artifact renamed away as arm B, and compare.

Arm A is the shipped lane. Arm B is the same tree, the same serve script, and the same
geometry, with the drafter scoring 248,320 rows per draft step.

Rows and bytes, arithmetic:

```
rows now   (253,481,064 - 104) / (2,560 x 2) = 253,480,960 / 5,120 = 49,508
rows then  (202,403,944 - 104) / (2,560 x 2) = 202,403,840 / 5,120 = 39,532
row growth (49,508 - 39,532) / 39,532 = 9,976 / 39,532 = 25.24 percent
full head  248,320 x 2,560 x 2 = 1,271,398,400 B
small head 49,508  x 2,560 x 2 =   253,480,960 B
head then  39,532  x 2,560 x 2 =   202,403,840 B
bytes not read per step, today 1,017,917,440, which is 80.06 percent of the full head
```

The correction to the sketch above: 248,320 x 2,560 x 2 is 1,271,398,400 B. The sketch
printed 1,271,405,568 B, which is 248,321.4 rows. The millisecond figures are unchanged.

Toggle. One rename, inside the model directory, on one filesystem:

```
mv $MODEL/mtp_draft_vocab_ids.pt $MODEL/mtp_draft_vocab_ids.pt.0042-off
```

Read in code, `vllm/models/qwen4_exp/nvidia/mtp.py:536-539`, the gate is
`os.path.exists(os.path.join(str(vllm_config.model_config.model), "mtp_draft_vocab_ids.pt"))`.
It is the only toggle and there is no env var. With that path absent, `draft_lm_head`
stays None, `load_weights` drops every name containing `draft_lm_head` at lines 621-626,
the draft head safetensors file becomes inert, and `compute_logits` falls through to the
target head that `load_eagle_model` installs at lines 568-572 and 606-618. `os.path.exists`
runs once at model init and the capture path bakes the choice, so one boot cannot host
both arms.

The rename keeps the inode and the target string, so it is reversible byte for byte. The
script records both full paths, `readlink`, `realpath`, the inode, and the sha256 of the
`.pt` at phase 0, and re-asserts all five after the return. Verified on this workstation:
the round trip preserves the target string, the resolved path, the inode, the symlink mode,
and the bytes. The `.pt` is 397,693 bytes, so hashing it is free. The
253,481,064-byte draft head payload is never opened, hashed, moved, or chmod-ed, and
nothing under `vocab/` is touched. The `vocab/` directory holds the stale 39,532-row head,
which is why the rename targets the root symlink and not that file.

Read-only check that must be run before firing, since the model directory comes from
`~/stacks/qwen38-fn/env` and not from this file:

```
M=$(sed -n 's/^[[:space:]]*\(export[[:space:]]\{1,\}\)\{0,1\}MODEL=//p' ~/stacks/qwen38-fn/env | tail -1 | tr -d "\"'"); ls -l "$M/mtp_draft_vocab_ids.pt"; readlink -f "$M/mtp_draft_vocab_ids.pt"; stat -c '%i %s %F' "$M/mtp_draft_vocab_ids.pt"
```

Expect a symbolic link about 28 bytes long, mode `lrwxrwxrwx`, whose target string reads
`vocab/mtp_draft_vocab_ids.pt`, resolving to a 397,693 byte regular file inside the model
directory. The script re-runs the same checks and stops with an OWNER ACTION if the shape
differs. It also compares the directory against the model path in the boot log, so a
rename cannot land on a checkpoint that nothing loads.

Boots and minutes. 2 reboots and 36 minutes on the cheap path. Three accept-window
attempts at 900 seconds and one gate failure that costs the trap's return boot reach 4
reboots and about 90 minutes. No reboots are spent on arm A, because the live lane
already is arm A. Phase 0 costs 2 minutes, the arm B boot with its assertions 8, the
cold cell 5, the n7 cell 9, the window read 3, and the return boot with the
shipped-state assertions 9. Both reboots are `qwen38-fn deploy e814cd0a26 --no-git
--timeout 900`. No `--wheel`, because the install runs before the stop and this boot holds
`vllm/vllm/vllm-rs` open, and because the install decision is a string compare against
`state/installed_wheel` that never inspects artifacts. No `stop`, `start`, or `rollback`,
and no systemctl control verb, since a rename needs no drop-in and so no `daemon-reload`.

Cells. On arm B only, single tenant, in this order, each inside one
`benchmark-run/vllm-cell-gate` call, which carries the in-call idle gate, the counter
snapshot pair, and the bootmark pair:

```
bench.py --ctx 1000000 --fills 100 --concurrency 1 --decode 4096 --cooldown 60 --warmup --salt 302101
bench.py --ctx 1000000 --fills 67 --concurrency 7 --decode 4096 --cooldown 60 --warmup --salt 302201
accept_window.py --salt 302101 --trials 3, repeat 302101, then 302201 if still n<3
```

No hand-rolled sleeps and no polling between cells. `BOOTMARK-SAME=no` in any gate stops
the run, and the trap then returns the lane. The window read runs last so its warm pass
cannot inflate a timing draw. Only a read that returns n=3 counts.

Salts. 302101 and 302201, reserved for E3, both above the spent ceiling 301010 and 100
apart. bench.py seeds stream i at salt+i, so the n7 draw spends 302201 to 302207. The next
campaign after this one starts its first base above 302210. A redraw needs a fresh boot,
because the prefix cache dies with the boot and a same-boot repeat of a 988k prompt reads
warm, so a redraw re-uses the same salt on a second arm B boot at a cost of 2 more reboots
and 19 more minutes. That is the only salt-disciplined redraw path, and it is the owner's
call.

Arm A reference. Phase 0 harvests `logs/0039-cert/cold-*.json` and `n7-*.json` into
`logs/0042-draft-head/A-ref/`, and records the literals from OPS-AGENT's numbers of
record: cold sustained median 225.3, TTFT median 60.90, pool 5,373,134, window MEAN 4.950
over 3 trials with a 4.90 floor, n7 cycle 40.38 and 39.51 ms at 34.0 and 34.1 tokens per
cycle. Measured on tree `286b4172a7`, so the comparison is same-tree. It is cross-boot and
cross-salt, which is the price of the 2 reboots saved. The n7 rule names a same-salt draw
on another boot as valid, and that pairing is not available here, so the cadence read rests
on matched tokens per cycle and the cold read carries an unbounded content lottery.

Optional pre-phase the script does not run: one cold draw at salt 302101 on the current
live boot, before the rename. It costs no reboot and 5 minutes, and it turns the cold pair
into a same-salt pair. Write the json under the name below, which is the name the verdict
block looks for, and it prints the paired line beside the cert pair. Fire it through the
gate:

```
/home/vllm/stacks/qwen38-fn/benchmark-run/vllm-cell-gate --base-url http://127.0.0.1:8000 --attempts 10 --pre-label ctl-302101 -- timeout 900 /home/vllm/stacks/qwen38-fn/vllm/.venv/bin/python /home/vllm/stacks/qwen38-fn/patchset/benchmark/bench.py --base-url http://127.0.0.1:8000 --ctx 1000000 --fills 100 --concurrency 1 --decode 4096 --cooldown 60 --warmup --salt 302101 --label ctl-cold988-302101 --json /home/vllm/stacks/qwen38-fn/logs/0042-draft-head/ctl-cold-302101.json
```

Prediction before the run, priced from the bytes. The weight-read model uses the measured
in-situ dense read rate of 895 GB/s per card:

```
one full-head evaluation   1,271,398,400 / 895e9 = 1.4206 ms
one small-head evaluation    253,480,960 / 895e9 = 0.2832 ms
saving per draft step, from the unrounded byte counts, = 1.1373 ms
saving per cycle, 4 steps   1.1373 x 4 = 4.549 ms
against the certified n7 cycle 4.549 / 40.38 = 11.27 percent
against a cold cycle, 4.95 tokens at 225.3 tok/s = 21.97 ms, 4.549 / 21.97 = 20.71 percent
```

The same model on the 39,532-row head gives a saving of 1.1944 ms per step and 4.778 ms per
cycle, so head growth took (4.778 - 4.549) / 4.778 = 4.78 percent of the benefit away. Held
against the 8.7 percent row, that predicts 8.7 x 4.549 / 4.778 = 8.28 percent today, if the
cycle time is unchanged and if nothing else moved. The bracket to expect is therefore 8.3
percent by that scaling, 11.27 percent by the n7 cadence model, and 20.71 percent by the
cold model. Inferred, and it is a model: it prices bytes read and ignores the L2 share of
the target head, the `expand_draft_logits` scatter that only arm A pays, and the fact that
arm B now reads a head the target also uses. It also ignores acceptance, which can move,
because arm B proposes from the whole vocabulary. Expectation is a number above the 7
percent single-draw floor, which is what makes one draw per arm worth two reboots.

Pass thresholds, fixed before the run and written here so no reading is fitted afterwards.

1. Arm B proof, mandatory. The boot window after the last banner must hold zero `MTP
   drafter scores` lines. Read in code, mtp.py:563 is the only log statement on that path
   that differs between arms, so absence is the proof and no positive line exists to
   assert. One line means the toggle did not reach the boot. The script then stops, and the
   trap returns the lane. The same read is taken again immediately before any cell fires,
   together with the disk state of the two names, so a resumed run whose DONE-boot-b marker
   is on disk while the live boot came back on arm A stops with an owner action instead of
   publishing arm A draws as arm B.
2. Corroboration, report only. The last stage's `Model loading took` figure should fall by
   about 0.24 GiB, since the drafter stops allocating its own 253,480,960 B head. Inferred
   from the code, not measured, and the per-rank labels come from the load lines.
3. Cold, the primary response, because patch 2's claim is a per-draft-step decode claim.
   gain = (A_sust - B_sust) / B_sust x 100. At or above +7.0 percent the draw clears the
   single-draw floor and the README's order of magnitude stands at 49,508 rows. Below +7.0
   the draw resolves nothing and the row stays unverified. A negative gain, arm B faster,
   is a finding either way and is reported as one.
4. n7 cadence, the deciding shape. Normalize each arm: cycle ms divided by tokens per
   cycle, with tokens per cycle printed beside it, and read only inside 34.0 to 34.9.
   gain = (B_norm - A_norm) / B_norm x 100, same +7.0 percent floor. Outside the band it is
   a report, not a read.
5. Guard, acceptance. The arm B window read must return n=3 with MEAN at or above 4.90.
   Below that the proposal set moved and the timing pair is void. The 0042 cert floor is
   4.90 with a 4.950 MEAN and a 4.995 record.
6. Guard, cleanliness. Every kept draw needs bg 0, preempts 0, match 100, and
   `BOOTMARK-SAME=yes` in its gate. One draw that fails any of these is dropped, not
   averaged.
   The verdict block enforces 4, 5 and 6. Rows failing the cleanliness guards never reach
   a median, and the dropped count and names print first. A side outside the 34.0 to 34.9
   band, or a window read that is missing or under 4.90, prints
   `VERDICT: NO-READ` with the reason in place of the gain claim. The divisions print
   either way, so the arithmetic stays checkable by hand.
7. Geometry, mandatory. Block 3232 on four workers, `max_num_batched_tokens': 9728`,
   `'num_speculative_tokens': 4`, retention 0, group tuple unchanged, `kv lcm block sizes
   3232`, ERROR count 0, health 200, HEAD `e814cd0a26`, tree `286b4172a7`, banner
   containing `dev331+ge814cd0a2`, on both boots. A moved geometry voids the comparison.
8. Reporting only. Cold TTFT, cold in-rate, n7 sustained, n7 in-rate, n7 TTFT, the pool
   line, and per-card device memory. The rate columns at n7 are lottery dominated, with a
   spread of 20.7 percent on wall per emitted token and 19.5 percent on sustained across
   four shipped boots of one tree.

Pool is reporting only, and the expected reading is flat. Arm B adds 1,017,917,440 B =
0.948 GiB of residency on the stage that holds the drafter. October's paired read left the
pool line unchanged, and stage 0 binding is not the reason: E2 infers the last stage as
the binder (`benchmark/experiments/0042-pp-partition.md`), and E3's own pair moves the pool
50,746 tokens between arms on this tree (`benchmark/experiments/0042-draft-head-ab.md`).
If the pool does move, the size of it: 1,017,917,440 B / 4,260 B per token = 238,948 tokens,
which is 238,948 / 5,373,134 = 4.45 percent. The 4,260 B per token figure is inferred from
one rank's `Available KV cache memory` display value, so treat the product as an order of
magnitude (203,787 tokens at the calibrated 4,995 B per token).

Exposure, and how the trap bounds it. From the mv to the return boot the lane runs arm B.
Inside a clean run that window is about 30 minutes: 8 for the boot, 5 plus 9 plus 3 for the
cells, and about 5 of the return boot's own minutes are inside the window too. If the script
is killed, `EXIT`, `INT`, `TERM`, and `HUP` all run the same handler, which moves the symlink
back and then issues the return deploy, so the exposure ends within one boot, near 6 minutes,
and the lane cannot be left on arm B by an accident of timing. The handler is installed
before the first rename, and it is inert while the shipped name is the one on disk, so no
path can toggle the arm without it. The handler keeps two flags apart: the shipped name
being a symlink on disk again, and a boot of the shipped arm having completed and been
asserted. A death during the return boot therefore still gets a return boot. `SIGKILL`, a
container death, or a host power loss skips every handler. The symlink then stays renamed.

What that costs is bounded and it is not correctness. Read in code, the target still
verifies every draft, and arm B only scores more rows per step, so the lane serves the same
outputs. Priced from the bytes and set against the certified cadence on this tree, arm B
costs 4.549 ms of modelled draft work per cycle, which is 4.549 / 40.38 = 11.27 percent of
the n7 cycle. Inferred, and low confidence: the pool may also fall by up to 238,948 tokens,
which is 4.45 percent, and October's paired read says it stays flat. The lane ran with the
full head before patch 2 existed, so this is not an OOM shape.

Two records can go stale inside an unbounded window, and they are the reason to run the
recovery line rather than to wait for someone to notice. A healthy deploy overwrites
`state/last_good`, so any deploy while the symlink is away promotes arm B. And every later
campaign's phase 0 asserts HEAD, tree, banner, and the boot gates, so the next agent to fire
a script stops at its identity gate and reports an unexpected lane. The unit is disabled at
container boot, so a host reboot leaves the stack down until the owner starts it, and that
start comes up on arm B with no log line saying so beyond the missing one.

One case the trap does not cover: if the mv back itself fails, the script stops with a
CRITICAL OWNER ACTION and issues no reboot, because a boot from a checkpoint whose artifact
is in an unknown state would come up on arm B and read healthy. The recovery line is the fix
there, and the handler prints it with both paths resolved and quoted. The same handler prints
it when the arm B boot fails its gates and when the live boot turns out not to be arm B. The
return boot failing its own gates is the one place the handler stops by design: the symlink
is back and asserted on disk, a boot was issued, and OPS-AGENT forbids running the same boot
twice blind, so the owner action names the deploy to fire by hand.

Recovery, one line, from a shell on the box, for a human whose script died before its trap:

```
M=$(sed -n 's/^[[:space:]]*\(export[[:space:]]\{1,\}\)\{0,1\}MODEL=//p' ~/stacks/qwen38-fn/env | tail -1 | tr -d "\"'"); ls -l "$M/mtp_draft_vocab_ids.pt" "$M/mtp_draft_vocab_ids.pt.0042-off"; mv "$M/mtp_draft_vocab_ids.pt.0042-off" "$M/mtp_draft_vocab_ids.pt" && /home/vllm/stacks/qwen38-fn/bin/qwen38-fn deploy e814cd0a26 --no-git --timeout 900
```

The `ls` prints both names first, so the human sees which one exists before anything moves.
If the shipped name is already in place, the `mv` fails, the `&&` stops, and no deploy fires.
In that case run only the deploy. Do not reach into `vocab/`, and do not copy the file, since
a copy would change the inode that the campaign record names.

Artifacts. Everything lands in `~/stacks/qwen38-fn/logs/0042-draft-head/` at the moment it
is produced: `STATUS.tsv` one line per phase, `RESULT.txt` the literal lines, `artifact.txt`
with its `baseline` copy, `boot-window-*.log` per boot, one `.log` and one `.json` per cell,
`gates.log`, `A-ref/` for the harvested arm A draws, `window-B.txt`, and the verdict block
appended last. A verdict that prints `NO-READ` prints it as a line, so a partial run reads as
partial and not as zero.

Patch 6 is coupled to the same file. Read in code, `VLLM_QWEN4EXP_DRAFT_W8A8` is applied at
mtp.py:560-562, inside the same `if os.path.exists` block that logs the claim at 563. Arm B
therefore disarms the int8 draft head whatever the environment says. Measured on the shipped
boot, zero `as W8A8 int8` lines appear, because the env var is off in the serve script, so
this campaign shows the coupling in code only. The consequence for the series is real: patch
2 and patch 6 share one switch, so a patch 6 arm can never be measured against the full head
by moving this one file, and any patch 6 boot must assert the claim line as its precondition.
The phase 0 gate and the return gate in this script both assert it.

What this campaign cannot settle. One draw per arm cannot resolve anything under 7 percent,
so a gain in the 8.3 percent predicted range will read as a number near the floor and will
need the redraw boot, which is 2 more reboots and 19 more minutes. It does not price the
proposal-coverage cost of the small head, which the holdout audit measured at 1.09 percent
miss on held-out text, concentrated at depth. It does not test a rebuilt, larger id list,
which is the other lever on the same code path. And it does not decide anything: the verdict
block prints both arms side by side with the divisions shown, and the README row, the table
row, and the artifact dependency stay the owner's calls.

Outcome, 2026-12-18. Run completed as designed: 17:21:52Z to 17:39:16Z, 2 reboots of 146 s
and 143 s, 11 STATUS lines rc 0, no owner action, the artifact back at inode 117965086 with
its recorded target and sha. Arm B proved by the absent claim line at mtp.py:563 (pid
39903), the shipped return boot proved by its presence (pid 45760).

The verdict block printed NO-READ on both deciding columns because of a defect in threshold
6, and not because of missing data. It keeps only rows with `tail_match_frac >= 1.0`, which
discards every n7 draw on this tree, arm A included, since none has exceeded 0.857. It also
dropped the arm B cold draw at 0.625 and the cert's 300201 outlier at 0.0.

Recomputed offline with the rule that reproduces the four published arm A figures: arm B's
n7 plateau is real, 96 ticks over 34.72 s at median rate 717.15, cycle 45.22 ms at 32.43
tok/cycle. Paired to the nearest arm A tok/cycle, 43.01 ms at 31.50 from n7-300401, arm B is
5.15 percent slower raw and 2.12 percent slower normalised, both under the 7 percent floor.
Cold reads 23.17 against 22.88 ms, 1.26 percent, void on an 11.6 percent tok/cycle gap.
Acceptance moved against the patch by 0.65 percent, 4.950 against 4.982 at n=3 each, and the
pool moved for it by 50,746 tokens. The about 9 percent claim is therefore NOT-MEASURED at
49,508 rows. Superseded the same day, 2026-12-18 18:31Z, by the same-salt n7 pair, which
reads the gain at 3.980 / 44.360 = 8.97 percent and 6.818 / 46.327 = 14.72 percent, pair
mean (8.97 + 14.72) / 2 = 11.84 percent, provisional to the 7.1 percent boot spread: see
`experiments/0042-draft-head-ab.md`, Same-salt follow-up. Superseded again on 2026-12-19 by the crossed A/B, cell set `0042-draft-head-x1`, which alternates the arms over four boots, two per arm, and reads the gain at (3.032 + 7.416 + 8.256 + 6.889) / 4 = 6.398 percent with interval +2.537 to +10.260 percent: see `experiments/0042-draft-head-ab.md`, Crossed confirmation. The pool reading also corrects item 8's expectation: the line was not flat, and
the shipped figure reproduced digit for digit on the return boot.

Two products beyond the verdict. The 253,480,960 bytes released with the small head over the
50,746 measured tokens calibrates KV space at 4,995 bytes per token, so the 238,948 token
and 4.45 percent estimate above is 203,787 tokens and 3.79 percent. Read 4,995 as a one-pair
calibration, and 4,260 as retired.

Follow-up: the same-salt n7 pair on arm B at salts 300551 and 301001 against the certified
arm A draws at those salts, 40.38 ms at 34.0 tok/cycle and 39.51 at 34.1. Same salt on a
fresh boot cancels the content lottery and forces matched tok/cycle, so it is the only
design that can place this gain on one side of the floor. 2 reboots, about 22 minutes at the
boot walls measured here. Record: `experiments/0042-draft-head-ab.md`, results.md
`Draft-head A/B 0042 (2026-12-18)`, evidence `/tmp/probe-1218/draft-head2/0042-draft-head/`.
Durable copies of the run directories cited in these notes are under
`benchmark/experiments/evidence-1218/`, which stays untracked. The
`/tmp/probe-1218/` paths are the origins.

ANSWERED, 2026-12-19. That follow-up ran the same evening as `0042-draft-head-ss1` and fixed
the sign, and the crossed confirmation `0042-draft-head-x1` of 2026-12-19 11:54:19Z to
13:01:30Z spent the two cost options that pair left open for breaking the boot aliasing:
8 cells and 3 reboots, about 75 minutes, versus 4 cells and 3 reboots, about 40 minutes. The
8-cell shape fired, both salts on two boots per arm over 4 reboots, and the boot term came
out measured at 2.178 percent on its own data rather than borrowed. The aliasing is broken,
so both options are closed and nothing further is owed on this item.


## Run order and tenancy

E2 and E3 must never overlap. One campaign script runs at a time, as the only
controller of the box. Fire it through `ssh-detached-run`, then wait for the
blocking return with zero agent turns in between, per OPS-AGENT rule 7. Every
reboot inside a campaign must complete and pass its assertions before the other
campaign is fired. Both scripts stop and start the same unit, so an overlap means
two deploys fighting over one lane and one bootmark that moves under the other's
cells.

Both scripts move box state, and they move different state:

- E2 (`0042-pp-partition.sh`) syncs `patchset/serve-4x-1m.sh` on the box from the
  reviewed repo copy, then installs
  `~/.config/systemd/user/qwen38-fn.service.d/0042-partition.conf` and runs
  `systemctl --user daemon-reload` twice, once on the way in and once on the way
  out.
- E3 (`0042-draft-head-ab.sh`) renames one symlink inside the model directory and
  touches no unit file at all.

What the phase-0 gates catch today:

- E2 stops on a leftover E2 run: on a fresh run its gate takes either reviewed
  serve-script sha, the box copy `82d9ff4fdf71...` or the reviewed repo copy
  `81cb90fdb4d4...`, and it pins the reviewed one once a `DONE-sync` marker exists. The
  restore target is the bytes the run found, recorded in `serve-sha.found`, so E2 also
  works on a lane where the owner has shipped the reviewed copy for real. It also
  refuses any drop-in directory that does not hold exactly its own conf file.
- E2 stops on a leftover E3 run: its gate now requires the
  `MTP drafter scores a 49508-token draft vocabulary` line in the current boot
  window, which an arm B boot does not print.
- E2 stops on a leftover E1 run through the same drop-in directory rule.
- E3 stops on a leftover E2 or E1 drop-in directory, because its gate refuses any
  present directory. It now refuses three more leftovers from that campaign: a unit
  whose `DropInPaths` is not empty, any of the four worker environments reading a
  partition other than `13,12,12,11`, and the staged serve copy
  `logs/0042-serve-4x-1m.sh.repo` still sitting on disk. Each one moves the geometry or
  the pool under E3, so E3 stops before any boot rather than measuring through it. E3's
  phase 0 also prints the resolved path of every binary the run needs, and stops when
  one is missing.

What no gate catches: E3 records the serve-script sha but does not gate it, so a
serve script left in the synced repo form passes its phase 0. The two forms export
the same default, so the lane still behaves as shipped and the boot gates still
hold, but the file on disk is not the file that pass reviewed. E3's phase 0 now prints
which of the two reviewed forms it sees, and E1 and E2 both accept either value, so the
sha difference is visible and no longer blocks a later fire. Run the check list
below between the two fires.

Read-only check list on the box before firing the next campaign:

```
ls -ld ~/.config/systemd/user/qwen38-fn.service.d 2>&1
systemctl --user show -p DropInPaths -p Environment qwen38-fn.service
sha256sum ~/stacks/qwen38-fn/patchset/serve-4x-1m.sh
sed -n '54p' ~/stacks/qwen38-fn/patchset/serve-4x-1m.sh
P=$(systemctl --user show --value -p MainPID qwen38-fn.service)
for k in $(cat /proc/$P/task/*/children); do for w in $(cat /proc/$k/task/*/children 2>/dev/null); do tr '\0' '\n' < /proc/$w/environ | grep -E '^VLLM_PP_LAYER_PARTITION='; done; done | sort | uniq -c
M=$(sed -n 's/^[[:space:]]*\(export[[:space:]]\{1,\}\)\{0,1\}MODEL=//p' ~/stacks/qwen38-fn/env | tail -1 | tr -d "\"'"); ls -l "$M"/mtp_draft_vocab_ids.pt*
N=$(grep -n 'startup.py:38].*version 0\.' ~/stacks/qwen38-fn/logs/current.log | tail -1 | cut -d: -f1)
tail -n +$N ~/stacks/qwen38-fn/logs/current.log | grep -c 'MTP drafter scores a 49508'
tail -n +$N ~/stacks/qwen38-fn/logs/current.log | grep -m1 'GPU KV cache size'
cat ~/stacks/qwen38-fn/state/last_good
ls -l ~/stacks/qwen38-fn/logs/0042-*/ABORTED.txt ~/stacks/qwen38-fn/logs/0042-*/DONE-* 2>/dev/null
```

Expected reading on a clean shipped lane: the drop-in directory line says `No such
file or directory`, `DropInPaths=` and `Environment=` are both empty, the serve
sha is `82d9ff4fdf71...` (or `81cb90fdb4d4...` once the owner ships the reviewed
repo copy for real), line 54 is the partition export in one of those two reviewed
forms, four worker lines read `13,12,12,11`, the model directory holds the symlink
and no `.0042-off` sibling, the claim-line count is 1, the pool is 5,373,134,
`state/last_good` names `e814cd0a26...`, and no `ABORTED.txt` sits next to a
`DONE-boot-candidate` or `DONE-dropin` marker without a `DONE-restore`.

A `DONE-*` set that stops before `DONE-restore` means that campaign died with box
state in place. Do not fire the other one. Re-fire the same script so its own
cleanup path runs, or follow the OWNER ACTION lines in its `RESULT.txt`.

Salt tenancy. E2 spends base 303101, whose 100-fill draw seeds up to 303201, and reserves 303301 for a redraw on a fresh boot. The next campaign starts its first base above 303310. E1 keeps 301101, 301201, 301401 and 301501, and E3 keeps 302101 and 302201.

Two records this section supersedes, and one budget change. The paragraph "Toggle
and its cost" under E2, and the "E2 cannot use a drop-in" bullet under
"Environment change mechanism", describe the design before the owner approved
making line 54 respect a preset. E2 now uses a drop-in for the candidate and a
one-time serve-script sync for the mechanism, and it restores both at the end.
E2's cost is still 2 reboots, and its minutes move from 21 to about 25 because of
the sync step and its assertions.
