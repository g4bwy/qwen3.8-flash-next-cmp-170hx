# Qwen3.8-Flash-Next-FP8 (official checkpoint) on 4x CMP170HX / PP=4 / MTP-4

No bullshit slop-wall-of-text (almost... EDIT: well, so much for brevity, QFN likes verbose talk), no docker, no opaque scripts, no nonsense.
The thing's basically debugging and optimizing itself, so expect some slop, but trying to avoid it as much as possible.

## Shipped result

The shipped-lane numbers are in [Throughput](#throughput). The shipped configuration uses a 9728 chunk budget. A cold 1M prefill took 60.90 s TTFT. The wall-divisor rate was 12,330 tok/s. Sustained single-stream decode at MTP-4 on fp8 KV was 225.3 tok/s. The certification date was 2026-12-18. The 60.90 s result is the fastest cold 1M prefill measured on this box.

## Hardware and patch set

### Hardware

The box has 4x NVIDIA CMP 170HX cards (GA100, unlocked to 64 GB and 74 SM). It has one NUMA node. The PLE n-gram table is pinned in host RAM. The upstream `disk_offload` option can serve it from the checkpoint files. The series' own file-gather pair was retired for it on 2026-11-02. See `results.md`. Every number here is at a 200 W per-card cap.

### PCIe and transport

PCIe is the limit. The cards use Gen2. GPU1 is at x16. GPU0/2/3 uses x4. `nvidia-smi topo -m` puts every pair at NODE distance. A ring is only as wide as its narrowest card. Budget about 2 GB/s between any two GPUs, not 8. `NCCL` needs `NCCL_P2P_LEVEL=SYS` to use peer DMA here at all. The PP transport probe attempts copy engines first. It declines here because the GPUs are not all directly connected. The boot logs `PP transport: NCCL`.

### Checkpoint and depth

The checkpoint is [`Qwen/Qwen3.8-Flash-Next-FP8`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next-FP8) (official FP8). The serve script pulls this tag by default. Override it with `MODEL=/local/path`.

MTP-4 is the shipped depth. `checkpoint/` builds an int8 weight-only (W8A16) variant. It is a separate checkpoint selected with `MODEL=`. It is not the quick option any more. Against the shipped runtime int8 dense arm on 2026-10-24, it is 2.7 % slower per step. The step times are 23.40 ms against 22.79 ms. It pays 10 % of TTFT and 7.7 % of prefill rate. It buys 4.3 % more KV pool that the five-resident cell showed does not convert. The old +6 % and +20 % pair mixed depth with quantization. At the same depth, the 2026-10-12 edge was +2 to +6 %.

### Base and patches

The base commit is `254f5daec0b76f223d4e2af103099841103c4380` on `vllm-project/vllm` main, dated 2026-12-17. It is the newest main with a published cu132 wheel, `0.36.0rc1.dev322+g254f5daec`.

There are 9 patches, all from this series. The ninth is the mamba checkpoint-grid block pin (`VLLM_MAMBA_CHECKPOINT_BLOCK_PIN=1`, default via serve). It declines #65186's 64-token GDN grid so the scheduler LCM stays 3232 and grown turns resume fine-grained.

The adopted rope fix was retired from this series. #58094 merged upstream on 2026-11-09 (`083fbac021`) with companion #63432. The base contains both. Old patches 3-9 were renumbered 2-8.

#59958 merged upstream a native `disk_offload` PLE file-serving option. It replaces this series' former patches 7-8 (host_file_gather port + mmap backend). The mmap row-read speedup can be moved to that option if the file path is ever revived.

After applying the patches, `git rev-parse HEAD^{tree}` must print `286b4172a7afe016e34016b4c63a45f29b679549`. If it does not, you applied a different patch set or applied it to a different base.

### Dependency floor

The base pins `humming-kernels[cu13]` to 0.1.21.post1. The floor is 0.1.20. Version 0.1.12 fails the `vllm/utils/humming.py` imports. The editable precompiled install upgrades it with the wheel. On fender, run `pip show humming-kernels`.

### Upstream changes

The series' first three patches (drafter last-rank branch, PP+PLE ban lift, per-stage KV planning) merged upstream as #60234 on 2026-10-27. The base now boots PP+MTP+PLE on this checkpoint unpatched. Patch 1 keeps the contract tests that #60234 did not carry. What remains here is the performance and serving layer.

## Apply

```bash
git clone https://github.com/vllm-project/vllm
cd vllm
git checkout 254f5daec0b76f223d4e2af103099841103c4380
git am --keep-non-patch /path/to/patchset-qwen38-pp/patches/00*.patch
git rev-parse 'HEAD^{tree}'   # 286b4172a7afe016e34016b4c63a45f29b679549
```

To redo the patch application after editing a patch, run `git am --abort` or `git reset --hard
254f5daec0b76f223d4e2af103099841103c4380`. Then run the `git am` command again.

## Build

Python 3.12 and `uv` on PATH ([install](https://docs.astral.sh/uv/)).

```bash
uv venv --python 3.12
source .venv/bin/activate
VLLM_USE_PRECOMPILED=1 \
VLLM_PRECOMPILED_WHEEL_COMMIT=254f5daec0b76f223d4e2af103099841103c4380 \
VLLM_PRECOMPILED_WHEEL_VARIANT=cu132 \
  uv pip install -e . --torch-backend=auto
```

The patches use pure Python. You do not need a rebuild when you apply an updated series to the same base. You need a rebuild for a new base because the wheel is pinned to a commit. That commit must satisfy two rules.

### Rule 1: Published wheel

The base must have a published wheel. The install fetches `https://wheels.vllm.ai/<sha>/cu132/vllm/metadata.json` and stops on 404. Wheel CI lags main by hours. Walk down from the tip and take the newest commit that answers 200. The wheel for this base is `0.36.0rc1.dev322+g254f5daec`, cp311-abi3, x86_64 and aarch64. Match the `+g<sha>` tail to your base. Ignore the leading number, which only tracks upstream packaging. Commits before 2026-11-10 have only cu130. Later commits have only cu132. There is no root-variant fallback. The variant segment must match the era. In wheel file URLs, encode the + as %2B.

Since 2026-11-10 (upstream `3996083d37`, #55387), the default CUDA variant moved cu130 -> cu132. Per-commit wheels from that day onward publish only `{variant}/` paths for cu132. The `nightly/cu130` wheel is FROZEN at `dev156` forever. `setup.py` has no root-variant fallback. Set `VLLM_PRECOMPILED_WHEEL_VARIANT` explicitly. In wheel file URLs, encode the + as %2B.

### Rule 2: Commit

Pass that 40-hex sha in `VLLM_PRECOMPILED_WHEEL_COMMIT`. Without it, a detached checkout falls back to the moving `nightly` alias. The compiled code comes from a commit that you did not choose.

The boot banner proves neither rule because the install writes `vllm/_version.py` from your local tree. To see which wheel supplied the `.so` files, read the install line `Using precompiled wheel commit <sha> with variant cu132`. You can also look in the cache:

```bash
find ~/.cache/uv -name "vllm-*.whl" 2>/dev/null | head -3
```

Make sure that the tree that vLLM actually imports is your checkout:

```bash
python -c "import vllm; print(vllm.__file__)"   # must be your checkout, not a stale install
```

## Run

Run the shipped configuration with one service script:

```bash
./serve-4x-1m.sh       # MODEL=/local/path overrides the checkpoint tag
```

The script uses 4x cards with `PP=4` and partition `13,12,12,11`. It sets a 1,000,000 context at static YaRN 4.0 and MTP-4 draft depth. The KV pool is 5,373,134 on fp8 KV. This equals 5.37x one full request and holds five full 1M residents. `VLLM_USE_RUST_FRONTEND` is unset and resolves to `auto`. The Rust server (`vllm-rs`) serves production. The tool battery passed 18/18 twice on `qwen3_xml`. Prefix the script with `PROF=1` to arm the capped torch profiler for step-anatomy runs (`benchmark/phase_probe.py`).

Retired configurations are in [archive/](archive/README.md): the 3-card set, the 262k and 512k lanes, and the rejected TP=4+EP trial. Each has its tables.

### Script settings

- MTP-4 spec decode is on. The PLE n-gram table is pinned in host RAM. The upstream option `--engram-config '{"cpu_offload": true, "disk_offload": true}'` (#59958) serves the table from files. The series' own gather pair was retired for this option on 2026-11-02.
- Prefix caching uses `--enable-prefix-caching`. The old `--mamba-cache-mode align` is dropped. It was removed upstream on 11-23. The script sets `--prefix-cache-retention-interval 0` and `--prefix-match-unit 16`. The match unit was re-anchored on 11-19 for the 6464 grid. Patch 9's pin restores 3232 from 11-20. The scheduler block is the LCM of the KV-group kernel block sizes. With the pin armed (default), the scheduler block is 3232. Without it, #65186's grid LCMs it to 6464. The grid is 6464 since base `db8e4658ed` and was 3232 on earlier bases. The 6464 comes from the GDN prefill checkpoint grid that #65186 (`29c6cfc457`) gave the Triton GDN path. In align mode with the block size pinned, that grid is LCM'd with the mamba page floor (3232). The pin declines it. It is not the `2440ffc387` backend-preference negotiation. That phase does not run when `--block-size` is set. The pin now sets the decode resume rounding and the prefill checkpoint candidate. It no longer decides whether a retention interval is legal. `a5777563e9` (#72081) deleted the periodic retention tier and bans a positive interval for Mamba and hybrid-Mamba models. `12928` cannot boot at this base, so the serve script sets `0`, which is the CLI default. The match unit drops the hit floor from 1,600 to 32 tokens. See [Prefix caching](#prefix-caching).
- `NCCL` IB is off because this is a single node with no fabric. `NCCL` P2P stays off. Peer DMA cost 2 to 3% of prefill with decode unchanged, so the shipped path is host-staged.
- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` stops allocator-OOM retries. vLLM forbids it only with KV connectors, and this series runs none.
- `VLLM_SAFETENSORS_DROP_CACHE=1` (patch 3) makes consumed shards leave the page cache. This keeps the 173 GiB boot read from evicting reusable cache.
- The `W8A8` arms (patches 6-8) are OFF by default since 2026-10-26. Elevated tool-call errors on live agent traffic prompted a rollback of draft, dense, gather-PLE, and MIN_M together. On 2026-10-30, the lane moved from the Rust frontend to the Python one, and the errors stopped. The working conclusion pointed to the Rust frontend's tool/structured-output path. The per-lever bisect was dropped. The 2026-12-18 cert ran the Rust frontend and read the battery 18/18 twice, which does not support that conclusion. The arms stay off as posture, not as suspects. When on, the startup proof lines are `Dense bf16 linears scored as W8A8 int8 via CUTLASS ... of 151 layers` and `MTP draft head scores as W8A8 int8 via CUTLASS`. Absence of the first line is how a safe boot announces itself.
- `IKD=fp8` (the lab QSA index-cache A/B, `--attention-config '{"indexer_kv_dtype":"fp8"}'`) needs SM89 or newer at this base. Commit `c1c04896c1` (#71748) rejects it below that, and these cards are SM80. The shipped path leaves `IKD` unset and resolves bf16, which is unaffected.

### Startup test 1: YaRN boot messages

At this base, `Using max model len` prints twice: `1000000` for the target and `262144` for the `Qwen4ExpMTP` draft configuration. Both the shipped YaRN boot and an unscaled RoPE boot print that pair. A smaller second number does not mean that the rope fix is missing. The drafter must still end up inside the target window. When the draft value is below it, `vllm/config/speculative.py` prints `Overriding draft model max_position_embeddings from 262144 to the target model's max_model_len (1000000); the draft shares the target's positional space.` An unscaled RoPE boot prints that line. The shipped YaRN boot prints no override line at all. Identify that boot by its hf_overrides echo of `rope_type` yarn with `factor` 4.0 and `original_max_position_embeddings` 262144. Acceptance decaying with depth is what a missing rope fix looks like. The accept window at depth catches it.

### Startup test 2: Maximum concurrency

The log prints `Maximum concurrency for <N> tokens per request: X.XXx`. Below 1.0, the box cannot serve its own context length. In that case, lower `--max-model-len`.

### Draft vocabulary head (patch 2)

Patch 2 makes the MTP drafter score a 49,508-row head instead of the 248k-row `lm_head` per draft step. On tree `286b4172a7`, the truncation buys about 6 percent of decode step time. The crossed A/B alternated arms over four boots, two per arm, at two salts (`results.md`, draft-head A/B 0042).

The full head is slower per decode cycle by (3.032 + 7.416 + 8.256 + 6.889) / 4 = 6.398 percent. The half-width is 2 x (2.178 / 1.128) = 3.862, an interval of 2.537 to 10.260 percent. The gain reaches 10.3 percent at its top end.

The single-boot pair that read (8.97 + 14.72) / 2 = 11.84 percent was too high because arm and boot were aliased. The arm A constant was 40.380 ms from boot 14347. It is (43.555 - 40.380) / 43.555 = 7.29 percent below this run's own two arm A boots at that salt.

Byte weight gives a floor of 4,071,669,760 / 1,330e9 = 3.061 ms per step. That is 3.061 / 42.744 = 7.16 percent of the arm A cycle mean. The measured mean gap is (1.324 + 3.077 + 3.586 + 2.919) / 4 = 2.727 ms. The extra head traffic does not cost its full byte weight. A byte-model estimate of a draft-step saving is an upper bound on this box.

Cycle ms on this base is derived from the median rate, so the cadence column and the throughput column are one measurement. Acceptance costs 0.65 percent, (4.982 - 4.950) / 4.950, from the accept-window cell, the only cell that measures acceptance. The head also costs 50,746 pool tokens, which prices KV at 253,480,960 / 50,746 = 4,995 bytes per KV token.

The patch keeps the full head in memory as well. Mixed prefill+decode windows (a stream joining or growing while others decode) draft with it, because that is where the small head loses acceptance. Greedy short-tail 4-stream cells read 3.7-4.3 at depth 4 with the fixed gate, versus 2.9 with the small head everywhere. Uniform decode rounds replay the graphed small head and retain the gain. Sampled corpus traffic shows no measurable effect either way.

Artifact commands and the measured story are in [checkpoint/README.md](checkpoint/README.md). The head engages only when the checkpoint directory carries the artifacts. The startup proof line is `MTP drafter scores a 49508-token draft vocabulary`.

## Prefix caching

This model mixes linear and full attention, so vLLM runs the Mamba cache in `align` mode. A later request resumes from a retained state snapshot. Two independent knobs control reuse. `--prefix-cache-retention-interval` decides which state snapshots are stored. `--prefix-match-unit` sets the token boundaries a hit can land on. Both defaults suit other models, not this one.

### Retention

At this base, the interval takes `0` or `None` for this model and nothing else. Commit `a5777563e9` (#72081) deleted the periodic tier that stored a snapshot every N tokens. It also bans a positive interval for Mamba and hybrid-Mamba models, so the 12,928 that this lane shipped raises at boot. `0` is the CLI default and what serve sets now. It keeps the semantic checkpoints, the replay boundary and the cross-request shared-prefix junction. It also keeps the latest decode resume state. `None` means dense per-block caching, which the validator accepts and the CLI cannot express. Reuse under `0` was measured on this lane on 2026-12-09 and equals 12,928 (`results.md`, Prefix reuse A/B). If the grown-turn numbers regress, the fallback is to revert `a5777563e9`, which spans 12 files.

The grid below ran on 16,000 with the MTP-3 block of 1,600, before the match unit existed. It sent a 120,000-token prompt and then the same prompt plus two characters on the 4-card 1M lane:

| interval | send | cached | recomputed | wall |
|---|---|---|---:|---:|
| 0 (vLLM default) | 120,000 first | 0 | 120,000 | 10.40 s |
| 0 (vLLM default) | 120,001, plus two chars | 57,600 | 62,401 | 6.28 s |
| 16,000 | 120,000 first | 32,000 | 88,000 | 7.64 s |
| 16,000 | 120,000 again | 96,000 | 24,000 | 2.57 s |
| 16,000 | 120,001, plus two chars | 112,000 | 8,001 | 1.24 s |

### Match unit

The default is the GCD of the cacheable KV group block sizes, 1,600 tokens here, so no hit landed finer than 1,600. That made prompts under 1,600 dead and left one-shot reuse shallower than the retention grid predicted. The number came from the fork `wtdcode/vllm-backport`, which calls the flag effectively mandatory. `--prefix-match-unit 16` drops the floor to 32 tokens with the MTP block drop. 16 divides the block sizes, and 64 is rejected. The same lane and probe lengths were used after the flag:

| send | cached | recomputed | hit |
|---|---:|---:|---:|
| 9,990 first, cold cache | 0 | 9,990 | 0% |
| 9,990 identical prompt again | 9,968 | 22 | 99.8% |
| 9,991 plus two chars | 9,968 | 23 | 99.8% |
| 22,500 identical prompt again | 22,480 | 20 | 99.9% |
| 22,501 plus two chars | 22,480 | 21 | 99.9% |

- Repeats and appends now hit at 99.8-99.9% at any length above the floor. This includes lengths below one retention interval. The pool line is untouched because granularity changes hashing, not allocation. Decode was unchanged in that grid: single stream 165.6-165.8 tok/s.
- A grown turn resumes from the previous turn's end junction while that snapshot survives pool pressure. With these probes, three of four grown turns recompute one scheduler block. That is about 2,900 tokens or 0.21 s at the lane's prefill rate. One of four recomputes 13 tokens. This holds at retention 12928 on the older base and at retention 0 on the newer base.
- The fork also pairs the flag with dense per-block retention for its LMCache tier. That pairing is unmeasured here, and the flag works without it.
- Chunk size is still not the reuse lever. `--max-num-batched-tokens 9600` moved no reuse number and costs about 5% of the pool. That verdict stands. For prefill, the same knob is the largest lever found on this box. See [Throughput](#throughput). One-byte KV doubles the attention group block from 1616 to 3232 tokens. At the default 2048 budget, chunk ends stop landing on that block. A budget of 9728 yields 9696-row chunks. These chunks are aligned for every dtype. This budget takes 27% off cold 1M TTFT on fp8. The cert battery (concurrency, preemption replay at fatter chunks) ran on the 2026-12-09 cert. The serve script sets that budget.
- The flag `enable_mamba_shared_prefix_checkpoint` stays off and unmeasured. It now satisfies its stated prefix-unit precondition.

Measure reuse with `./benchmark/prefix_cache_probe.py --lengths 64000`. That counts tokens, so it cannot say whether the resumed state is right. `benchmark/prefix_state_check.py` does. It hides two hex needles, one in the first block and one at half depth, then compares cold, warm and grown answers. A second phase runs several sessions at once. All lanes passed, and the 4-card 1M lane passed again with the match unit set. Warm 20k rows recomputed 17-18 tokens with both needles intact. A 4-session round fell from 82,978 recomputed tokens cold to 1,682 warm, with zero cross-session leakage.

## Measured on this box

The cards are CMP 170HX (GA100). They run unlocked with the [amoghmunikote/cmpunlocker](https://github.com/amoghmunikote/cmpunlocker) module. The module restores SM compute, the 64 GB HBM2e geometry, PCIe Gen 2 speed and BAR1. On the current unlock revision, each card exposes the full GA100 die and 74 SMs. An earlier revision left 4 masked. The 70-SM tables stay marked where they still stand.

The link is x4 here, about 2 GB/s per card in each direction. Nothing else is tuned. Each card is capped at 200 W.

Full tables, methodology and reproduce commands are in [benchmark/results.md](benchmark/results.md).

Numbers use repetition-task prompts at decode 1024 because a short window measures drafter warmup rather than steady decode. Those single-stream figures are the drafter-ceiling task. The battery also measures greedy and sampled rates over real corpus content, quoted in `results.md`. The two tasks are not interchangeable.

### Pool and weights at boot

| lane | context | KV pool | headroom |
|---|---|---:|---:|
| 4 cards, official FP8, MTP-4 | 1M YaRN 4.0 | 4,961,194 | 4.96x |
| 4 cards, official FP8, MTP-4, chunk budget 9728 | 1M YaRN 4.0 | 4,901,492 | 4.90x |
| 4 cards, W8A16 dense, MTP-4, bf16 KV, 2026-10-12 | 1M YaRN 4.0 | 2,594,720 | 2.59x |

The two rows differ in cache dtype as well as checkpoint. The official row is the fp8-KV boot. The lane row predates that default. The same lane on fp8 KV pools 5,176,119 (2026-10-24). The fatter chunk budget trims about 5% of the pool through scheduler reservation, not KV bytes.

Capacity arithmetic prices KV space at 4,995 bytes per token, measured by the draft-head A/B (0042). Removing a 253,480,960-byte draft head returned 50,746 pool tokens. The 4,260 bytes per token used in the 0042 followups plan came from one rank's `Available KV cache memory` display under an assumed rank identity. It over-predicts a token gain by 14.72 percent. Its 238,948-token reading of the full-head difference is therefore 203,787 tokens.

Per-rank weight and KV columns, and the retired 3-card / 262k / 524k rows, are in [archive/README.md](archive/README.md). The YaRN cos/sin cache (`4 x 262144 x factor` fp32 rows) is allocated before profiling and comes out of the KV pool. Each YaRN step adds 0.25 GiB per rank of weights.

### Throughput

Rates are tok/s unless the cell shows a duration. Every row uses 74 SMs, partition `13,12,12,11`, draft-vocab head, decode 1024 and repetition-task prompts.

Prefill has two divisors. They differ by about 6% on the same cell. Plain numbers are cold prompt tokens divided by TTFT. The `†` mark identifies rows recorded from `bench.py` `in tok/s`. That divisor uses the whole cell wall instead. Decode is the pinned-salt sustained peak unless the cell says win avg. Win avg runs about 5% low, so the two are not interchangeable. Make sure that you inspect the divisor before you compare any two rows.

| lane | TTFT, full window | prefill | 1 stream | 4 streams, full fill |
|---|---|---:|---:|---|
| = SHIP live since 2026-12-18 in container `qwen38-fn` at http://10.0.3.245:8000. It booted after a forced wheel reinstall. The failed restore install of the same morning left the served tree mixed. dev331+ge814cd0a2 certified. Base 254f5daec0 (+783, 9 patches, patch 2 the only range-diff delta, tip e814cd0a26, tree 286b4172a7). Block pin armed. Rust frontend (`VLLM_USE_RUST_FRONTEND` unset, resolving to auto). 9728. Retention 0. Match unit 16. PLE is pinned. Int8 hop. MTP-4. Estimator plus util 0.9453. Extensible OFF. GDN prefill on FlashInfer with head_k_dim 128. Draft vocabulary is 49,508 rows. PP transport is NCCL with copy engines declining because the GPUs are not all directly connected. | 60.90 s cold median of 3 (300101, 300201, 300301), same-salt repeat 60.78 s | 12,330 tok/s median (wall divisor) †, 8.0 to 8.1 % above the dev585 controls | sust median 225.3, acc win 4.97-5.00 over the four usable draws, window MEAN 4.950 n=3 against record 4.995 and floor 4.90, battery 18/18 x2 on qwen3_xml, needles 9/9 with grown recompute 14 and 2902 | n7 fresh-salt pair 300551 and 301001. Plateau cycle 40.38 and 39.51 ms at 34.0 and 34.1 tok/cycle against the control median 44.0 ms. Cadence is about 7-9 % faster once cycle ms is normalized to tokens per cycle. Raw cadence is 8.2 and 10.2 %. Sust 892.1 and 905.7, in-rate 14,473.6 and 14,511.4, TTFT 239.5 and 244.8. Those three columns report only. Pool 5,373,134 (5.37x, five 1M residents), groups (3232, 3232, 3232, 3232, 8, 3232), lcm block sizes 3232. Per-position survival 0.865, 0.766, 0.628, 0.550. The cert's cold acc-win REGRESSION line is void. Its 3.33 draw read 4.97 on a same-salt repeat. Not covered: G7 flip and KL floors, mid-prompt divergence, long-decode session shape. |

- The sustained figure is a 1.5 s peak that typically lands in the wind-down of the run. Compare grids on wall or out tok/s. Full grids, repeat runs and the salt law are in [benchmark/results.md](benchmark/results.md).
- Cold TTFT stepped down with successive bases at the same 9728 configuration. The readings were 62.6-62.9 s (2026-10-26, base `4bceda5dbf`), 66.0-66.3 s (2026-10-27, `5c1eb11cb3`), and 69.2-69.5 s (2026-10-30 on, `8084f0624d` and `28dd9c36b5`). Repeated cells were run at every step. The two later bases moved it the other way: 66.5-66.6 s (2026-12-09, `70d00f8b31`) and 60.90 s (2026-12-18, `254f5daec0`). Chunk budget, util, estimator mode and the tie/arms envs were each probed and returned. The drift tracks the base. This was not chased. The result is recorded so the next reader does not re-derive it.
- The fp8 pair that read as the lane's central trade (about 10% of cold prefill for 1.92x pool) was mostly self-inflicted scheduling. A one-byte KV cache halves bytes per token. The hybrid page planner then doubles the attention group block from 1616 to 3232 tokens. Every boot log prints this as `kv cache group sizes`. Mamba align mode floors prefill chunks to that block. At the default 2048-token budget, the one-byte arms end up chunking against their own alignment. Give all dtypes a budget where chunk ends are common multiples of both blocks. `9728` yields 9696 rows and inverts the ranking: fp8 62.7 s, bf16 64.0 s. fp8 is 1.3 s faster than the wide dtype with a 1.92x pool. Decode and acceptance do not move across any of it. Sustained decode is 209-219 and acceptance is 4.82-4.89 everywhere. Raw per-cell dumps stay local. The numbers above are the record.
- The int8 per-token-head KV branch (`lab/qsa-int8-kv`, exported as `experiments/0016`) is not a shipped patch. It exists mainly for what it taught. Its first boot ran prefill at 135 s. The cell layout, K256 + 4-byte scale + V256 + 4-byte scale = 520 bytes, left a head stride indivisible by 16. Triton dropped the stride specialization, and the sparse read lost vectorized loads. That was 4.9x at the lane's grid. A 16-byte scale slot (cell 544) fixed it. The lane then measured 65.6 s at 9728, 2.9 s behind fp8, and stays in the lab. Open lead: acceptance dips hit 2 of 3 deep-fill cells on both int8 boots and zero of nine bf16/fp8 cells at the same budget.
- The 12.4k row is not a target that was lost. It was a one-variable bf16 trial booted on 2026-10-16 and superseded the same day. bf16 on the current tree measures 12.9k, higher still, because patches 6 to 8 moved prefill-bound cells. The int8 pair changes prefill only. Decode stays on the bf16 kernels because the int8 branch needs `M>=512` and captured batches are at most 80.
- The earlier rows carry no date or base. Read them as history. Five upstream bases passed under this lane from 2026-10-13 onward. Each rebase cert found roughly 1% of cold drift.
- Since 2026-10-22, the battery adds a four-resident deep-plateau cell, an 8192-decode batch cell, and an oversubscription cell (`results.md`, Protocol battery v2). The 100/4 wall cells are mostly serialized prefill, so they never measured all-resident decode.
- Single-stream decode at MTP-4 sits at this checkpoint's roofline on this silicon. The step anatomy (`results.md`, 2026-10-13) puts 66% of step time in GEMM traffic at the measured 580-790 GB/s solo band. The rest goes to per-layer state machinery and glue. The visible NCCL time is structural PP bubble that only concurrency reclaims. The remaining options are batch residency, fewer bytes, or a different checkpoint. Five full streams fit at 1M on the shipped pool of 5,373,134 = 5.37x.
- MTP acceptance has a window MEAN of 4.950 at MTP-4 on pinned salt. The floor is 4.90. MTP-3 reads 3.7-4.0. Acceptance is stable to full 1M depth. Acceptance decaying with depth is the symptom to watch. This base's boot log does not distinguish it, so the accept window at depth decides. Cell-to-cell scatter on rotating prompts is the content lottery at depth 4+. Pin `--salt` for comparisons and rotate it for ranges.
- Oversubscription never preempted in any grid. The scheduler gates admission and extra streams queue. Preemptions stayed 0 in every concurrency cell.

#### History

Older experiment and ship rows. Full history and raw data are in [benchmark/results.md](benchmark/results.md).

| lane | TTFT, full window | prefill | 1 stream | 4 streams, full fill |
|---|---|---:|---:|---|
| 4 cards, 1M, MTP-3 | 91.9 s | 10.4k † | 181-184 | 325, 2-3 of 4 |
| 4 cards, 1M, official, MTP-4 | 90.6 s | 10.4k † | 205-215 (median 212) | wall 386 s at 100/4, 2-3 of 4 resident |
| 4 cards, 1M, W8A16 lane, MTP-4, bf16 KV, 2026-10-12 | no source for 93.5 s | 10.1k † | 216-226, two different fills, not a salt band | 400 s wall at 100/4, the official tree beat it at 386 s |
| + int8 handoff (patch 5), bf16 KV, trial boot 2026-10-16, never shipped | 79.9 s | 12.4k | no decode measured on this boot | wall 346 s at 100/4, pool 2.65M holds 2-3 of 4 |
| + int8 handoff + fp8 KV | 92.9-93.9 s | 10.1k, divisor unrecorded | no rate recorded | wall 356.5-356.8 s at 100/4, 4/4 resident, pool 5.08M |
| + int8 heads & dense (patches 6+7) | 85.2-85.6 s | 11.6k | 186-189, no source in results.md | wall 333.7-338.8 s at 100/4, 4/4 resident, pool 4.96M |
| arms-on posture (patches 7-8), fp8 KV, 2026-10-25, salts 130100-130300 | 85.4-85.5 s | 11.6k | 209-212, win avg 198-199 | 333.7-338.8 s not re-run on this boot |
| 9728 cert battery (dev65: base 5c1eb11cb3, 11 patches, estimator, util 0.9453, Rust frontend), 2026-10-27 | 66.0-66.3 s | 15.0k | win avg 191-195, sust 202-204 | wall 299.3-306.3 s at 100/4, 4/4 resident, pool 5.29M. Tool-call battery 27/27. |
| dev319 boot (base 8084f0624d, 11 patches, Python frontend, same estimator configuration), 2026-10-30, single clean cold cell | 69.2 s | 14.3k | sust 204.3 | not run |
| same tree, `--kv-cache-dtype auto`, same salts, reference only | 76.3-76.4 s | 12.9k | 212-215, win avg 198-205 | not run, pool 2.58M caps it at 2-3 of 4 |
| fp8 KV, `--max-num-batched-tokens 9728`, same build, same salts, 2026-10-26 | 62.6-62.9 s | 15.8k | 209-212, win avg 199-201 | not run |
| same budget, `--kv-cache-dtype auto`, same salts | 63.9-64.1 s | 15.4k | 212-219, win avg 204-207 | not run |
| SHIP 2026-11-29 to 2026-12-03. Container re-cert on 2026-12-02 after the launcher lost and regained the appended 9728 flag. dev354+g1f79da8d6 certified with container build ef61e14032 on the same tree. Base 1687c2e0aa. 9 patches. Block pin armed with patch 9 through `VLLM_MAMBA_CHECKPOINT_BLOCK_PIN=1` via serve. BLOCKPIN=0 opts out. Python frontend. Chunk budget 9728. Retention 12928 on the 3232 scheduler grid. 12928 is legal on both grids. With the pin, the block is 3232. Without it, #65186's GDN prefill checkpoint grid LCMs the mamba page floor to 6464 in align mode with `--block-size` pinned. This is not the `2440ffc387` block-preference negotiation, which never runs with `--block-size`. PLE is pinned. Arms are off. Estimator plus util 0.9453. Extensible is OFF. VMM mapping cost ~10% decode. Lattice is default-on. | 66.9 s (fastest logged), 3 cold cells | 13.7k cold, 14.7-14.8k n7 in-rate (lane best, new anchor) | Cold sust median 208.1 (205-211, 211.2 single-draw best), acc 4.80, MATCH 100 x3 | n7 @660k. Sust median ~815 (band 737-880, judge on >=2 draws). TTFT 261.6. Match 95. In-rate 14.8k lane best. Pool 5,340,298 (5.34x, five 1M residents). Window 4.998 hardened-tool first run, race not recurring. Container re-cert 2026-12-02: cold 13,611 / 67.5 s / sust 207. Window 4.986. N7 sust 873+847 in band. Pool 5,340,298. The container re-cert followed the launcher losing and regaining the appended 9728 flag. |
| same budget, lab int8 per-token-head KV, same salts | 65.5-65.8 s | 15.1k | 212 sust in clean cells, see dips note | not run |
| SHIP 2026-12-03 to 2026-12-09 in container `qwen38-fn` at http://10.0.3.245:8000. Self-restart and auto-rollback were proven the same night. dev95+gbb199515d certified. Base 631cab71e6 (+215, zero-conflict 9-patch apply, tip bb199515da, tree c76a5004b9). Block pin armed. Python frontend. 9728. Retention 12928 on the 3232 grid. Groups literal were tested under #65510/#70838 again. The new wording is `kv cache group sizes (...)` with no colon. PLE is pinned. Int8 hop. MTP-4. Estimator plus util 0.9453. Extensible OFF. | 66.9 s | 13,725 cold, 14,910/16,926 n7 in-rate (band widened 14.7-16.9k) | sust 207, acc 4.90, MATCH 100, bg 0 | n7 sust 921+905 median 913 = NEW BAND 880-935. Window 4.941 (4.978/4.946/4.899, QSA 94e09ea83c/44693d5111 shaved tau ~0.05, WATCH next cycle). Pool 5,340,298. Grown 13-14 tok recompute, healthy. |
| SHIP 2026-12-09 to 2026-12-18 in container `qwen38-fn` at http://10.0.3.245:8000. dev585+g903fcbead certified. Base 70d00f8b31 (+490, 9 patches, three import-context conflicts resolved, one forced call `torch.accelerator.current_device_index()`, tip 903fcbeada, tree 09433612f0). Block pin armed. Python frontend. 9728. Retention 0. Upstream `a5777563e9` bans a positive interval for Mamba. Prefix reuse measured equal to 12928 on the same day. Match unit 16. PLE is pinned. Int8 hop. MTP-4. Estimator plus util 0.9453. Extensible OFF. PP transport is NCCL with copy engines declining because the GPUs are not all directly connected. | 66.5-66.6 s cold, 3 valid draws (180911, 180912 and fresh 181301) | 11,406-11,422 tok/s (wall divisor) †, about 1.7 % above the 631cab controls | sust 215-217, acc win 4.92-4.96, MATCH 100, bg 0, window MEAN 4.995 n=3, battery 18/18 x2, needles 9/9 | n7 807-865 sust, in-rate 13,329-13,477, TTFT 261.6-261.8, match 86-100. Derived cycle 43.5 ms against the certified control median 44.0 ms at matched tokens per cycle, so unchanged. Pool 5,107,462 (5.11x, five 1M residents, -4.4 % against the dev95 reading of 5,340,298, identical on two boots). One cold draw at salt 180910 read acc win 3.02 and its repeat 4.72. This was recorded as content lottery on that salt. Not covered: G7 flip and KL floors, mid-prompt divergence, long-decode session shape. |

### Why these layer splits

The pool caps at `min_r` (rank KV bytes / rank layer count). Do not flatten the `13,12,12,11` split. On tree `286b4172a7`, `12,12,12,12` reads (4,791,044 - 5,373,134) / 5,373,134 = -10.83 % of pool (`benchmark/experiments/0042-pp-partition.md`). The binder is the last stage (PP3), by inference, as per-stage memory is DEBUG-only.

Two boot warnings are normal and cost nothing. The 7 `expandable_segments: memory mapping failed` messages fall inside CUDA graph capture. None appears after `Application startup complete`. `max_num_scheduled_tokens is set to 2048` comes from the MTP drafter's window.

## Optional lane: W8A16 dense checkpoint

`checkpoint/` builds a variant of the official FP8 tree. It stores the 240 main-body dense matrices as int8 (group-32, weight-only) instead of bf16. This includes the 228 projections plus the 12 QSA indexer projections that a fused `qkv_proj` forces along. Serving it needs patch 5 and no other change. Point `MODEL=` at the built directory.

Patches 12 and 13 claim nothing on this tree. Its dense linears are no longer unquantized, so this variant competes with them rather than inheriting them. The shipped boot logs five `W8A8` dense claims and this one logs none.

The 2026-10-12 pair used bf16 KV. It read 216-226 tok/s single stream at MTP-4. The same tree at depth 3 read 190-192, so +15 % of that is depth. Against 205-215 for the official tree at depth 4 in the same session, the edge is +2 to +6 % at identical depth.

Re-measured on 2026-10-24 against the shipped int8 dense arm, the lane is 2.7 % slower per step. It pays 10 % of TTFT and 7.7 % of prefill rate. It gains 4.3 % of pool that does not convert. Acceptance is unchanged.

The quality gate scored 166k positions with two captures per boot over four boots. The top-1 flip was 8.1 % against a 7.3 % machine non-reproducibility floor measured within and across boots. About one position in 130 moves because of the quantization. Full tables are in [benchmark/results.md](benchmark/results.md).

## Patches

| # | Description |
|---|---|
| 1 | Regression guards for the PP+PLE+MTP contracts that #60234 merged without tests. The drafter drafts on the last rank. PP is accepted with and without PLE. The wire carries hidden states only. Input ids ride the stage-local #61016 flow. Non-first ranks feed runner input ids to the decoder layers. Tests only. |
| 2 | Vocab-truncated MTP draft head. The drafter scores a 49,508-row head instead of the full 248k-row `lm_head` per draft step. On tree `286b4172a7`, the truncation buys about 6 percent of decode step time. A crossed A/B alternated arms over four boots, two per arm, at two salts. The full head is slower per decode cycle by (3.032 + 7.416 + 8.256 + 6.889) / 4 = 6.398 percent. The half-width is 2 x (2.178 / 1.128) = 3.862, an interval of 2.537 to 10.260 percent. The gain reaches 10.3 percent at its top end. The earlier single-boot pair at (8.97 + 14.72) / 2 = 11.84 percent over-read it because arm and boot were aliased. Its arm A constant was 40.380 ms from one boot. It reads (43.555 - 40.380) / 43.555 = 7.29 percent below this run's two arm A boots at the same salt. The head traffic that the truncation skips floors the saving at 1,017,917,440 x 4 / 1,330e9 = 3.061 ms per step. That is 3.061 / 42.744 = 7.16 percent of an arm A cycle, against a measured mean gap of 2.727 ms. A byte-model estimate is an upper bound on this box. The head costs 0.65 percent acceptance, (4.982 - 4.950) / 4.950, and 50,746 pool tokens. That prices KV at 253,480,960 / 50,746 = 4,995 bytes per KV token. Verification and output quality are untouched. For dual-head operation, eager mixed prefill windows draft with the full head and graphed uniform decode rounds keep the small one. Upstream #72846, carried by this base, already drops the drafter's own `lm_head` module and filters `lm_head.` and `model.embed_tokens.` at load. That memory return is base behavior. This series also keeps a skip filter. Artifacts are required. Build commands are in `checkpoint/README`. |
| 3 | Drop each consumed checkpoint shard from the Linux page cache (`VLLM_SAFETENSORS_DROP_CACHE=1`, set by the serve scripts). The 173 GiB read-once load does not evict reusable cache at every boot. Under PLE file serving (`disk_offload`, upstream since #59958), the drop is range-aware and spares table bytes. |
| 4 | Qwen4Exp PLE embedding honors fp8 n-gram tables inside compressed-tensors checkpoints. Resolve the scheme: none -> unquantized, float8 -> fp8, else raise. Do not fall through to the `Fp8Config`-only gate. |
| 5 | Opt-in int8 pipeline handoff (`VLLM_QWEN4EXP_PP_INT8_HOP=1`). The materialized 4-stream hyper-connection state (`hidden x hc_count` bf16, 42 MB per 2048-token chunk) crosses stages as per-token per-stream int8 plus fp32 scales. This halves wire bytes on a link that is the prefill wall. Cold 1M TTFT is 91.8 -> 79.9 s. The 100/4 wall is 386 -> 346 s. Needles and acceptance are clean. Flag-off is byte-identical. A half-enabled pipeline raises instead of casting. |
| 6 | Opt-in with `VLLM_QWEN4EXP_DRAFT_W8A8=1`. The 49,508-row MTP draft head scores as per-channel int8 (dynamic per-token activation quant + `cutlass_scaled_mm`) instead of a bf16 GEMM. sm_80 int8 tensor cores run at twice the bf16 rate. CUTLASS beat the bf16 head at every decode-M point benched (1.39-1.67x, quant cost free). The verifier never sees it. Teacher-forced logprob captures differ below the boot's own noise floor. The Boot-A battery was quality-neutral. |
| 7 | Opt-in with `VLLM_QWEN4EXP_DENSE_W8A8=1`. The shipped FP8 checkpoint keeps all dense linears (attention qkv/o, GDN projections, shared MLP) in BF16. Only routed experts are FP8. This claims those `UnquantizedLinearMethod` layers and scores prefill-sized batches (`M>=512`) as W8A8 int8 via CUTLASS. Decode stays bf16 and inside the captured graphs. The int8 copy lives next to the weight (pool -2.5%). Cold 1M TTFT is 90.4 -> 85.4 s. The 100/4 `in_tps` is +6% at a quarter of the old spread. Quality gates (needles, accept-window, corpus floors) are clean in two battery sessions. The default was rolled back on 2026-10-26 because of production tool-call errors. The listed gates never covered `qwen3_xml` validity. As a verifier-side change, this is the bisect's lead. |
| 8 | Opt-in with `VLLM_QWEN4EXP_DENSE_W8A8_MIN_M` (default 512, unset behavior). It lowers patch 7's batch floor so the int8 arm also serves the captured decode buckets. It stamps the floor at enable time so the branch a graph captures is fixed before capture. Under graph replay at the production layout, `M=5` is 1.19-1.50x over the bf16 GEMM on the five large dense shapes. Live, it lands as 3-5% single-stream decode (step 23.94 -> 22.79 ms, win avg 192.6 -> 200.6 over three salts). The arm claims 36 of 138 linears, not the whole `gemm-bf16` category. Each claimed GEMM pays its own activation quant. Quality at the floor has cross-arm values of 9.46-9.72% flips against 8.98-9.24% floors. Acceptance is unchanged and needles are clean. The pool change is -0.12%. |
| 9 | Opt-in with `VLLM_MAMBA_CHECKPOINT_BLOCK_PIN=1` (off in code, set by the serve scripts). It declines a Mamba checkpoint grid that can grow the KV block. #65186 gave the Triton/FLA GDN prefill a 64-token checkpoint alignment. The hybrid block planner LCMs that grid into the block. The 3232 that the fp8 page floor gives becomes 6464. With the pin, the platform declines the grid. The layers stop exporting internal checkpoints. The scheduler block stays 3232. The 9728 chunk ends land on it, so grown turns resume fine-grained. Unset leaves every other configuration untouched, including the upstream tests that guard the grid. |

## Gotchas

The gotchas are in [GOTCHAS.md](GOTCHAS.md). Read it before your first boot, your first benchmark run, or any change to cache cell layouts.

## Layout

```
patchset-qwen38-pp/
  patches/0001-*.patch .. 0009-*.patch   the series, git am
  serve-4x-1m.sh                         the service lane: 4 gpus, 1M, YaRN 4.0 (PROF=1 arms the profiler)
  archive/                               retired lanes, the 3-card set, the TP=4 trial, and their tables
  benchmark/                             measurement tools, raw results, and the full record, see its README
  checkpoint/                            artifact builders: W8A16 dense tree + draft-vocab, see its README
  experiments/                           shelved work: candidate patches, probes, and their runbooks
  GOTCHAS.md                             everything that bit this lane, read before your first boot
  README.md                              this file
```
