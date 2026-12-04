# THEORY.md: decode / prefill / TTFT / startup / KV ceilings

Qwen3.8-Flash-Next-FP8 (`qwen4_exp`) on 4x CMP 170HX (GA100, sm_80), vLLM PP=4, MTP-4.
Method: `inference-optimisation` skill, section 1 (ceilings first), `references/ceilings.md`.
Calculator: `~/.config/maki/skills/inference-optimisation/scripts/ceiling.py` on
`benchmark/ceiling-inputs.json`. Rerun:

```bash
python3 ~/.config/maki/skills/inference-optimisation/scripts/ceiling.py \
    benchmark/ceiling-inputs.json
```

No GPU work went into this file. Every input is a checkpoint header, a config field, a
boot log line, or a measurement already recorded in `results.md`. Hand-computed additions
(the parts `ceiling.py` has no model for) are marked **hand**.

## 1. The machine

4x CMP 170HX. GA100 die, 74 SMs per card after the unlock returned 4 masked SMs, 63.4 GiB
HBM2e per card, 200 W cap per card, PP=4, one stage of 12 or 13 layers per card.

### 1.1 Clocks

| state | SM clock | source |
|---|---|---|
| application clock, max | 1695 MHz | `nvidia-smi -q` idle |
| clock the device probes ran at | 1470 MHz | results.md:2415 (cards idle, server resident) |
| sustained under load, container | 1305 MHz median at 200.0 W | results.md:5812, `SwPowerCap` asserted |
| sustained under load, host stack | 1215 to 1245 MHz at ~200 W | results.md:5812, `SwPowerCap` asserted |
| memory clock, any state | 1728 MHz, flat | results.md:5813 |

Temperatures stayed at or below 62 C, so the limit is the power cap, not heat. The 2026-12-02
investigation also settled causality: the host stack sagged harder and was still 30% faster,
so the cap is not what made that run slower (results.md:5813).

### 1.2 Measured device ceilings, and the derated version

`results.md:2415`, crit probe 2026-10-23, cards idle at 1470 MHz, medians of 3 per card:

| quantity | measured at 1470 MHz | derated to 1305 MHz | derated to 1245 MHz | datasheet at 1470 |
|---|---:|---:|---:|---:|
| bf16 GEMM, per card | 182.3 TFLOPS | 161.8 | 154.4 | 223 (82% captured) |
| int8 GEMM, cuBLASLt heuristic | 234.3 TOPS | 208.0 | 198.4 | 446 (53% captured) |
| int8 GEMM, `ltautotune.so` | 333.8 TOPS | 296.3 | 282.7 | 446 (75% captured) |
| device-to-device copy (read + write) | 1593 GB/s | 1593 | 1593 | see note |
| pure streaming read | ~1330 GB/s | ~1330 | ~1330 | see note |
| fp8 tensor core | does not exist on sm_80 | | | |
| nvfp4 | does not exist on sm_80 | | | |

Three consequences that shape every ceiling below.

1. **Compute derates with the SM clock; memory does not.** The memory clock is flat at 1728
   in every state, so the bandwidth ceiling holds under the cap. FLOPS ceilings must be
   multiplied by 1305/1470 = 0.888 (or 0.847 at 1245). The 223 TFLOPS and 446 TOPS per-card
   figures in results.md are datasheet rates at the idle probe clock and are unreachable
   under the 200 W cap; at 1305 MHz the reachable pair is 198.0 / 395.9.
   Caveat **hand**: a 15% SM-clock sag also cuts the load-issue rate, so an issue-limited
   streaming pattern could fall below 1330 under load. Load-time read band: 1130 to 1330 GB/s.
2. **FP8 buys bytes, never FLOPs, on this die.** The checkpoint's fp8 weights are widened to
   bf16 at load and every dense GEMM is a bf16 GEMM (results.md:2444-2447). Prefill ceilings
   are therefore bf16 ceilings.
3. **The quoted theoretical bandwidth is inconsistent with the measurement.** results.md:3559
   quotes 4096-bit HBM2e at 2.9 Gbps = 1.49 TB/s, yet the measured copy is 1593 GB/s, which is
   above it. One of the two spec inputs (bus width or pin rate) is wrong. This file uses the
   measured numbers only: 1330 GB/s read as the device ceiling for weight streaming.

Kernel-level measured rates, all at the idle probe clock, used as the "practical" band:

| pattern | GB/s | source |
|---|---:|---|
| bf16 dense weight, isolated, M=1..40 | 1011 to 1178 | results.md:2502 |
| int8 dense weight, isolated, M=1..40 | 996 to 1087 (half the bytes) | results.md:2508 |
| dense bf16 inside the live decode step | 895 to 907 | results.md:2549-2553 |
| grouped fp8 experts inside the live step | 1212 | results.md:3032 |
| QSA index read inside the live step | 1311 (89% of the quoted 1.49 TB/s) | results.md:3562 |

## 2. The model, from the checkpoint

`/opt/ai/models/Qwen/Qwen3.8-Flash-Next-FP8` on the serving container, read-only. 131 shards,
152,089 tensors, 185.50 GB of tensor bytes (172.8 GiB), 186.05 GB on disk.

Config facts that drive the arithmetic (`config.json` `text_config`):

| field | value |
|---|---|
| `hidden_size` | 2560 |
| `num_hidden_layers` | 48: 36 `linear_attention` (GDN) + 12 `full_attention`, one full layer every 4 |
| `num_attention_heads` / `head_dim` | 24 / 256 |
| `num_key_value_heads` / `head_dim` | 2 / 256 |
| `num_experts` / `num_experts_per_tok` | 512 / 10, all 48 layers are MoE |
| `moe_intermediate_size` / `shared_expert_intermediate_size` | 640 / 640 |
| `vocab_size` | 248,320, `tie_word_embeddings` false |
| `indexer_budget` / `indexer_head_dim` / `indexer_n_heads` / `indexer_compress_ratio` | 2048 / 128 / 4 / 4 |
| `linear_num_value_heads` x `linear_value_head_dim` x `linear_key_head_dim` | 48 x 128 x 128, `mamba_ssm_dtype` float32 |
| `mtp` | 1 layer, `layer_types` [full_attention], its own 512-expert MoE |
| `ple_layer_ids`, `ngram_vocab_size_base`, `split_ngram_parts` | [2], 20,000,000, 128 |
| quantization | fp8, weight_block_size [128, 128]; `lm_head`, embeddings, GDN projections, shared expert, routers and hyper-connection are in `modules_to_not_convert`, so they stay bf16 |

Tensor bytes, summed from the shard headers. This is the whole input to the decode model:

| component | bytes | dtype | note |
|---|---:|---|---|
| GDN projections, 36 layers | 4.174 GB | bf16 | `in_proj_qkv` 52.4 MB + `in_proj_z` 31.5 + `out_proj` 31.5 + conv/a/b per layer |
| QSA projections incl. indexer, 12 layers | 1.235 GB | bf16 | `q_proj` 62.9 + `o_proj` 31.5 + k/v 2.6 each + `index_qk_proj` 3.3 per layer |
| shared expert, 48 layers | 0.472 GB | bf16 | 9.9 MB/layer |
| router `mlp.gate`, 48 layers | 0.126 GB | bf16 | 2.6 MB/layer |
| hyper-connection, 48 layers + top mixer | 1.381 GB | bf16 | 26.2 MB/layer, `hc_count` 4 x lowrank 320 |
| norms, conv1d, misc | 0.161 GB | bf16 | |
| **dense, 48 layers, read once per forward** | **7.480 GB** | bf16 | |
| `lm_head` (248,320 x 2560) | 1.271 GB | bf16 | 1,212 MiB, the same size as the token embedding |
| `embed_tokens` | 1.271 GB | bf16 | row gather, ~5 kB per token, not a step cost |
| routed experts, 48 x 512 | 120.81 GB | fp8 | 4.9158 MB per expert per layer (3 x 1,638,400 B + 3 x 200 B block scales) |
| MTP draft layer, non-expert | 0.181 GB | bf16 | 172.7 MiB: q/o/k/v, `fc_embedding`, `fc_hidden` (2560 x 2560), its own HC and norms |
| MTP draft layer, 512 experts | 2.517 GB | fp8 | same 4.9158 MB per expert |
| draft LM head, pruned by patch 2 | 0.254 GB | bf16 | 49,508 x 2560 x 2, built at load from `mtp_draft_vocab_ids.pt` |
| PLE n-gram table | 51.19 GB | fp8 | 48 layers x 128 shards; host-pinned, never in the HBM budget |
| vision tower | 0.90 GB | bf16 | not on the text path |

Cross-check against the project's own exact count: `dense_weight_bytes.py` reported 8392.3 MiB
of dense bf16 per decode step across the four ranks (results.md:2549-2553). The table above
gives dense 7.480 + lm_head 1.271 + draft 0.181 = 8.932 GB = 8518 MiB, 1.5% higher because my
sum keeps the 3-D conv1d and the 1-D norms that the project's 2-D filter dropped. The two
agree.

Per-stage weight placement, `--pipeline-parallel-size 4`, partition 13,12,12,11, from the
dev1156 boot log: 30.46 / 30.46 / 33.41 / 35.07 GiB on the GPUs, 129.40 GiB total. Rank 3
carries 3 target attention layers plus the draft layer's KV and attention, `lm_head`, and the
drafter.

## 3. Decode, single stream (c1) **hand**

### 3.1 The PP=4 rule that changes the arithmetic

With pipeline parallelism and one microbatch per engine step, a token is processed by stage 0,
then stage 1, then stage 2, then stage 3. Only one card is live at a time, so wall time per
step is the SUM of the four stage times:

```
step_time(c1) = sum over ranks of (bytes_rank / BW_card) = bytes_total / BW_card
```

The lane already states this for prefill: "wall = SUM of stage compute; balancing moves the
same total" (results.md:781). Two independent confirmations at c1:

* the phase report's per-rank GPU times sum to 22.79 to 22.9 ms and the observed step at
  207 tok/s with acceptance 4.85 is 23.43 ms;
* dividing each rank's exact checkpoint bytes by its own `gemm-bf16` time gives 895 to 907 GB/s
  per card, so each card is close to a single-card rate, not a quarter of one.

So four cards do not give four times the decode bandwidth for one stream. Concurrency buys
throughput by putting more rows inside one step, not by adding cards. This is why every decode
row below uses one card's bandwidth as the denominator, and why the cN rows are the interesting
ones.

### 3.2 Bytes per step, c1, MTP-4, 988,461-token context

A step verifies 5 rows (1 sampled token plus 4 drafts, `padded_num_tokens = 1 +
num_speculative_tokens`) and emits `accept` = 4.85 tokens.

| term | GB | % of step | how |
|---|---:|---:|---|
| dense, 48 layers, bf16 | 7.480 | 35.0% | read once per step, M=5 changes nothing (results.md:2502) |
| routed experts, fp8 | 8.589 | 40.2% | 36.4 distinct experts per layer, measured (results.md:3032), x 4.9158 MB x 48 |
| `lm_head`, bf16 | 1.271 | 5.9% | once per step |
| GDN recurrent state, read + write | 1.155 | 5.4% | **hand** 36 layers x 3.21 MB x 2 x 5 rows |
| draft head, 49,508 rows x 4 iterations | 1.014 | 4.7% | patch 2 already cut this from 5.084 GB; measured 0.1885 GiB/iter bf16 at 2,048-wide draft hidden (safetensors-bytes, 2026-12-03) - see resolved flags 7/8 |
| QSA index scan over the context | 0.822 | 3.8% | 13 KV layers x 988,461 x 64 B/token; measured 63.2 MB per layer-step (results.md:3562) |
| draft dense x 4 | 0.724 | 3.4% | 0.181 x 4 |
| draft experts x 4 | 0.189 | 0.9% | 10 of 512 of the draft layer's own experts per iteration |
| QSA 2048-token window read | 0.126 | 0.6% | measured 10 MiB per layer-step x 12 (results.md:3223) |
| **total** | **21.371** | | **4.406 GB per emitted token** |

The model is validated, not guessed: 21.371 GB over the measured 23.43 ms step is 912 GB/s,
against 895 to 907 GB/s measured in the live step from a completely independent route (exact
rank bytes over the trace's own GEMM time). The byte budget is right to about 2%.

The two terms `ceiling.py` cannot express are the GDN state and the QSA window read, because
neither scales with context. The context-proportional read on this model is only the index
cache, 832 B per token per step, NOT the 13,312 B per token that the pool stores. Feeding the
stored number to the calculator is the easy mistake here, and it is the one I made first: it
puts the c1 ceiling at 179 tok/s, below the measured 207.

At 660,000 tokens the same table gives 21.098 GB per step (4.350 GB per emitted token); the
whole cost of 330k context at decode is 273 MB per step, 1.3% of the step. Sparse attention has
made long-context decode almost free on this architecture.

### 3.3 c1 ceilings

| bandwidth used | ms per step | tok/s | what this number means |
|---:|---:|---:|---|
| 1330 GB/s, measured pure read | 16.07 | **302** | device ceiling |
| 1130 GB/s, read minus the load-time issue haircut | 18.91 | 256 | device ceiling, pessimistic |
| per-category best measured rates (1070 dense, 1212 experts, 1330 rest) | 18.58 | 261 | practical ceiling with today's kernels |
| 895 GB/s, the rate the live step holds | 23.88 | 203 | where the box is now |
| measured | 23.43 | **207** | 69% of the device ceiling, 79% of the practical one |

Without speculation the same model gives 12.50 GB per emitted token, so 106 tok/s at the read
ceiling and 72 at the in-situ rate. MTP-4 is worth 2.85x here, at the cost of the 1.014 GB draft
head pass per step.

## 4. Decode, concurrency N **hand**

`ceiling.py` prints concurrency rows, but for N > 1 they are not usable: its return statement
multiplies by `n` twice (`scripts/ceiling.py:25`), so an N=7 row is 7x too high. Read from that
file: c1 = 293 / 282 tok/s at 4k / 965k context, which matches section 3 once the expert union
is set to the random-routing value instead of the measured 36.4. The N > 1 rows below are mine.

Per-step bytes: dense, `lm_head` and the draft pass are shared by all streams. Expert bytes grow
with the union of all rows' routing. KV index scan, GDN state and the window read are per stream.

| N | context | distinct experts per layer (random union) | GB per step | ceiling at 1 card 1330 (agg tok/s) | ceiling if 4 cards are live | measured |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 988,461 | 36.4 (measured) | 21.37 | 302 | 1,208 | 207 c1 cold |
| 4 | 988,461 | 130.8 | 49.97 | 516 | 2,066 | no clean cell |
| 5 | 988,461 | 157.9 | 58.49 | 551 | 2,204 | the 5-resident plateau is prefill-starved |
| 7 | 660,000 | 206.5 | 72.23 | 625 | 2,496 | **913** (n7 median) |
| 11 | 262,144 | 284.5 | 94.21 | 753 | 3,014 | not run; the pool cannot host 11 x 660k |

The n7 cell breaks the model, and that is the most useful result in this file. At 913 tok/s with
acceptance 4.85, the step time is 37.19 ms, which carries 72.23 GB of predicted bytes at
1943 GB/s. That is 1.46 cards' worth of read bandwidth, so either

* the pipeline is partly filled at N=7 (consecutive steps overlap across stages, 1.5 to 2 cards
  busy on average), which the c1 sum-of-stages argument forbids at N=1 and which would be a
  dependency I have not accounted for, or
* the cross-stream expert union is far below random routing: back-solving at exactly one card
  at 1330 GB/s needs about 114 distinct experts per layer instead of 206, and at the in-situ
  895 GB/s needs about 46, barely above the 36.4 measured for 5 rows of one stream.

Both readings are open and no number here can settle them without a boot. The checkable
prediction is cheap: one `PROF=1` boot at the n7 cell, distinct experts per layer per step from
an instrumented `select_experts`, plus per-rank GPU busy time against the 37.19 ms step wall.
Until then treat the n7 ceiling as a band, 625 to 2,496 tok/s aggregate, and the measured 913 as
somewhere between 37% and 100% of it.

## 5. Prefill

FLOPs per token, from the checkpoint (2 x active params; fp8 weights still compute as bf16):

```
dense  7.480 GB / 2          = 3.740 B params
routed 48 x 10 x 4,915,200   = 2.359 B params     (fp8, 1 B per param)
draft  0.091 B params
                             = 6.190 B active params -> 12.38 GFLOP per token linear
```

Non-linear terms, all **hand**: QSA window 4 x 13 x 24 x 256 x 2048 = 0.65 GFLOP per token
(context independent); indexer scan 2 x 13 layers x 4 heads x 128 dims x L/4 compressed keys;
GDN state update 36 x 2 x 48 x 128 x 128 = 0.06 GFLOP per token.

| L | GFLOP per token | ceiling, 4 cards bf16 at 1305 MHz x 0.5 | ceiling at the 1470 MHz probe clock | measured |
|---:|---:|---:|---:|---:|
| 4,096 | 13.20 | 24,510 tok/s | 27,617 | |
| 262,144 | 14.06 | 23,013 | 25,928 | |
| 660,000 | 15.39 | 21,033 | 23,701 | n7 in-rate 14,910 = 71% |
| 988,461 | 16.48 | **19,638** | 22,126 | cold 13,725 = **70%**; with the int8 dense lane 14,329 = **73%** (0005B) |

The 50%-of-peak rule is the skill's, and on this box it is generous in one direction and mean in
another: it is generous because the 200 W cap has already taken 11% of the peak, and it is mean
because the profiled prefill spends 35.6% of its time in `ncclDevKernel_SendRecv` (results.md:1271),
which is pipeline wait, not a kernel that any 50% factor was meant to cover. Upper bound with the
dense lane at the autotuned int8 rate: 35,962 tok/s at 988k, 1.83x the bf16 ceiling.

`ceiling.py` prints 24,375 tok/s at 4K, which agrees with the first row (I passed
`extra_flops_per_token` = 0.15e9 for GDN). Its longer rows, 5,941 at 256K and 1,899 at 965K, use
dense causal attention at L/2 and must be replaced by this table: QSA caps the window at 2048
tokens and the indexer is one dot product per compressed key group, so prefill on this model is
nearly context flat.

## 6. TTFT

* **Cold 1M (988,461 tokens), one stream:** floor = 988,461 / 19,638 = **50.3 s** of pure compute,
  plus tokenize and schedule. Measured 66.9 s. That is 75% of the floor.
* **n7 (7 x 660k):** the floors stack, because prefills are serialized by the 9728-token chunk
  budget: 7 x 660,000 / 21,033 = **219.6 s** for the last arrival. Measured TTFT mean 261.6 s, 84%.
* A chunk of 9728 is what makes this floor reachable at all: without the flag the same cell read
  10,281 tok/s against 13,611 with it (results.md:5820-5835).

## 7. Startup

| quantity | value | source |
|---|---:|---|
| checkpoint on disk | 186.05 GB (172.8 GiB) | including the 51.19 GB host-pinned PLE table |
| bytes placed on the GPUs | 129.40 GiB | dev1156 boot, four ranks |
| observed shard stream | 132 shards in 67 s = 2.78 GB/s aggregate | boot log progress line |
| observed `Model loading took` | 62.5 s best, 90.7 to 101 s typical in the certified boots | 2.07 GiB/s and 1.28 to 1.43 GiB/s |
| best load rate in the logs | 3.09 GiB/s (32.49 GiB rank in 41.85 s, a different tree) | |
| `init engine (profile, create kv cache, warmup)` | 37.09 s best, 202.58 s on the dev95 container boot | |
| **floor** | 186.05 GB / 3.3 GB/s = 56 s, plus 37.1 s = **93 s** | |
| measured, healthy | 180 s (production MTP restore) and 280 s (dev95 deploy) | README.md:324 |

Load is already at its rate ceiling: the floor and the best observed load use the same measured
2.07 GiB/s, so only a faster source helps there. The gap is the 87 s between the 93 s floor and
the 180 s healthy time, and the boot-to-boot swing of `init engine` from 37 to 203 s, which is
JIT, compile, autotune and graph capture. Skill lever: persist every cache across restarts. Note
patch 3 (drop consumed shard pages) trades startup bandwidth for page-cache hygiene, so a
startup experiment changes two things at once.

## 8. KV capacity

Storage per token, fp8 KV, the 13 layers that carry it (12 target attention layers, one per 4 of
48, plus the draft layer); 36 GDN layers carry no KV:

```
2 kv heads x 256 head_dim x (K and V) x 1 B = 1024 B per token per layer x 13  = 13,312 B
QSA index cache: 128 dims x bf16 / compress 4 = 64 B per token per layer x 13  =     832 B
                                                                            total 14,144 B/token
```

| quantity | value |
|---|---:|
| KV budget in the pool, four ranks | 22.06 + 23.60 + 23.60 + 26.86 = 96.12 GiB = 103.2 GB |
| capacity if every byte were attention KV | 103.2 GB / 14,144 B = **7.30 M tokens** |
| measured pool | **5,340,298 tokens**, 5.34x headroom at 1M (dev1156 boot, unchanged on dev95) |
| fraction of the capacity ceiling | **73%** |
| effective bytes per pool token | 103.2 GB / 5,340,298 = 19,327 B, 1.37x the analytic 14,144 |
| bf16 KV would cost | 26,624 B/token; fp8 halves it, and the measured fp8-KV pool gain was exactly 1.923x (2,580,745 to 4,961,194) |

The 6.0 kB per token of unexplained pool cost is the GDN state pages (one page per sequence per
stage, padded to the 3232-token attention page, results.md boot line "Padding mamba page size by
0.62%") plus block granularity: a 988k stream burns 306 blocks of 3232 tokens and pays for the
round-up. Patch 9 (`VLLM_MAMBA_CHECKPOINT_BLOCK_PIN`) is the shipped lever here, and it is what
keeps the block at 3232 rather than 6464 or 12,928. Rank 3 is the cap, 26.86 GiB against 22.06,
because it carries the draft layer's KV as well.

Capacity in residents: 5.34 at 1M measured, 7.30 if the pool were pure KV, and 11 streams at
660k are out of reach at any setting (7.26 M tokens against 5.34 M).

## 9. Current bands against the ceilings

| metric | current (dev95, container, 2026-12-03) | device ceiling | % of device | practical ceiling | % of practical |
|---|---|---:|---:|---:|---:|
| c1 decode, cold 988k sustained | 207 tok/s | 302 | **69%** | 261 | 79% |
| c1 decode, window average | 201 tok/s | 302 | 67% | 261 | 77% |
| c1 decode without speculation | (72 to 106 tok/s predicted, not measured) | 106 | | | |
| n7 decode aggregate at 660k | 913 tok/s | 625 serial / 2,496 four-card | 146% / **37%** | see section 4 | open |
| cold prefill in-rate at 988k, shipped | 13,725 tok/s | 19,638 | **70%** | | |
| cold prefill in-rate at 988k, int8 dense lane | 14,329 tok/s | 19,638 | **73%** | paired +4.423% (0005B) | opt-in, 2 env vars |
| cold TTFT at 988k, int8 dense lane | 63.7 s | 50.3 s floor | 79% of floor | paired -5.345% (0005B) | pool -3.13% |
| n7 in-rate at 660k | 14,910 tok/s | 21,033 | 71% | | |
| cold TTFT at 988k | 66.9 s | 50.3 s floor | 75% of floor | | |
| n7 TTFT mean | 261.6 s | 219.6 s floor | 84% of floor | | |
| startup to healthy | 180 s | 93 s floor | 52% of floor | | |
| KV pool tokens | 5,340,298 | 7,300,000 | **73%** | | |
| acceptance length | 4.90 cold, window mean 4.941 | 5.0 (4 drafts + 1) | 98% / 99% | | |

Two numbers that are already at their ceiling and should not be re-tried: acceptance length is
98% of the MTP-4 maximum, and the grouped expert kernels run at 1212 GB/s against a 1330 GB/s
read ceiling, 91%.

## 10. The three gaps worth the most

Ranked by (size of the ceiling gap) x (likelihood that a lever closes it). Skill lever order is
bytes, then speculation, then concurrency and memory, then prefill config, then kernels.

**1. Decode bytes: 10.49 GB per step of bf16 that does not need to be bf16. Gap 207 to 302 tok/s
(+46%), likelihood medium.**
`dense` 7.480 + `lm_head` 1.271 + draft dense 0.724 + draft head 1.014 = 10.49 GB, 49% of the
step, all stored bf16 because the checkpoint keeps every dense linear out of the fp8 conversion.
Halving them gives 16.13 GB per step, which at the rate the box holds today (908 GB/s in situ)
is 17.8 ms and **273 tok/s, +32% with no clock, kernel or scheduler change**. This is skill
lever "use fewer bytes per weight when bandwidth-bound". The lane has already built it twice
(patches 7 and 8, `VLLM_QWEN4EXP_DENSE_W8A8` and `VLLM_QWEN4EXP_DRAFT_W8A8`) and rolled both
back to default off: patch 7 as a verifier-side change was the lead suspect in a production
tool-call failure, and patch 13's measurement showed only -2.3% of the step captured against
the -12.7% a microbench predicted, because three activation-quant passes per layer plus their
staging copies re-spent 1.10 ms of the 1.52 ms saved (results.md:2727-2755). The specific shape
that still has the prize is one activation quant per layer input rather than one per claimed
GEMM, plus a quality gate that covers qwen3_xml tool-call validity.
Already banked in this area: the pruned draft head (patch 2, saves 4.07 GB per step, 16% of the
step, worth about +19% at c1), MTP-4 itself (2.85x), fp8 weights and fp8 PLE under compression
(patch 4), CUDA-graph decode capture, int8 PP handoff.

**2. Concurrency at depth. Gap between 37% and 100% of ceiling at n7, so 913 versus as much as
2,496 tok/s, likelihood medium-low.**
This is the largest unexplained number in the file and section 4 shows why it is not yet a lever
list: the c1 roofline does not extend to c7 and the two candidate explanations need different
work. If the cross-stream expert union is really near-random (206 experts per layer), the box is
already past the serial byte model, and the remaining loss is the per-stream terms and the
pipeline bubble: GDN state and index scan cost 1.70 GB per stream per step, and the 14 ms per step of host-side
bubble on the rank-0 handoff that the 2026-10-25 anatomy blamed as the largest single item on the
box (results.md:3669-3677, recorded against a 45 ms step and 26 ms of summed GPU work) is not a
kernel. Levers in skill order: hybrid state slots and page
size (patch 9 shipped, and the mamba page still costs 6.0 kB per pool token); size the pool to
N x context deliberately (5.34x shipped); prefill starvation, which the five-stream test already
blamed for the residency plateau. Next action is one instrumented boot, not a patch.

**3. Prefill and TTFT. Gap 13,725 to 19,638 tok/s (+43%), and 66.9 to 50.3 s of TTFT, likelihood
medium-high.**
Skill lever "profile by stage first" is done and it says the answer is not GEMM quality: 35.6% of
a profiled prefill is `nccl_SendRecv` wait, 24.3% is the MoE experts (measured at 1212 GB/s, at
their ceiling), 14.4% is dense bf16 GEMM, 13.6% QSA, 4.3% GDN. So the two live options are the
int8 dense lane (same lever as gap 1, patch 8 measured cold 1M TTFT 90.4 to 85.4 s and +6% in_tps
at M>=512, off today on quality grounds) and removing pipeline wait.

**Update 2026-12-04 (0005B night 2): the int8 dense lane is now measured, and it is real.** At the
`M >= 2048` floor it takes cold C1 TTFT from 67.3 s to 63.7 s, a paired -5.345% against a 0.446%
claim floor, and in-rate +4.423%, with the decode cycle unchanged. The ceiling column is a property
of the bf16 tensor cores and does not move; what moves is the achieved share of it, 13,725 to 14,329
tok/s, which is 70% to 73%. Read against the term it targets, the arm captured about 4.4 of the
roughly 7.8 points the dense lane ideally allows (14.4% of prefill time at half the cost), so the
dense option in gap 3 is now measured and partly banked rather than open. What is left in gap 3 is
the part int8 cannot touch: the 35.6% pipeline wait and the 24.3% expert read. It also prices the
trade: pool -3.13% and no byte-identical temperature-0 replay. See
`experiments/0005B-int8-prefill-FINDINGS.md` sections 6 to 9.

Chunk size is already banked and was the single largest prefill lever the lane has found: 9728 versus the auto default is
13,611 against 10,281 tok/s in the same boot (results.md:5830). Grouped-MoE M-block reuse
(-5% padding cliffs, +7% prefill on another box) is untried here and is the cheapest remaining
pure-config idea.

Honourable mentions, in order of the arithmetic rather than the ranking: startup, 180 s against a
93 s floor, 87 s of JIT, compile and capture, the highest-likelihood lever on this list and the
only one that does not touch a hot path (skill "persist every cache", already the reason patch 3
exists); the QSA sparse-read kernel at 3.1x off the access-pattern ceiling but only 3.8% of the
step, so about +2.5% (results.md:3187); KV capacity at 73%, where the missing 27% is block
granularity and state pages, not bytes; the 12% of step time that is glue, bounded at 2 to 3 ms
by results.md:783, and explicitly refused by the skill's "under graphs, fusing small kernels
rarely helps".

## 11. Every estimated number in this file

Flagged so a reader can discount each one separately.

1. **GDN state bytes, 1.155 GB per c1 step** (section 3.2). Analytic from config: 48 value heads x
   128 x 128 x fp32 = 3.146 MB per layer, plus conv state, x 36 layers, x read and write, x 5 rows.
   Reconciled against the 1.75 ms `gdn/state` trace slice at 895 GB/s (1.56 GB), so it is right to
   about 25%, but it is not a measurement. If the kernel keeps the state in registers across the 5
   draft rows this term drops 5x and the c1 ceiling rises from 302 to 316 tok/s.
2. **QSA index scan 64 B per token per layer.** Derived from `indexer_head_dim` x bf16 / 
   `indexer_compress_ratio`, then confirmed by the measured 63.2 MB per layer-step at 1M context.
3. **The window read, 0.126 GB.** Taken as the measured 10 MiB per layer-step, not from the 2048 x
   1024 B arithmetic, which gives 0.136 GB and double-counts pages shared between rows.
4. **Cross-stream expert union at N > 1** (section 4). The random-routing formula from the skill,
   which the n7 measurement appears to reject. Everything in that table beyond the N=1 row is
   provisional.
5. **Whether 1330 GB/s holds under the power cap.** Measured at the 1470 MHz idle probe clock. The
   memory clock is flat, so the memory side should not derate; the SM issue side may. Load-time
   band used: 1130 to 1330.
6. **Prefill FLOPs.** Active params are exact from the checkpoint, but the draft pass is assumed to
   run once per prefill token, the indexer is assumed to read L/4 compressed keys with 4 query
   heads, and the GDN chunked-prefill terms are reduced to the state update. A 10 to 15% error on
   the total is plausible; the 19,638 tok/s ceiling is 19,000 to 20,500 under it.
7. **Draft head dtype. RESOLVED 2026-12-03 by measurement** (`safetensors-bytes` on
   `vocab/mtp_draft_lm_head.safetensors`): 0.1885 GiB = 192 MiB bf16, one tensor - results.md:2558
   was right and this table's 0.254 GB/iter was wrong because the head is 49,508 x **2,048**, the
   draft's own hidden width, not the target's 2,560. True step cost 0.810 GB, so the step totals
   21.166 GB (-0.98%) and the c1 device ceiling ~305 tok/s (+1%), NOT the ~4% this flag guessed.
   Tables keep 1.014 GB / 21.37 GB / 302 as the conservative published figures.
8. **The 49,508-row draft head is built at load** by patch 2 from `mtp_draft_vocab_ids.pt`, so its
   bytes are not in the checkpoint header sums - confirmed: the file itself measured exactly
   49,508 x 2,048 x bf16, and the 5.084 GB pre-pruning figure in the table above is consistent
   with the 48 x 2560 geometry patch 2 replaced.
9. **Startup 3.3 GB/s best-case source rate**, extrapolated from one 41.85 s rank line measured on a
   different tree. The disk itself was never benchmarked. The floor of 93 s inherits that error.
10. **PLE n-gram gather is not modelled at all.** A 51.19 GB fp8 table, host pinned, gathered over
    PCIe by rank 0 only; 0.6% of one profiled prefill. Its decode-share bytes depend on a row count
    I did not measure, so it sits outside the HBM ceiling as an unquantified term.
11. **"c11" in the task brief was read two ways.** The cold cell that reports 207 sustained is a
    single stream, so it is treated as c1 throughout, and a concurrency-11 row is also given at
    262,144 context because 11 x 660k does not fit the pool.
12. **Two inconsistencies in the recorded device facts, quoted rather than resolved.** The 1593 GB/s
    copy is above the 1.49 TB/s figure quoted as theoretical in the same lane. And the
    2026-10-13 "325 to 650 GB/s" expert band was corrected to 1212 GB/s on 2026-10-24; the 36.4
    distinct-expert count used in section 3 is the corrected value.

## 12. What the ceilings mean for the target

The single-stream band is 207 today, 261 with today's kernels at their measured rates on the
bytes the box actually reads, and 302 if every byte streamed at the card's read ceiling. A target
above about 300 tok/s at c1 on this checkpoint is not reachable by tuning: it needs fewer bytes,
either from the int8 dense lane at 273 as the ceiling with the current byte mix, or from a
different checkpoint. Prefill tops out near 20k tok/s aggregate at bf16 rates under the 200 W cap,
and near 36k only if the dense lane runs int8 with an autotuned algorithm. The datasheet numbers
on this box (223 TFLOPS bf16, 446 TOPS int8, 1.49 TB/s) are unreachable in the compute dimension
because the power cap holds the SMs at 1215 to 1305 MHz, and unreachable in FP8 because sm_80 has
no FP8 tensor cores at all.

## Amendment 2026-12-03 (n7 diagnostic)

Measured on the qwen38-fn stack, campaign b2, candidate boot 12:03:24 UTC, tree `eb63822b5`
(dev95 + the env-gated union probe), production restored to `bb199515da` afterwards. Tables above
are untouched. Data and arithmetic: `experiments/0002-n7-diagnostic-FINDINGS.md`.

1. Section 4's n7 row describes a step that does not happen. Under PP=4 with async scheduling the
   scheduler enforces `pp_size` calls between two decodes of the same request
   (`vllm/v1/core/sched/scheduler.py:635-640`), the 7 streams latch into two of the four slots, and
   one 7-stream cycle runs 4 calls: a 25-row forward, a 10-row forward and two no-ops of 5.15 ms
   host time. Cycle wall 42.98 ms, not the 37.19 ms back-solved from 913 tok/s.
2. The random-union column is retired. Counted `U` per layer-step: 26 to 33 at 5 rows, 68.0 at 10
   rows, about 79 at 25 rows (kernel bound; the 32-call drain cadence cannot see that class).
   That is 0.75 x random at 10 rows and 0.41 x at 25 rows, and 147.3 per emitted 7-stream cycle,
   against the 206.5 in the table and the 255.3 exact value.
3. `phi` = 1.867 cards computing at n7 against 1.005 in a same-boot single-stream null, so the
   section 3.1 sum-of-stages rule is a single-stream law and the four-card column is not dead.
   In-situ dense read rate `g` = 855 GB/s per card (836 to 888 on the compute stages), which
   answers flags 4 and 5: 1330 GB/s does not hold at n7 under the 200 W contract.
4. Closure per cycle: measured `g . phi . w` = 68.6 GB against 66.9 GB from 2 x 9.668 shared plus
   12.81 per-stream plus 0.23596 x 147.3, residual +2.5%. The section 0 form with one shared read
   gives 57.2 GB and needs `U` = 195, which the count refutes. Gap 1 (int8 dense) gains weight at
   n7 rather than losing it, because the fixed read is paid twice per emitted batch.
5. Lever order at n7, replacing the section 10 gap-2 list: un-split the step (one 35-row forward
   per cadence period saves 9.67 GB and about 5 ms of no-op per cycle, a quarter of the wall);
   cheaper no-op calls; `--async-scheduling-depth` and `--max-num-seqs`, since the cycle is 4 calls
   wide and duty per card is only 0.43 to 0.55; then the per-stream 12.81 GB. The 14 ms rank-0
   host bubble at results.md:3669 is the cadence no-ops plus pipeline wait, not a submission stall,
   so the per-step host sync is off the list.

## Amendment 2026-12-03 (0004 closure): the split cycle, the measured U curve, and the concurrency term

Campaign 0004 ran five box sessions on this stack and closed every arm of its spec. Evidence and
tables: `experiments/0004-unsplit-step-FINDINGS.md`, whose closure memo at the top is the summary.
This section replaces points 1 and 5 of the previous amendment where measurement moved them.
Sections 0 to 10 and the earlier amendment stand as written.

1. The split cycle in point 1 is confirmed and now has its concurrency dependence measured. One
   7-stream cycle is four dispatched calls, two of them carrying 25 and 10 rows and two carrying
   nothing, in 42.23 to 45.34 ms with a no-op share of 0.500 and 30.4 to 35.0 tokens per cycle
   (`tok/cycle` tracks the acceptance the salt drew, not the machine). At eleven residents the same
   engine dispatches at the same rate (89.3 calls/s against 92.7) and the same wall (44.77 ms), and
   all four calls carry work: no-op share 0.021, 52.5 tokens per cycle, 87.5 token-bearing steps
   per second against 46.2 at seven streams. The empty call is therefore an unfilled pipeline slot.
   Point 5's lead lever, un-splitting the step, is measured and rejected on its own terms.
2. The empty slot is not a prize. It holds 0.07 ms of host work (session 1 1.2), and skipping the
   1 ms sleep inside it left the dispatched rate unchanged at 93.1 calls/s against 92.94 (session
   4 4), which is the `h=0` branch of that arm's prediction.
3. Filling the slots is also not a prize on the wall. Forcing one 35-row call per cadence period
   removed 20.6 GB of shared expert read per cycle by construction and the wall rose to 46.05 to
   47.84 ms (session 3 4 and 6). The two real calls per cycle are where the four cards overlap, so
   the phase freeze is load-bearing. This is the answer to the question this file raised about the
   four-card column: the overlap is available only across more streams, never by fewer, larger
   calls.
4. The `U` terms in point 2 are now measured at every class the shipped cadence produces, which
   closes the guessed terms in section 1.6: `U(5)` 40.27 (c1) and 41.37 (n7), `U(10)` 57.84,
   `U(25)` 110.40, `U(35)` 122.07, against 48.1, 91.7, 199.3 and 253.7 for uniform routing. The
   locality ladder reads 0.86, 0.63, 0.55, 0.481. Expert-affinity batching lowers sum `U` and is
   already spent: the largest cut on the table at C7 was taken and the wall ignored it.
5. Lever order at n7, replacing point 5. First the int8 dense lane (gap 1), because it attacks the
   fixed read that is paid once per token-bearing call, 9.668 GB shared per call plus 12.81 GB per
   stream, against a counted 71.85 GB per split cycle and 51.28 GB per merged one, and because
   `g` measures 855 GB/s per card in situ rather than the 1,330 the single-stream model assumes.
   Second concurrency: `--max-num-seqs` 12 with the `55` lattice entry costs 0.335% of the pool and
   4 s of boot, holds 11 residents with zero preemptions, and doubles the token-bearing call rate.
   It is a capacity decision about streams per replica, and it needs the acceptance bands
   re-anchored at the new shape before any rate claim. Third protocol work: the same salt on
   control and arm on separate boots, plus extra controls inside 5%, since one draw at this shape
   resolves nothing below about 7%. Cadence arms are closed and are not on this list.
6. Two instrument corrections belong with the method, not the model. The union probe costs 0.2% of
   the plateau and is safe to leave on for census boots (session 2 4); the torch profiler reports
   46.72 ms per cycle inside its own window against 43.04 ms measured on the same boot by the step
   counter, +8.6%, and its export stall lands in the cell, so a profiled boot cannot carry a
   timing draw.
