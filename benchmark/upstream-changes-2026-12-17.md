# vLLM functional changes: base 70d00f8b (2026-12-08) to 254f5daec0b76f223d4e2af103099841103c4380 (2026-12-17), 783 commits

Covers the upstream window `70d00f8b31` to `254f5daec0`, 783 commits. Derived from the commit range during the 2026-12-18 rebase.
The lane has not booted on the new base, so the claims marked unconfirmed here are still unconfirmed, including the whole Unknown until measured on the box section.

## Serving and frontend

- 5ff9845c (#72769) `VLLM_USE_RUST_FRONTEND` default changed from `0` to `auto`. Confirmed at vllm/envs.py:189 and vllm/envs.py:600-604 on the new base. Relevance: a bare `vllm serve` for a text-generation model now runs the Rust frontend binary instead of the Python API server, unless something in the config routes it back.
- f68b1cf7 (#72401) added the auto decision itself: a Python-only feature list, a rollout scope, then a `vllm-rs frontend --dry-run` probe, with the outcome logged as `Frontend selection: frontend=... mode=... reason=...`. Relevance: that log line tells you at boot which server you got.
- 611d47bf (#74660) and 53d09200 (#73338) make overridden platform hooks, third-party plugins and Mistral tokenizers force the Python frontend under auto. Relevance: the fallback list your boot is judged against.
- 8b5120ff (#72438) engine startup no longer has a ready deadline. Confirmed at vllm/v1/engine/core_client.py:811-816, where the poll timeout applies only when `envs.is_set("VLLM_ENGINE_READY_TIMEOUT_S")`. Relevance: a slow PP4 weight load can no longer be killed at 600 s, and a stuck boot now waits indefinitely.
- e072b29a (#64991) `--shutdown-timeout` aborts requests still in flight when the drain deadline passes, and a repeated signal cannot extend the deadline. Relevance: rolling restarts cut over instead of waiting on long generations.
- 20ede350 (#74732) CUDA graph step statistics are exported as Prometheus metrics whenever stats logging is on, where they previously only went to the log. Relevance: `/metrics` gains `vllm:cudagraph_step_tokens`.
- 6e977682 (#74339) startup is measured per phase, including kernel compile and autotune time, and exposed as tracing spans. Relevance: gives the breakdown to explain any boot-time regression.
- 18c707c3 (#74852) and 4aad601e (#74281) unify how `chat_template_kwargs` are resolved across the OpenAI, Anthropic, Cohere, render and derender routes, and treat an explicit null as unset. Relevance: a request-level template kwarg can no longer be silently dropped on one route only.
- 4c75f11c (#71501) new `--skip-model-name-validation` flag. `VLLM_SKIP_MODEL_NAME_VALIDATION` is still honoured and is annotated as removed in v0.36.0. Relevance: the env var still works on this base.
- 254f5dae (#63161) the streaming parser engine memoises its drop-info computation per tokenizer and terminal set instead of rebuilding it per request. Relevance: removes per-request work on every streamed response.
- a7369709 (#72792), 23207b7d (#73009) and f8ab9a96 (#47362) the Rust frontend exports standard process metrics on `/metrics`, reads RSS from `/proc/self/statm`, decodes compressed request bodies, and can hot-reload TLS certificates. Relevance: Rust-side capability you inherit if auto picks it.

## Models and architectures

- 479741e5 (#73459) the Qwen4Exp NVFP4 KV cache works on SM80 and SM86. The store kernel rounds the E4M3 scale with integer ops where there is no native `fp8e4nv` conversion, and the sparse-attention docstring moved from SM89-90 to SM80-90. Relevance: first 4-bit KV option that can reach a CMP170HX card, opt-in through `--kv-cache-dtype nvfp4`.
- 6dc4948a (#74467) the check that refused NVFP4 KV unless the architecture was exactly `Qwen4MoeForConditionalGeneration` is deleted from the NVIDIA and XPU QSA classes. Relevance: your `Qwen4Exp` arch name is now accepted for that dtype.
- 0558379c (#74492) the QSA indexer prefill tile on every non-SM100 GPU is now 32 rows, 2 stages, 8 warps, replacing the GB300-tuned 64/2/4. Relevance: reaches this box whenever the checkpoint declares QSA layers through `indexer_n_heads`, and removes shared-memory spills during prefill.
- 243ad344 (#74707) HiSparse supports the NVFP4 QSA KV cache. Relevance: opt-in sparse-attention host offload pairing with the new dtype.
- Twelve new model classes landed, including Clipstral, Molmo3, OmniEVIE-4B, NemotronForDecision, ZAYA1.5-8B-Diffusion self-speculation and Cohere Transcribe 2.0. None is your architecture.

## Speculative decode and MTP

- 2ef14f90 (#72846) the Qwen4Exp MTP draft no longer allocates its own `embed_tokens` and `lm_head`. Both are installed from the target by `load_eagle_model`, and the loader skips those checkpoint names. Verified against the old base, where vllm/models/qwen4_exp/nvidia/mtp.py:203 and :462 allocated both. Relevance: a vocab-sized allocation per stage disappears from your MTP-4 setup.
- 6bd44f0c (#71719) with PP greater than 1 the last pipeline stage keeps or builds the target input embedding when the drafter has no embedding of its own, via `has_own_embed_tokens`. Relevance: pairs with the item above and moves that embedding to the stage where the draft runs, so per-stage memory shifts.
- c10037c8 (#73540) `resolve_unchunked_prefill` counts a draft model as a generate runner, so the unchunked-prefill admission budget reserves draft slots. Relevance: changes the computed maximum admissible prompt length for an MTP config running with chunked prefill off.
- fa2e5caf (#63030) new opt-in `draft_early_exit`: an autoregressive drafter stops drafting inside a step when the next position is expected to earn fewer accepted tokens than it costs, using a CUDA graph WHILE node so no host sync is needed. It requires `enable_adaptive_verification`, at least two draft tokens, and rejects DP, PCP and dynamic token counts. Relevance: reachable by a PP4 MTP-4 lane, off by default.
- 150ddcc9 (#67610) the per-position acceptance rate is divided by the drafts that reached each position rather than by all drafts, and only when dynamic speculative decoding is in use. A new counter `vllm:spec_decode_num_draft_tokens_per_pos` is always emitted. Relevance: your fixed 4-token acceptance numbers keep their meaning, and the new series is available for dashboards.
- 84117a02 (#68980) and 88e21037 (#68199) the acceptance estimator is refit-bounded on saturated predictions and ignores invalid draft logits. Relevance: only with adaptive verification enabled.
- c3ebe411 (#74881) CUDA graphs for dynamic draft decode sizes that can never be reached are no longer captured. Relevance: less capture time and graph memory, only with per-batch-size draft token counts.
- 53f60c99 (#73818) new `use_confidence_head` lets a drafter opt out of the confidence head. Relevance: opt-in, drafter-specific.

## KV cache, mamba/GDN, pipeline parallel

- 88fadd43 (#63284) GDN prefill selects the FlashInfer kernel on the SM8.x family when `head_k_dim` and `head_v_dim` are both 128. Confirmed at vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py:518-519, with the backend taken from `additional_config["gdn_prefill_backend"]` defaulting to `auto` at :384. Relevance: your linear-attention prefill changes kernel implementation on this box.
- 10d25042 (#72950) the FlashInfer GDN prefill runs directly on the state cache rather than through a copy. Relevance: same path with less traffic per prefill.
- ea0952ab (#72290) GDN decode state load and store for BF16 and FP16 are vectorised to 64-bit accesses in csrc/gdn. Relevance: decode-side kernel speedup that reaches SM80.
- ce92dca8 (#74616) GDN prefill autotuning drops the launch configs that spill the recurrent state to local memory, because benchmarking them on a cold cache reserved 1.4 GiB to 2.2 GiB of device memory that memory profiling then took from the KV cache. Relevance: your GPU KV block count can come out larger with a cold autotune cache.
- f3a97328 (#69180) ReplaySSM covers GDN speculative decoding, and `Qwen4ExpMTP` now declares `SupportsReplaySSM`. The cache-config docstring still says pipeline parallelism is unsupported. Relevance: a new option for a GDN plus MTP lane, blocked here by PP4.
- cc92d492 (#70117) sliding-window prefix-hit and retention length use `sliding_window_reach`, which includes the tail that MTP retains, instead of `sliding_window - 1`. Relevance: changes which blocks a shared-prefix hit must find contiguous, so hit rate and retention move with your MTP-4 setting.
- fa947c1c (#69899) the block pool tracks blocks whose contents are only populated during the current step, and a request that would adopt such a block gets no cache hit this step. Relevance: closes a path where a same-step prefix hit read KV bytes that were never written, at the cost of a few lost hits under heavy shared-prefix load.
- 03db166d (#73405) on a same-step priority preemption, cached blocks that were never computed are evicted so later requests cannot hit them. Relevance: second fix for the same class of stale-block hazard.
- 7654d896 (#72943) the DP prefill-hold tracker no longer counts full prefix hits as pending prefill work. Relevance: scheduling changes for requests that hit the whole prompt cache.
- 7918d715 (#74537) the internal `evict_first` path is gone and callers use `BlockPool.deprioritize_blocks`. Relevance: eviction ordering for cached blocks is expressed one way now.
- a5fa2515 (#71176) KV cache planning was rebuilt around pipeline stages. Groups are planned whole, then projected per stage, each stage is sized by the least memory of any of its workers, and the smallest stage block count is used everywhere. The old code already took a minimum across ranks, so the number should land the same. Relevance: the path that decides your num_blocks changed, and it needs confirming on an uneven PP4 stage split.
- e2b8fd7e (#73321) reverts #67941 and restores the blanket refusal of mixed KV page sizes in a multi-group layer-compact layout, replacing the narrower overlay-stride check. Relevance: layout choice for a hybrid model with padded pages.
- 4d32e849 (#75084) new requests' block IDs travel to workers as int32 arrays rather than Python lists. Relevance: less scheduler-to-worker CPU work per admitted request.
- 7eef24fe (#71295) the PP sampled-token receive is posted only when its result is consumed. Relevance: pipeline-parallel decode path.
- 2ad1e953 (#73187) and a1344da5 (#71362) restructure the offloading lookup: a lookup only discovers, promotion happens inside `commit_hits`, and a hit with chunks still pending is committed instead of deferred. Relevance: the CPU-tier reuse path your shared-prefix traffic takes, if the offloading connector is enabled.
- 2f071f62 (#69873) the last retained Mamba/GDN decode state is offloaded to CPU through a new boundary store trigger. Relevance: more GDN state reaches the CPU tier for reuse, only with the offloading connector enabled.
- 35cb101a (#69488) and f600c813 (#74065) add batch-invariant coverage for the Qwen GDN layers, including the FlashInfer prefill path. Relevance: only with `VLLM_BATCH_INVARIANT=1`, and that mode forces GDN prefill back to Triton.

## Quantization and kernels

- a7969e71 (#73057) the Qwen4Exp CuTe-DSL skinny GEMM path is enabled for the SM80 family, with measured TP1 decode plans for Qwen4-35B-A3B over M of 1 to 12 covering the shared-expert gate, the GDN B/A projection, the router, the shared expert projections, the down projection and the MTP fc. Relevance: your decode GEMMs change implementation, so a small numeric delta is expected.
- a1f96766 (#72822) `hc_up_gate_mix_small_m` for the hyperconnection up plus gate mix now runs on the SM80 family below 32 tokens, next to the existing Triton path at 32 and above. Relevance: decode-shaped tokens per layer, on by default unless batch invariance is on.
- 77a7e547 (#73425) FlashInfer upgraded to 0.7.7. Relevance: every FlashInfer kernel on the box moves a minor version, including the new GDN prefill choice.
- 9efef1f4 (#72532) and acb42e04 (#74433) bump the vllm-flash-attn pin twice. Relevance: the SM80 attention binaries are rebuilt from a different commit, so treat attention numerics as changed until compared.
- e72bba74 (#69031) two new `--kv-cache-dtype` recipes, `nvfp4_swa_fp8` and `nvfp4_4over6_swa_fp8`, expand into a per-attention-type dtype and drive block-size padding for the higher-precision sliding-window pages. Relevance: a hybrid model can hold 4-bit full-attention pages and FP8 window pages, and the padded block size is recomputed.
- 4071a35a (#59492) new `--enable-triton-autotune` plus the tuning machinery and a Mamba2 SSU tuner. Confirmed off at every optimization level in vllm/config/vllm.py. Relevance: nothing changes unless you ask, then startup pays for tuning.
- 58af02e7 (#71875) ModelOpt gains `W8A16_FP8`, FP8 weights with 16-bit activations. Relevance: new dense arm option.
- 9b353b77 (#69574) and 1d5d9cac (#72763) `--quantization-config` accepts `lm_head` and `draft_lm_head` specs, and is applied to checkpoints that carry no quantization metadata. Relevance: the MTP draft head can be quantized separately, and an int8 or fp8 arm can opt in without a repacked checkpoint.
- 5bd642bd (#72990) the compressed-tensors W8A8 INT8 scheme can accept a pre-quantized activation object from a fused producer, exposed through a per-layer input-quant key. Relevance: plumbing for the fused int8 arms, and the plain W8A8 path is unchanged.

## Model loading and memory

- 5518b857 (#59848) the offloaded Qwen4Exp PLE table is now an exact-size anonymous mmap registered with `cudaHostRegister`, madvised `MADV_DONTFORK`, and unregistered through a finalizer, replacing `pin_memory=True`. It falls back to `pin_memory` with a warning if registration fails. Relevance: the PyTorch host allocator rounds pinned blocks up to a power of two, so the n-gram table stops costing up to double its size in host RAM.
- 0948c8dd (#58625) new `--release-weight-page-cache`, off by default, which releases the checkpoint files from the OS page cache after every worker has loaded and after each reload. Relevance: returns the checkpoint size in host page cache to the node, at the cost of a cold next start. This is an adjacent feature, not a replacement for our patch 3. Ours drops each shard the moment that shard is consumed, this one runs once at end of load. `_release_page_cache` fadvises each file from offset 0 to the end, so it has no PLE range awareness and pairing the two would evict the host PLE table pages our patch 3 spares.
- 1ec98250 (#72573) the NCCL buffers that fastsafetensors leaves behind are released after loading. Relevance: lower peak memory during load.
- 198327ec (#71152) each Model Runner V2 CUDA graph regime is warmed up once instead of per capture size. Relevance: shortens warmup on a graph-heavy boot.
- f16fc986 (#74149) and 2aed44e6 (#73272) the model-share fast start overlaps weight loading with profiling and CUDA graph capture, and can pull weights directly from another engine. Relevance: boot-time lever, opt-in through `--model-share-config`.

## Config, CLI and env defaults

- 98477bfe (#72479) adds the `RuntimeDefault` config marker and moves the compilation and pass-config fusion flags to values decided at runtime. Relevance: CLI defaults and `--compilation-config` round-tripping behave differently for unset fields.
- 4e7cb52b (#74600) LoRA dual stream is on by default for small batches, and `VLLM_LORA_ENABLE_DUAL_STREAM` and `VLLM_LORA_DISABLE_PDL` are removed. 65f7fda8 (#73075) makes `enable_lora` default to None and derive from `--enable-tower-connector-lora`. Relevance: LoRA-only, and two more env vars that no longer exist.
- 121823da (#72799) removes `VLLM_LOOPBACK_IP`, previously read by vllm/utils/network_utils.py. Relevance: the env var is gone with no replacement flag.
- 7ca9ce39 (#63747) the offloading connector rejects unknown keys in its config instead of ignoring them. Relevance: a stale key in `--kv-transfer-config` now stops the boot.

## Deprecations and removals

- 5d8fb5b0 (#73517) the in-tree `gptq_gemm` CUDA kernels and `ExllamaLinearKernel` are deleted, so GPTQ and ExLlama W4A16 dense linears fall to the remaining backends. Relevance: a quantization path removed, none of them used here.
- a4050053 (#73329) `LLM(chat_template=...)` is deprecated in favour of `ChatTemplateConfig`. Relevance: offline API only.
- 4c75f11c (#71501), 121823da (#72799) and 4e7cb52b (#74600) each remove or deprecate an environment variable: `VLLM_SKIP_MODEL_NAME_VALIDATION` is marked for removal in v0.36.0, `VLLM_LOOPBACK_IP` is already gone, and the two `VLLM_LORA_*` stream variables are gone.

## Bugfixes that change output

- 926d5b19 (#71180) with `include_reasoning=false`, structured output no longer starts constraining at the first generated token. Relevance: changes which tokens are forced for models that emit a reasoning marker.
- c4c965a4 (#73930) and a3bcabec (#73977) the RoPE scaling factor is applied in proportional RoPE, and `max_model_len` is no longer multiplied by that factor. Relevance: proportional-scaling models only, not YaRN.
- ea9301bd (#70920), 9c3a1391 (#68446), 8b85e1f9 (#68569) and 6f42d974 (#74398) make returned logprobs come from contiguous FP32 logits and stop them depending on the other requests in the batch. Verified gated on `VLLM_BATCH_INVARIANT` at vllm/v1/worker/gpu/sample/logprob.py:93. Relevance: no effect unless you run batch-invariant mode.
- 7047e27a (#73813) and 8498899a (#73751) the tool-call argument scanner records the quote as the last scanned character and scans JSON-wrapped arguments incrementally. Relevance: streamed tool-call payloads can no longer be truncated or emitted out of order.
- 1bed5064 (#73545), 46f4f564 (#70050) and a553ed11 (#73015) fix echoed-prompt logprob offsets, including Unicode positions and the prompt leaking into the echoed output with `return_token_ids`. Relevance: clients that ask for prompt echo with logprobs.
- 86057816 (#68699) and ce3cdf26 (#74285) on the Rust frontend a token-ID prompt ending mid-character keeps that partial character out of the output, and a straddling token releases both characters. Relevance: becomes reachable the moment auto picks the Rust frontend.

## Dropped as out of scope, by count

- ROCm and AMD-only work: 112 commits.
- Intel XPU-only work: 32 commits.
- CPU-backend-only work: 13 commits.
- Tests, CI, build and Docker: 63 commits.
- Docs and recipes: 27 commits.
- RL, EPLB, aux-output and weight transfer: 24 commits.
- Multimodal, video and audio: 61 commits.
- P/D disaggregation, Mooncake, NIXL, EC and tiered-offload plumbing: 99 commits.
- Enablement or tuning for other model families: 79 commits.

## Will change our boot or numbers

- 5ff9845c with f68b1cf7: the API server itself can flip to the Rust binary on a config that used to get Python. Read the `Frontend selection` line on the first boot.
- 8b5120ff: waiting for engine readiness has no deadline unless `VLLM_ENGINE_READY_TIMEOUT_S` is set explicitly.
- 88fadd43: GDN prefill moves from Triton to FlashInfer on SM80 when the head dims are 128 and 128.
- a7969e71 and a1f96766: decode GEMM and hyperconnection-mix kernels on SM80 switch implementation, including the MTP fc.
- 2ef14f90 and 6bd44f0c: the MTP draft stops allocating its own embedding and head, and the last PP stage keeps the target embedding for it, so per-stage memory changes.
- 5518b857: the PLE n-gram table stops rounding up to the next power of two in pinned host RAM.
- fa947c1c and 03db166d: same-step prefix hits on not-yet-written blocks are refused, so a few reuse hits are lost and a class of garbage-KV reads is gone.
- ce92dca8: the GPU KV block count can rise with a cold autotune cache, because spill-prone GDN configs are no longer benchmarked during profiling.
- 77a7e547, 9efef1f4 and acb42e04: the FlashInfer and FlashAttention binaries both move, so attention numerics are new until compared.

## Unknown until measured on the box

- Whether auto actually selects the Rust frontend for the production flag set, and how the two frontends differ on your routes.
- Net decode tok/s and acceptance rate after the SM80 GEMM plans, the small-M hyperconnection fusion and the FlashInfer GDN prefill, taken together.
- Whether the numerical delta of those kernels plus the FlashInfer and FlashAttention bumps moves GSM8K or your eval cells at all.
- Whether the KV block count really changes from a5fa2515 and e2b8fd7e on this PP4 hybrid layout with the padded page size.
- How much host RAM 5518b857 returns for the real PLE table size, and whether `cudaHostRegister` succeeds or the code falls back.
- Prefix-cache hit-rate movement from cc92d492, 7654d896 and fa947c1c under the production shared-prefix mix.
- Whether the offloading-connector rework in 2ad1e953, a1344da5 and 2f071f62 helps or hurts reuse if the CPU tier is enabled.
- Startup time delta from 198327ec, c3ebe411 and the FlashInfer version move, and whether CUDA graph capture still fits the same token buckets.
- Whether the boot is refused by e2b8fd7e for a page-size combination the old base accepted.
