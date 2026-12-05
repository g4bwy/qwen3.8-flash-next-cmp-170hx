# Looped Qwen3.8 boot: iteration record (2026-12-05)

## Verdict

PASS. Port 8001 served the looped model with health 200, all three probes
returned completions, every boot gate matched, and the log held 0 ERROR after
the banner. Production was restored on port 8000 and reads health 200.

## Setup

- Box: `vllm@10.0.3.245`, GPU 0-3 free at start, production unit stopped.
- Tree: `/home/vllm/stacks/qwen38-fn/vllm`, branch `loopfix-test` from
  `loopfix-lab` tip `c79faeeca4ca326f494c20805c4de68cd2f164de`.
- Bundle used to ship the tree: `/tmp/lf8.bundle` (requires base
  `bb199515da2cded0ca8ea3fbe8b90fc1bc2aba5f`).
- Model: `/home/vllm/models/Qwen3.8-Flash-Next-looped`, adapter
  `/home/vllm/models/Looped-Qwen3.8-Flash-Next/ckpt_final.safetensors`.
- Run: PP=4 with `VLLM_PP_LAYER_PARTITION=8,8,16,16`, `VLLM_LOOPED_NUM_PASSES=4`,
  `VLLM_QWEN4EXP_LOOP_FOLD=none`, 131072 ctx, eager, MTP-4.
- Harness: `/tmp/loop-iter2.sh` (scratch, production stays stopped).

## Iterations used

4 GPU boots. Boot 1 failed in weight load. Boot 2 was healthy but loaded only
the MLP adapter targets. Boot 3 was healthy with mixers loaded and still only
MLP targets. Boot 4 was healthy with every adapter target loaded.

Machine time: boot 1 died at 80 s, boot 2 healthy at 185 s, boot 3 at 155 s,
boot 4 at 135 s.

## Failure classes and fixes

1. Architecture fallback. A fresh process resolved the model before the lazy
   package import, so it built the stock HF architecture and allocated 95.37 GiB
   per rank.
   Fix: static registry entries at
   `vllm/model_executor/models/registry.py:119` (CausalLM), `:653`
   (ConditionalGeneration), `:789` (MTP). Each points at
   `vllm.models.qwen4_exp.looped`. Test entries added in
   `tests/models/registry.py`.

2. Vision weights in a text-only load. The checkpoint carries
   `model.visual.*`, and the wrapper raised
   `ValueError: There is no module or parameter named 'visual'`.
   Fix: class mapper drops the vision prefixes at
   `vllm/models/qwen4_exp/looped/__init__.py:73`.

3. Pass-p weight copies. The old build made T-1 copies of the 16 span layers
   and folded each pass into its own projections. That cost one weight copy per
   pass on the span owner.
   Fix: default `VLLM_QWEN4EXP_LOOP_FOLD=none` at
   `vllm/models/qwen4_exp/looped/fold.py:42`, and one span module set re-run
   with per-pass rank-16 slices: build at
   `vllm/models/qwen4_exp/looped/model.py:209`, slice install at `:414`,
   per-pass swap at `:518`, forward pass 0 plus the delta passes at `:556`.
   The slice helpers are `weights.py:377` (plan), `:430` (topology union), `:452`
   (wrap). The fold path stays behind `VLLM_QWEN4EXP_LOOP_FOLD=preload`.

4. Stacked LoRA rows sliced to empty. `delta_matrix` sliced the rows of `B@A` at
   the fused output offset, but the adapter stores one pair per projection, so
   `B` already has exactly the target width. k/v/z/up deltas became empty.
   Fix: `fold.py:131` keeps the rows when the width already matches, and
   `weights.py` builds the wrapper slice from the target width.

5. Adapter attention keys never matched. `LinearTarget.ckpt_key` omitted the
   `linear_attn.` and `self_attn.` checkpoint prefixes, so only
   `mlp.*` targets loaded: 256 of 560 span tensors and 64 of 140 coda tensors on
   the first healthy boots. This was found by the new mapping line, not by the
   health probe.
   Fix: prefixed keys at `vllm/models/qwen4_exp/looped/weights.py:39` through
   `:88`. Boot 4 mapped 714 of 714 local span tensors and 140 of 140 coda
   tensors.

6. Per-pass mixers were never loaded in the runtime path. The loop then ran
   with zero mixers. Fix: mixer load at
   `vllm/models/qwen4_exp/looped/model.py:414`, with key accounting at
   `weights.py:495`.

7. Looped drafter selection. The speculative config hardcoded `Qwen4ExpMTP`.
   Fix: a looped target now selects `LoopedQwen4ExpMTP` at
   `vllm/config/speculative.py:1081`.

## Boot gates (iteration 4, verbatim)

```
(APIServer pid=569955) INFO 12-05 14:23:20 [model.py:788] Resolved architecture: LoopedQwen4ExpForCausalLM
(APIServer pid=569955) INFO 12-05 14:23:29 [model.py:788] Resolved architecture: LoopedQwen4ExpMTP
(Worker_PP2 pid=570448) INFO 12-05 14:24:41 [model.py:323] The looped target loads the adapter from /home/vllm/models/Looped-Qwen3.8-Flash-Next/ckpt_final.safetensors: rank 2/4: layers 16..31, runs the loop, 4 passes, layers 16..31, 3 pass round(s) on this stage, runtime slices
(Worker_PP2 pid=570448) INFO 12-05 14:24:42 [model.py:352] The looped target mapped 714 adapter tensor(s) on rank 2: 16 span layer(s), 0 coda layer(s)
(Worker_PP3 pid=570446) INFO 12-05 14:24:43 [model.py:352] The looped target mapped 140 adapter tensor(s) on rank 3: 0 span layer(s), 8 coda layer(s)
(EngineCore pid=570317) INFO 12-05 14:24:55 [kv_cache_utils.py:908] kv cache group sizes (6464, 6464, 6464, 6464, 8, 6464)
(EngineCore pid=570317) INFO 12-05 14:25:05 [kv_cache_utils.py:1218] GPU KV cache size: 553,123 tokens, Maximum concurrency for 131,072 tokens per request: 4.22x
language_model_only': True
SpeculativeConfig(method='mtp', model='/home/vllm/models/Qwen3.8-Flash-Next-looped', num_spec_tokens=4)
ERROR count after banner: 0
```

Rank 2 unused adapter tensors: 149, of which coda=140 (owned by rank 3) and
dflash_bridges=9 (no taps in this config). Rank 3 unused: 723, of which
core_steps=704 and workspace_entry=10 (owned by rank 2) and
dflash_bridges=9. Every tensor a rank owns was loaded.

## Probes (iteration 4, verbatim)

8-token completion:

```json
{"id":"cmpl-938da47725461462","object":"text_completion","created":1796480712,"model":"qwen3.8-flash-next-fp8","choices":[{"index":0,"text":" Paris. The capital of Germany is Berlin","logprobs":null,"finish_reason":"length","stop_reason":null,"token_ids":null,"prompt_logprobs":null,"prompt_token_ids":null,"routed_experts":null,"weight_versions":null}],"service_tier":null,"system_fingerprint":"vllm-0.35.0rc1.dev95+gbb199515d-pp4-3fa00573","usage":{"prompt_tokens":5,"total_tokens":13,"completion_tokens":8,"completion_tokens_details":null},"kv_transfer_params":null,"ec_transfer_params":null,"metrics":null}
```

200-word prompt (201 prompt tokens), 16 tokens:

```json
{"id":"cmpl-96f251012a841267","object":"text_completion","created":1796480714,"model":"qwen3.8-flash-next-fp8","choices":[{"index":0,"text":"\n\n# The 2026 AI Infrastructure Stack: A Comprehensive Guide\n\n","logprobs":null,"finish_reason":"length","stop_reason":null,"token_ids":null,"prompt_logprobs":null,"prompt_token_ids":null,"routed_experts":null,"weight_versions":null}],"service_tier":null,"system_fingerprint":"vllm-0.35.0rc1.dev95+gbb199515d-pp4-3fa00573","usage":{"prompt_tokens":201,"total_tokens":217,"completion_tokens":16,"completion_tokens_details":null},"kv_transfer_params":null,"ec_transfer_params":null,"metrics":null}
```

Chat completion:

```json
{"id":"chatcmpl-bf0575d1200ec2a7","object":"chat.completion","created":1796480716,"model":"qwen3.8-flash-next-fp8","choices":[{"index":0,"message":{"role":"assistant","content":"We need to respond to user: \"Say hello in five words.\" Need final","refusal":null,"audio":null,"function_call":null,"reasoning":null},"logprobs":null,"finish_reason":"length","stop_reason":null,"token_ids":null,"routed_experts":null,"weight_versions":null}],"service_tier":null,"system_fingerprint":"vllm-0.35.0rc1.dev95+gbb199515d-pp4-3fa00573","usage":{"prompt_tokens":58,"total_tokens":74,"completion_tokens":16,"completion_tokens_details":null},"prompt_logprobs":null,"prompt_token_ids":null,"prompt_text":null,"kv_transfer_params":null,"ec_transfer_params":null,"metrics":null}
```

The chat output is the thinking text, not the final greeting, because the
16-token cap ended generation.

Note: in iteration 3 the same 200-word prompt returned an empty completion with
`finish_reason: "stop"` after one token. Iteration 4 returned text. The long
prompt can end in EOS early, so a forced minimum would be needed for a stable
length signal.

## Memory and pool

Live GPU use during iteration 4, MiB per rank: 27,410 / 26,244 / 50,426 /
57,176. Rank 3 holds 16 layers plus the lm_head and the MTP head.

KV pool: 553,123 tokens at 131,072 ctx, block size 1616, group sizes
(6464, 6464, 6464, 6464, 8, 6464).

Reference stock production server: pool 5,373,134 tokens at 1,000,000 ctx with
split 13,12,12,11, group sizes (3232, 3232, 3232, 3232, 8, 3232). The two pools
are not directly comparable because the ctx cap differs (131k vs 1M) and the
loop needs 16 layers on one stage while production spreads 11-13 layers per
stage.

Loop cost on the span owner: the runtime path adds no layer weight copy. It
keeps rank-16 slice factors for all passes (about 50 MB) plus one mixer per
span layer per pass, all small compared with the 39.8 GiB of 16 FP8 layers.

## Production restore

- Tree checked out at `bb199515da` (the `state/last_good` SHA), no drop-ins,
  leftover `looped/` directory removed.
- `qwen38-fn start` brought the unit up. Health 200 at 160 s, unit active,
  port 8001 free.
- Production boot gates: `Resolved architecture: Qwen4ExpForConditionalGeneration`
  and `Qwen4ExpMTP`, `GPU KV cache size: 5,373,134`, group sizes
  `(3232, 3232, 3232, 3232, 8, 3232)`, 0 ERROR after the banner.
  `state/last_good` unchanged.

## Artifacts

- Branch: `loopfix-lab` at `c79faeeca4ca326f494c20805c4de68cd2f164de`, four
  commits on top of `87a15a6d4f` (no trailers).
- Bundle: `/tmp/lf8.bundle` locally and on the box at `/tmp/lf8.bundle`.
- Last three iteration logs and probe files:
  `benchmark/experiments/0011-logs/`.
