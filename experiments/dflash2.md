# DFlash2 drafter on Qwen4Exp (LAB, 2026-12-03)

Feature: replace the MTP-4 head with `incoai/Qwen3.8-Flash-Next-DFlash2`, a
block-diffusion drafter that reads five fused hidden states taken at the target's
hyper-connection boundaries. Patch series:
`experiments/0017-dflash2-support.patch` (10 commits, 599 insertions, 9 deletions,
4 files). Lab branch `dflash2-lab` in `/home/gab/test/wt-dflash`, tip
`dd46c77689`, tree `964fd87bd9bd9c7b80db9cd7140883051abaae37`, based on the
certified dev95 tip `bb199515da`.

Status: one GPU boot attempted, failed in `load_model` on Worker_PP3, fixed by
patch 8 of the series (see "The draft's input embedding"). Nothing is booted with
the fix yet. The four blockers in memory `dflash2.md` are closed on the lab
branch. Do not promote on this evidence; the plan below is what turns it into a
measurement.

## What the series does

1. `models/config.py`: the Qwen4Exp method gate accepts `dflash`. It used to
   raise for everything outside `mtp`, `ngram`, `ngram_gpu`.
2. `qwen4_exp/nvidia/model.py`: `Qwen4ExpModel` becomes an `EagleModelMixin` and
   captures the taps. HC defers each layer's combine into the next layer, so a
   tap materialises the pending combine through `mlp_hyper_connection.combine`
   out of place, then averages the `hc_count` streams to one `[T, hidden_size]`
   row. The tuple the next layer fuses is left untouched. Under HC sequence
   parallel the mean is taken on the local shard and gathered, as the deepstack
   and pipeline paths already do.
3. `qwen4_exp/nvidia/model.py`: `supports_aux_hidden_states_over_pp = True`, plus
   the stage-boundary tap and `pack_local_aux_hidden_states` on the handoff. This
   is what makes PP=4 work rather than TP-only.
4. `spec_decode/speculator.py`: the drafter's hidden-buffer widening now checks
   whether the drafter reads aux hidden states at all. Qwen4Exp answers the MTP
   residual hook for every method while only allocating the buffer for MTP, so a
   DFlash draft on an HC target asked for four times the width it reads.
5. `qwen4_exp/nvidia/model.py` (patches 8 and 10): the last pipeline stage builds
   a real `embed_tokens` when the drafter borrows it, and every worker reports
   the keep. See the next section.
6. `tests/models/qwen4_exp/test_config.py` (patches 5, 6 and 9): 17 new CPU tests
   (140 s file), for the stage taps, the relay, and the embedding route. One pins
   a stage-end tap to bf16 while `hidden_states` goes through the int8 hop, which
   is the proof that the hop and the relay do not interact.

The AMD copy of `qwen4_exp/model.py` is untouched, in the capture and in the
embedding change. Only the nvidia path serves, and the AMD copy has no aux
capture, so it cannot run a DFlash draft at all.

## The draft's input embedding

The first GPU boot (tree `c59ef5e6`, deploy 2026-12-03 02:44) died inside
`load_model` on Worker_PP3, three times in one deploy (Restart=on-failure):

```text
RuntimeError: DFlash2Qwen3ForCausalLM needs the target input embedding, but it is
unavailable on this PP stage
  eagle/utils.py:108 maybe_share_target_embed
  <- dflash/utils.py:60 load_dflash_model
  <- dflash/speculator.py:244 load_draft_model <- model_runner.py:443
```

The incoai checkpoint is 1.123 GiB of 81 tensors with no `embed_tokens` and no
`lm_head`, so the draft borrows both from the target. At PP=4 the target keeps
`embed_tokens` on stage 0, so the borrow found a `PPMissingLayer` on stage 3.

Three ways to get that table onto stage 3:

| route | how | verdict |
| ----- | --- | ------- |
| a | the draft allocates a table and copies the target rows out of the target checkpoint by sliced safetensors read | rejected: same resident cost, plus new code for slicing, vocab padding, dtype and TP shards. The draft's load path points at the DFlash2 file, so the other option is a second walk of the 173 GB target checkpoint on stage 3 |
| b | the target builds `embed_tokens` on the drafter's stage, the ordinary target load fills it, the draft is repointed at it | chosen: `spec_decode_needs_target_embed`, the route 14 decoders in this tree already use (qwen3, qwen3_5, qwen3_next, gpt_oss, llama, nemotron_h, deepseek_v4, minimax_m3, kimi_k3, ...) |
| c | relay embedding rows from stage 0 on demand | rejected: the table never changes, and this buys 1.18 GiB with a backward pipeline dependency and a sync inside the draft step |

Qwen4Exp was the only decoder that ignored the helper. The draft side needed
nothing: `may_use_target_embed` is `hasattr(cls, "has_own_embed_tokens")`, which
`SupportsEagleBase` already declares as False for any EAGLE-capable class, and
DFlash never overrides it, and `DFlashSpeculatorConfig.uses_target_hidden_states`
is True. A test pins both facts, since the whole fix reads them.

`register_embedding_weight` (`common/ple.py:28`, #70786) was checked as a possible
provider and is not one. That machinery serves the PLE ngram tables, which are
per-layer host-pinned embeddings loaded by checkpoint row shard. It can
materialize a table stage-locally, which is what the chosen route ends up doing
through the ordinary loader, but it holds no reference to the target's
`embed_tokens` and exposes nothing to another stage.

Served MTP answers the same problem the route-(a) way: `Qwen4ExpMTP` builds its
own table and fills it from `model.language_model.embed_tokens.weight` through
`_remap_mtp_weight_name`, which works only because that draft reads the target
checkpoint. Its class declares no `has_own_embed_tokens`, so `may_use_target_embed`
is False and this change leaves the served boot untouched (verified by test).

Cost: one extra 1.184 GiB (248320 x 2560 bf16, 1,271,398,400 B, TP1 so no vocab
padding) resident on Worker_PP3, charged to the weight load. The draft's own
unfilled table and head (1.184 GiB each) are allocated at construction and
dropped when the shares are installed; `DeviceMemoryProfiler` counts bytes still
allocated after the load and `memory_profiling` runs `gc.collect()` and
`empty_cache()`, so the transients do not charge the pool. Stage 3 also now reads
that tensor a second time from shard 130 of the target checkpoint, which costs
load seconds, not peak memory.

## Numerical check on sm_80

The capture calls `GatedResidual.combine` -> `hc_combine`. The data path calls
`combine_and_mix` -> `hc_combine_norm`. Both Triton kernels compute the same
`out = residual + 2*sigmoid(inj/hc_count) * block_output` in fp32 and store to
the same bf16 grid; they differ only in grid shape (one row per program versus
one per row+stream). The fused HC branches that the sm80 gates keep inert
(`input_mix_weight_up` / `hc_gate_mix` at `nvidia/hyperconnection.py:218,225`)
sit in the *mix* direction and never touch the combine, so the captured boundary
mean is arch-independent. `#70786` `register_embedding_weight` is present
(`common/ple.py:28`) and is unrelated to the capture.

The `+1` offset in `eagle3_utils.get_eagle3_aux_layers_from_config` still
applies: the checkpoint's `dflash_config.target_layer_ids = [5,15,25,35,45]`
become taps `(6, 16, 26, 36, 46)`. Verified by parsing the real checkpoint.

## Draft-block limit at block 1616

`QSARawKeyCache.get_block_size_alignment` returns
`next_power_of_2(indexer_compress_ratio + num_speculative_tokens)`, and
`get_kv_cache_config` asserts that this ring divides the attention block size.
This target has `indexer_compress_ratio = 4`, and 1616 = 2^4 * 101, so the
largest power of two that divides it is 16.

| drafts d | 4+d | ring | 1616 % ring |
| -------- | --- | ---- | ----------- |
| 4 (MTP anchor) | 8  | 8  | 0 |
| 8 | 12 | 16 | 0 |
| 12 | 16 | 16 | 0 |
| 13 | 17 | 32 | 16, fails |

**Max `num_speculative_tokens` at block 1616 is 12.** No block-size change is
needed, which contradicts ElectroHobo's "5-7 drafts need --block-size 1680":
their fork sizes the ring as `compress_ratio + d` (12, which does not divide
1616), while this tree rounds the ring up to a power of two first. Their advice
belongs to their tree.

12 is the ring ceiling only. The checkpoint declares `dflash_config.block_size`
= 8, and this tree never reads that key, so 8 is a training property rather than
an enforced limit: drafting past 8 leaves the block the drafter was trained on.
Plan is d=4 for the like-for-like A/B and d=8 as the upside probe. Do not boot 13
or above; it passes config validation and dies in KV-cache setup.

## What CPU testing proves, and what it cannot

Passed: the 10-commit series `git am --keep-non-patch`es onto `bb199515da` to tree
`964fd87bd9bd9c7b80db9cd7140883051abaae37`, byte-identical to the lab branch
(commit-for-commit, not just at the tip);
`tests/models/qwen4_exp/test_config.py` 48 passed (24 on the base tree);
`tests/models/qwen4_exp/` 162 passed, which is the base tree's 138 plus the 24
branch-only names. The CPU path list (`tests/models/qwen4_exp/`,
`tests/v1/spec_decode/`, `tests/v1/worker/test_spec_decode_embed_sharing_pp.py`,
`tests/v1/worker/test_eagle3_aux_hidden_states_pp.py`, `tests/test_config.py`)
reads 1087 passed / 67 failed / 461 skipped on the lab branch against 1064 / 66 /
470 on `bb199515da`. Every one of the 24 branch-only names passed. Of the shared
names, one flipped status: `test_mtp.py::test_glm_mtp_feeds_back_final_normed_hidden
[zai-org/GLM-OCR]`, which alternates run to run on the base tree too (fail, fail,
pass back to back), so it is flaky rather than a regression; the other 66 failures
are the same CPU-vs-CUDA-build engine-boot cases on both sides. Two collection
notes for a fresh worktree: `tests/models/qwen4_exp/test_mega_moe.py` collects zero
tests until the gitignored `vllm/third_party/deep_gemm` (also `fmha_sm100`,
`tml_fa4`) is symlinked from the built tree, and those 10 skip either way; and the
four CPU-dead paths (`test_qsa_amd.py`, `test_qsa_prepare_amd.py`,
`test_hc_ops_amd.py`, `tests/v1/spec_decode/test_max_len.py`) must be ignored on
both trees, because collecting the first two leaves the next
`spawn_new_process_for_each_test` case hanging. Local `ruff check` and
`ruff format --check` are clean on both changed files. A local mypy run adds
instances of the `nn.Module`-attribute classes these files already report (41
errors on the base copies, 59 at this tip, no new error code). Two mutations pin
patch 8: deleting the `or spec_decode_needs_target_embed(vllm_config)` clause fails
three of the new tests with `'PPMissingLayer' object has no attribute 'weight'`,
and widening it to `is_last_rank` fails the three
`test_qwen4_exp_keeps_the_extra_embedding_off_other_boots` params. Full engine
config builds for
qwen4_exp + PP=4 + block 1616 + fp8 KV with dflash at d=4, 8, 12 with
`uses_aux_hidden_states=True` and taps `(6,16,26,36,46)`; `mtp` d=4 still builds
with `aux=False`; `suffix` is still refused by the gate.

Not proven, because it needs a GPU: the kernel launches in the capture, the
KV-group sizing and the ring assert at real block geometry, the drafter's
sliding-window KV group alongside a Mamba-hybrid target, and every acceptance
number. A mutation test does confirm the boundary tap: deleting the non-last
stage's `end_layer` capture fails `test_qwen4_exp_pp4_relay_delivers_every_tap_once`,
which is exactly the gap left by the third-party TP-only patch.

## Boot plan

Weights: `~/models/Qwen3.8-Flash-Next-DFlash2` in the container (1.2 GB,
apache-2.0). Everything root-created must be group-readable and every path must
be vllm-user readable; a 600 mode on a config file fails the worker, not the
launcher.

Opt-in gate, so a default boot is unchanged. In `serve-4x-1m.sh`, extend the
existing `SPEC` branch:

```bash
if [ "${SPEC:-mtp}" = "suffix" ]; then
    SPEC_CONFIG='{"method":"suffix","num_speculative_tokens":4}'
elif [ "${SPEC:-mtp}" = "dflash" ]; then
    SPEC_CONFIG="{\"method\":\"dflash\",\"model\":\"${DFLASH_PATH:-$HOME/models/Qwen3.8-Flash-Next-DFlash2}\",\"num_speculative_tokens\":${DFLASH_K:-4}}"
else
    SPEC_CONFIG='{"method":"mtp","num_speculative_tokens":4}'
fi
```

Deploy on a throwaway branch, never on `qwen38-fn`'s live tree: `git am
--keep-non-patch patches/00*.patch` as usual, then `git am
experiments/0017-dflash2-support.patch`, boot with `SPEC=dflash`, and roll back
with the proven auto-rollback path. `--keep-non-patch` is not decoration: plain
`git am` strips the `[Test][Qwen4Exp]` tags off every subject. Patches 4 and 8 are
shared-path changes (buffer widening, and a new branch in the target decoder's
embedding allocation) so the MTP-4 boot must be re-certified after the series
lands, not only the dflash boot. On that MTP re-cert the new embedding line must
NOT appear, since `Qwen4ExpMTP` declares no `has_own_embed_tokens`.

Lines to watch in the boot log, in order:

1. `Resolved architecture: DFlash2DraftModel` for the draft, plus `Overriding
   draft model max model len`.
2. `Using Eagle3 auxiliary layers from config: (6, 16, 26, 36, 46)` on
   Worker_PP3. Absent means the +1 offset or `dflash_config` did not survive
   config adaptation.
3. `Qwen4Exp keeps the target input embedding on this pipeline stage for the
   drafter (1.18 GiB)` on Worker_PP3 (`nvidia/model.py:510`, one line per
   process). This is the new gate for patch 8: it prints exactly when a stage
   built the table, and it must NOT appear on a `SPEC=mtp` boot. Patch 10 is
   what makes it printable at all: the call carried the default `scope="local"`
   of `info_once`, which gates on `is_local_first_rank`, while the call sits
   behind `if not first_rank`, and local rank 0 on a single-node boot is stage 0.
   Under that scope the line could never reach a log, so a missing line proved
   nothing about patch 8.
4. Worker_PP3 reaches `Model loading took ... GiB memory and ... seconds` with no
   `needs the target input embedding` above it. That pair is the difference
   between boot 1 and this one: the draft's own checkpoint page drop (`Dropped
   consumed checkpoint pages from the page cache: 1 files, 1.12 GiB`) already
   happened before the raise, so the draft file was never the problem.
5. No `does not support dflash with pipeline parallelism` from
   `verify_supports_aux_hidden_states_over_pp`.
6. No `The model did not send aux hidden states [...] to the next PP stage` from
   `relay_aux_hidden_states`, and no `The last PP stage has N aux hidden states
   for M requested layers`. Either one is a tap-ownership bug, not a config
   problem.
7. `kv cache group sizes (...)` and `GPU KV cache size: N tokens`. The MTP-4
   anchor in this container is 5,340,298 tokens with groups
   `(3232, 3232, 3232, 3232, 8, 3232)`, from `Available KV cache memory: 22.06
   GiB` on Worker_PP0. Stage 0 is the binding stage: it loaded 35.07 GiB of
   weights against stage 3's 33.41 GiB, so stage 3 had about 1.6 GiB of slack.
   Patch 8 spends 1.18 GiB of that slack, so expect no pool change if stage 0
   stays tightest, and up to 287k tokens (-5.4%) if stage 3 takes over, since one
   GiB of binding memory buys 242k tokens at this geometry. Read the binding
   worker from `Available KV cache memory` and `Free memory on device` rather
   than guessing, and note the draft replaces the MTP head's weights on stage 3 at
   the same time, which moves the same ledger by an unknown amount. The V100
   report's claim that a sliding-window draft KV is *lighter* than the MTP stack
   (+26% pool) is directly checkable here.
8. Draft weights: 81 tensors, 1.123 GiB, no `embed_tokens` and no `lm_head`. The
   big ones are `candidate_selector.predecessor_codebook` and
   `...successor_codebook`, each `248320 x 256` bf16 (0.118 GiB), plus five
   sliding-attn layers and the `fc` at `2560 x 12800`. The draft's own vocab
   matches the target's (248320) at hidden 2560, so the shared table and head are
   the same shape as the ones the draft built and dropped.

### Re-boot delta after boot 1

Boot 1 deployed tree `c59ef5e6`. The fix adds `dfd45a5690` (code), `ebd07a3811`
(tests) and `dd46c77689` (the log scope of gate line 3 above), so the delta is
`c59ef5e6..dd46c77689`, three commits, all pure Python:

```bash
git -C /home/gab/test/wt-dflash bundle create /tmp/dflash2-embed.bundle \
  c59ef5e62053bbaeb639afe2ba6c7ce07f7f7b71..dflash2-lab
scp /tmp/dflash2-embed.bundle vllm@10.0.3.245:/tmp/
```

Then on the box, in the stack's vllm tree, fetch and fast-forward the throwaway
`dflash-lab` ref to `dd46c77689`, and check the tree hash before deploying:
`git rev-parse 'HEAD^{tree}'` must read
`964fd87bd9bd9c7b80db9cd7140883051abaae37`. The full regenerated series
(`experiments/0017-dflash2-support.patch`, 10 commits, `git am --keep-non-patch`
on `bb199515da`) lands the same tree, so either path is fine; for a boot already
at `ebd07a3811` the one-commit transfer is
`/tmp/dflash2-logfix-ebd07a3811..dd46c77689.bundle`; nothing else
changed, so keep the same `SPEC=dflash DFLASH_K=4` boot and the same
`~/models/Qwen3.8-Flash-Next-DFlash2` weights.

First-failure suspects from here, most likely first: the draft's sliding-window KV
group against the hybrid page planner; the ring assert `QSA ring capacity 32 must
divide the attention block size 1616` (someone passed d>12);
`_mtp_hidden_buffer`-shaped surprises now that the target runs with `method=dflash`
and the buffer is unallocated; then acceptance collapse, which no boot log reports.

Rollback triggers: any acceptance collapse (window under 3.0 at d=4, since a
mismatched drafter silently accepts almost nothing, upstream #61072), needles
failing, TTFT outside the 66.9 s cold / 13.7k in-rate envelope by more than the
known bands, or pool dropping past 5%.

Measurement set for a dflash-vs-MTP-4 verdict, same order as every prior cert:
needles, `accept_window` tau, C1 fixed-salt tok/s and TTFT, C8, sustained decode,
pool delta. MTP-4 anchors from dev95: cold sustained 207, n7 median 913, window
4.94, pool 5,340,298. Hold d=4 for the headline A/B so the decode query length
(1+4) and the capture lattice match MTP-4 exactly; run d=8 separately and expect
the lattice to differ. Roughly 15 minutes per cell pair, which fits the no-90-min
rule; a full battery only if the first draw is promising.

## VERDICT 2026-12-03: NOT SHIPPED

Boots and is correct under PP=4 (patch proven), but loses everywhere else: -21.7% cold prefill (eager draft), -12.6% decode, KV pool -54% (sliding-window groups), and tau collapses to 2.4-2.9 on chat/agent content vs 4.85+ for MTP-4. Full numbers: benchmark/results.md 2026-12-03 entry. Lab branch dflash2-lab tip dd46c77689 (tree 964fd87bd9) and container ref dflash-lab retained for revisits; production verified back on MTP bb199515da.
