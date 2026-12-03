# DFlash2 drafter on Qwen4Exp (LAB, 2026-12-03)

Feature: replace the MTP-4 head with `incoai/Qwen3.8-Flash-Next-DFlash2`, a
block-diffusion drafter that reads five fused hidden states taken at the target's
hyper-connection boundaries. Patch series:
`experiments/0017-dflash2-support.patch` (7 commits, 405 insertions, 7 deletions,
4 files). Lab branch `dflash2-lab` in `/home/gab/test/wt-dflash`, based on the
certified dev95 tip `bb199515da`. Nothing here is booted on GPU.

Status: CPU-proven at config and unit level, unbooted. The four blockers in
memory `dflash2.md` are all closed on the lab branch. Do not promote on this
evidence; the plan below is what turns it into a measurement.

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
5. `tests/models/qwen4_exp/test_config.py`: 10 new CPU tests (137 s file),
   including one that pins a stage-end tap to bf16 while `hidden_states` goes
   through the int8 hop, which is the proof that patch 8 and the relay do not
   interact.

The AMD copy of `qwen4_exp/model.py` is untouched. Only the nvidia path serves.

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

Passed: the 7-commit series `git am`s onto `bb199515da` to a byte-identical tree;
`tests/models/qwen4_exp/` 161 passed; `tests/v1/spec_decode/` plus
`tests/v1/worker/test_eagle3_aux_hidden_states_pp.py` gives an identical failure
ID list to the base tree (13, all CPU-vs-CUDA-build engine-boot cases);
`tests/test_config.py` likewise at parity. Local `ruff check` and
`ruff format --check` are clean on all four files, and a local mypy run adds no
new error class (one more instance of the `nn.Module`-attribute complaint this
file already has twice). Full engine config builds for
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
with the proven auto-rollback path. Patch 4 is a shared-path change (it gates
hidden-buffer widening) so the MTP-4 boot must be re-certified after the series
lands, not only the dflash boot.

Lines to watch in the boot log, in order:

1. `Resolved architecture: DFlash2DraftModel` for the draft, plus `Overriding
   draft model max model len`.
2. `Using Eagle3 auxiliary layers from config: (6, 16, 26, 36, 46)`. Absent means
   the +1 offset or `dflash_config` did not survive config adaptation.
3. No `does not support dflash with pipeline parallelism` from
   `verify_supports_aux_hidden_states_over_pp`.
4. No `The model did not send aux hidden states [...] to the next PP stage` from
   `relay_aux_hidden_states`, and no `The last PP stage has N aux hidden states
   for M requested layers`. Either one is a tap-ownership bug, not a config
   problem.
5. `kv cache group sizes (...)` unchanged at the 3232 grid, and the pool within a
   few percent of 5,340,298. The draft adds its own KV group; the claim from the
   V100 report is that a sliding-window draft KV is *lighter* than the MTP stack
   (+26% pool), which is directly checkable here.
6. Draft weight load, about 1.2 GB, mostly the 248320 x 2560 embedding.

First-failure suspects, most likely first: the allowlist (`Qwen4Exp speculative
decoding supports` means the series is not applied); the PP relay asserts above;
the ring assert `QSA ring capacity 32 must divide the attention block size 1616`
(someone passed d>12); the draft's sliding-window group against the hybrid page
planner; then `_mtp_hidden_buffer`-shaped surprises now that the target runs with
`method=dflash` and the buffer is unallocated.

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
