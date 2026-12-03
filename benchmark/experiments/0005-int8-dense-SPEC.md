# 0005: int8 dense lane spec (follows 0004 FINDINGS)

Status: design only, written on local CPU. No box operation, no boot, no deploy went into this
file. The campaign it specifies runs later, run by someone else, under OPS-AGENT.md THE RULE.
Inputs read in full: `0004-unsplit-step-FINDINGS.md` (closure memo, session 3 byte arithmetic,
session 4 lottery finding), `0004-unsplit-step-SPEC.md` 1.6, `THEORY.md` section 10 gap 1 plus
both amendments, `GOTCHAS.md`, `OPS-AGENT.md` THE RULE, `results.md` 2588-2815 (the patch 13 arc,
the step anatomy, the W8A16 lane), `results.md` 4114-4238 (the 2026-10-26 incident and the
battery), `tool_call_battery.py`, and the `inference-optimisation` skill
(`references/levers.md`, `references/methodology.md`). Code read at the shipped tree
`bb199515da` (`/home/gab/test/wt-rebase-1202`, branch `qwen38-pp-631cab71e6`,
tree `c76a5004b934ce65f77c42d2b7506f3047f755ca`). All line numbers below are that tree.

One sentence of intent: 0004 closed cadence and closed the byte side at C7 for cuts bought by
removing a call, and it left the int8 dense lane as the last lever that removes bytes inside a
call that stays. This spec designs that lane, and it designs it so that a null result is also
informative about the model `w = B / (g·phi)`.

## 0. Facts every prediction in this file uses

| quantity | value | source |
|---|---:|---|
| cycle wall at C7, cross-night band | 42.23-45.34 ms (median 43.72) | 0004 session 4 1 |
| tokens per cycle at C7 | 30.4-35.0, follows the salt's acceptance | 0004 closure memo |
| split-cycle bytes `B` at C7 | 71.85 GB per cycle, `F` = 2 real calls | 0004 session 4 3 |
| shared read per real call | 9.668 GB = dense 7.484 + heads 2.184 | 0002 census, 0004 session 2 4 |
| per-stream read | 1.830 GB x N streams = 12.81 GB at N = 7 | 0004 session 4 3 |
| expert union term | 0.23596 GB x `sum U`, `U(25)+U(10)` = 168.24 | 0004 session 4 3 |
| in-situ dense read rate `g` per card | 855 GB/s, drift band 796-888 | 0002 amendment, session 2 4 |
| overlap `phi` on the split | 1.867 cards computing | 0002 amendment 3 |
| c1 step, cold 988k | 21.371 GB, 23.43 ms, 207 tok/s, 907 GB/s | THEORY 3.2 |
| rank busy per cycle (r0..r3) | 19.39 / 18.36 / 18.96 / 23.53 ms | 0002, phi numerator |
| single-draw resolution at this shape | nothing below about 7% | 0004 session 4 6 |
| patch 13 (dense int8, 3 quants per layer) | -2.3% of step measured against -12.7% modeled | results.md 2668-2670 |
| where patch 13's points went | GEMM -1.52 ms, copy+elementwise+other +1.10 ms | results.md 2727-2732 |
| W8A16 lane (zero activation quant) | -2.3%, worse than W8A8, and -7.7% prefill | results.md 2787-2795 |

Byte arithmetic that frames the whole campaign. The bf16 dense and head program is 9.668 GB per
real call, so 19.336 GB of the 71.85 GB split cycle, 26.9% of the bytes. Halving all of it at a
fixed `phi` predicts a 13.4% cut in `B` and therefore a 13.4% cut in the cycle wall. At c1 the
same family is 10.49 GB of 21.37 GB, 49% of the step, which is the +32% in THEORY 10 gap 1. The
lane has to be read at both shapes, because the same byte cut is a small n7 effect and a large c1
effect, and only one of them is the production shape.

## 1. Scope decision (this section is the decision, not background)

### 1.1 Wave 1 families, ordered by risk, lowest first

| # | family | bytes per real call | patch today | gate | risk, and why this order |
|---|---|---:|---|---|---|
| 0 | microbench cell only, no boot claim | - | - | - | No quality risk at all. Prices every prediction below before one deploy. |
| 1 | target dense linears, 48 layers | 5.66 of 7.484 GB | exists, patch 7 + patch 8 (`dense_w8a8.py`) | `VLLM_QWEN4EXP_DENSE_W8A8` + `_MIN_M` | Verifier-side. Largest slice, so the biggest signal per unit of risk. The patch and its 28 CPU tests already exist and the format was measured quality-neutral at c1 (results.md 2679-2691). |
| 2 | `lm_head` (248,320 x 2,560, rank 3) | 1.271 GB | none. Patch 7 excludes it by name and by embedding method type | new `VLLM_QWEN4EXP_LMHEAD_W8A8` | Verifier-side and directly in the acceptance path. It is the shape with the least certification history, so it moves second. |
| 3 | draft head, vocab-truncated (rank 3) | 0.913 GB | exists, patch 6 (`mtp.py:103-131, 514-516`) | `VLLM_QWEN4EXP_DRAFT_W8A8` | Draft-side only. It cannot corrupt output (the verifier gates every token, results.md 4127-4131), but it can move acceptance, so it is a rate risk and not a validity risk. Last, because its wall effect is the smallest. |

### 1.1b What patch 7's guards actually claim, replayed on this checkpoint

Replaying `_is_eligible` (`dense_w8a8.py:129-141`) over the checkpoint's own shapes at PP=4, TP=1.
This is the exact wave-1 target set, and it reproduces the boot claim line, which is the check that
the replay is right.

| layer | linear | N x K | MB | claim conditions | eligible |
|---|---|---|---:|---|---|
| GDN, 36 layers | `in_proj_qkvz` | 16384 x 2560 | 83.90 | name, 41.9M elems, K 2560 | yes |
| | `in_proj_ba` | 96 x 2560 | 0.50 | name, 0.25M elems under the 2M floor | no |
| | `out_proj` | 2560 x 6144 | 31.50 | name, 15.7M elems, K 6144 | yes |
| QSA, 12 layers | `qkv_proj` | 13952 x 2560 | 68.10 | name, 35.7M elems | yes |
| | `o_proj` | 2560 x 6144 | 31.50 | name, 15.7M elems | yes |
| | `index_qk_proj` | 1024 x 2560 | 3.30 | name guard excludes the indexer | no |
| shared expert, 48 | `gate_up_proj` | 1280 x 2560 | 6.55 | name, 3.28M elems | yes |
| | `down_proj` | 2560 x 640 | 3.28 | name, K 640 under the 1024 floor | no |
| everything else | hyper-connection, routers, conv1d, norms | - | 1.82 GB total | name guard | no |

Claimed target dense = 36(83.90+31.50+6.55) + 12(68.10+31.50+6.55) = 5.664 GB of the 7.484 GB,
75.7%. That is three GEMMs per layer, which is exactly why every int8 boot on record reads
`39/36/36/33 + MTP 3` (results.md 2645-2646): one claimed GEMM triple per layer across 13, 12, 12
and 11 layers. The walk also runs on the draft module (`mtp.py:540`), so arm 1 claims the MTP
layer's own three eligible GEMMs as well, and arms 2 and 3 add `lm_head` 1.271 GB and the draft
head 0.913 GB.

One accounting caution, because the predictions depend on it. The census buckets dense 7.484 and
head 2.184 (0004 session 2 4) do not decompose the draft layer's own 0.181 GB dense set apart from
the target's, so the split between "arm 1 claims it" and "arm 3 claims it" is inferred, not
measured. Arm 0 and the census boot settle it by measuring the achieved byte delta per rank, and no
prediction here is tightened until it does. On the conservative reading, wave 1 claims 5.664 +
1.271 + 0.913 = 7.848 GB of the 9.668 GB shared read, 81%, and the 1.82 GB that stays bf16 (HC
1.381, `down_proj` 0.157, routers 0.126, conv1d and norms 0.161, `in_proj_ba`, `index_qk_proj`) is
what caps wave 1 below the +32% headline. 4.1b says by how much. Reaching that 1.82 GB means
lowering `_MIN_ELEMS` and `_MIN_K`, which is a different experiment with its own microbench,
because patch 7 benched those two floors as the int8 break-even boundary.

### 1.2 Out of scope for wave 1, with the reason on the record

- Routed experts, 120.81 GB fp8, 8.589 GB of the c1 step. Already fp8, already read at 1212 GB/s
  against a 1330 GB/s ceiling (THEORY 1.2, 9). Grouped int8 loses on this box (patch 7 commit
  message). Nothing to win.
- PLE, 51.19 GB. Already `float8_e4m3fn`, host pinned, gathered over PCIe by rank 0 and never in
  the HBM step budget (GOTCHAS.md 7-15, THEORY 2). Patch 4 already honors fp8 PLE tables.
- QSA index cache and KV, fp8 already. The int8 per-token-head KV lane is dead on measurement:
  2.9 s behind fp8 at 9728 with a 5% smaller pool (TODO.md 197-205), and it carries the stride
  lesson in GOTCHAS.md 55-63. Do not reopen it here.
- Hyper-connection 1.381 GB, routers 0.126 GB, `down_proj` 0.157 GB, `in_proj_ba`, indexer
  projections, norms and conv1d, 1.82 GB of dense total in all. Patch 7's own bench boundary
  excludes them: int8 loses below about 2M weight elements or with K under 1024. Lowering
  `_MIN_ELEMS` is a separate experiment with its own microbench, not a scope creep inside arm 1.

### 1.3 The one-quant-per-layer-input rule, as an acceptance pre-condition

Rule, stated once and enforced before any deploy: **every int8 activation is produced by a kernel
that already has to run.** The block quantizes an activation once at the point where it writes that
activation, and hands the result to every claimed linear that reads it. No claimed linear quantizes
for itself, and none copies to make itself contiguous.

That is a sharper rule than "one quant per layer input," and the sharpening is measured, not
stylistic. Patch 7 claims three GEMMs per layer, and those three read three DIFFERENT tensors:
`in_proj_qkvz` reads the attention block input, `out_proj` reads the gated-norm core output, and
`gate_up_proj` reads the MLP block input. So the count of quantized tensors cannot fall from three
to one, and results.md 2790-2792 already says exactly that when it calls the dedupe-the-quant idea
"already dead because the three claimed GEMMs per layer consume three different tensors." What is
alive, and what the +32% actually depends on, is the other half of the overhead.

The overhead is launches, not bytes. Work the anatomy's own numbers. Patch 13 added 240 launches per
real step (2540 to 2780) and re-spent 1.10 card-ms, so each added launch cost 1.10/240 = 4.58 us of
device time. Now price the quantization traffic itself: an M = 5 activation is 5 x 2560 bf16, so a
quant pass moves 37.5 KiB, which at 855 GB/s is 0.045 us. The fixed cost of the launch is 100 times
the cost of the work. Even at M = 35 the traffic is 0.31 us against the same 4.58 us. So this lane
does not lose to quantizing activations. It loses to launching kernels that do nothing.

That reading is testable, and it is the reason AC5 counts launches instead of estimating them. If
4.58 us is the device-time floor of a near-empty kernel, then launch count is the only lever, and a
cheaper quant kernel buys nothing. If it is not, then the launch count is a proxy and a faster
`scaled_int8_quant` competes with fusion on price. Arm 0 measures both, and AC5 reads the count on
the candidate.

The arithmetic also says what the 240 launches are made of, and it fits without slack. Patch 7 claims
147 GEMMs across the four ranks (39+36+36+33 plus the MTP layer's 3), so 147 quant passes plus 93
staging copies behind `x.contiguous()` is exactly 240. So roughly two claimed layers in three receive
a non-contiguous input at decode, which is the prediction arm 0 checks when it prints
`is_contiguous()` per site.
Dedupe alone removes none of the 147, because the tensors are genuinely different. Fusion into the
producer removes all 240, because `hc_gate_mix` already writes the block input, the gated norm
already writes the `out_proj` input, and `maybe_fused_act_quant` already sits on the activation
output. Each is one kernel that must run anyway, and each can write an int8 twin plus its row scales
for the price of a second output pointer.

The contract and the producers are already in this tree, and the arm does not use them.

| role | site in `bb199515da` | note |
|---|---|---|
| the carrier | `model_executor/layers/fusion/quant_activation.py:22-99` | `QuantizedActivation` (data, scale, orig dtype, orig shape, key), plus `expose_input_quant_key`, `get_input_quant_key`, `as_quantized_activation`. A key mismatch raises, so a mis-wired consumer fails loudly instead of quietly re-quantizing. `flatten()` (`:39-55`) exists so a 3-D producer and a 2-D consumer agree without a copy. |
| the int8 key | `quantization/utils/quant_utils.py:309` `kInt8DynamicTokenSym` | The key already exists and no producer emits it. |
| the hide-the-key guard | `quant_activation.py:80-84`, `layers/linear.py:271` | A consumer that needs bf16 sets `requires_unquantized_input` and the key disappears for everyone. This is what makes the twin safe. |
| consumer pattern to copy | `scaled_mm/ScaledMMLinearKernel.py:103-126` | `as_quantized_activation` first, quantize only when it returns None. |
| the arm as it stands | `nvidia/dense_w8a8.py:108-126` | `apply` calls `ops.scaled_int8_quant(x.contiguous(), ...)` per linear per call. Both halves of that line are the 240 launches. This is the file the rule rewrites. |
| producer, attention block input | `nvidia/ops/hc.py:162 hc_gate_mix`, called from `nvidia/hyperconnection.py:235` inside `GatedResidual.mix` (`:237`) and `combine_and_mix` (`:252`), reached at `nvidia/model.py:335,339` | Fused variants that would each need the same treatment: `hc_up_gate_mix_small_m` (`:222`), `hc_up_gate_mix_triton` (`:229`), `hc_up_gate_mix_tcgen05` (`:223`), `hc_combine_norm` (`:538`). |
| the already-open seam | `qwen_gdn_linear_attn.py:1454-1466,1471-1489` | `forward_cuda` already takes `qkvz_input: QuantizedActivation | None`, and its docstring records that `in_proj_ba` still reads `hidden_states`. The twin lands here rather than in a new hook. |
| producer, gated norm into `out_proj` | `qwen_gdn_linear_attn.py:1396-1403` | The docstring already says the RMSNormGated plus quant pair is eligible for fusion under `fuse_norm_quant`, which is a real pass flag (`compilation/passes/pass_manager.py:191`, `config/vllm.py:329`). |
| producer, MLP block input and act | `nvidia/model.py:357,362,366` into `Qwen4ExpSparseMoeBlock` (`model.py:177`, and `fusion/fused_act_quant.py:268-283`) | `maybe_fused_act_quant` already returns a `QuantizedActivation` when the consumer's key matches. |
| precedent in this tree | `qwen3_next.py:478-491`, `minimax_m3/nvidia/model.py:330`, `:1526` | Both build a `QuantizedActivation` at the producer and guard on `get_input_quant_key`. |
| enable sites | `model.py:868`, `mtp.py:540` | Target and draft. |

Acceptance pre-conditions. AC1 to AC4 are checked on CPU before a bundle is cut, and AC5 is a box read.

- AC1 Zero added launches, per design. Static count over one synthetic block forward at M = 5: the
  int8 path must add no `scaled_int8_quant` launch and no `contiguous` launch for any claimed
  linear whose producer emits a twin. Target 0 against patch 13's 240. Partial credit is scored by
  the residual count, and the residual is priced at 4.58 us per launch through the whole model.
- AC2 One quant per distinct activation. Where two claimed linears do share a tensor, one pass
  serves both. Pin it with a mock recorder.
- AC3 The fallback stays live. The bf16 weight is untouched (`dense_w8a8.py:102-106`), `_MIN_M` and
  every guard still decide before capture (`:160-162`), and any declined batch replays the shipped
  graph unchanged.
- AC4 Mixed consumers are safe. With one bf16-only reader on the same tensor (`in_proj_ba`, the
  router, the indexer) the producer still emits bf16 and the int8 consumer still gets its twin.
  Pin both arms in a test.
- AC5 Box census proves it. On a profiled census boot, launches per real call must sit within 2% of
  the control count, and `copy/memset` plus `elementwise` plus `other` must not grow. Patch 13 was
  +9.4% launches and +1.10 card-ms on those buckets. A candidate that misses AC5 is patch 13 in new
  clothes and gets no timing draw.

## 2. Quality gates, hard pre-conditions for a timing draw

The 2026-10-26 incident is the reason this section exists. The arms went off because production
agent traffic showed malformed tool calls, and the certification that cleared them (needles,
accept-window, corpus floors) never measured qwen3_xml tool-call validity (results.md
4114-4140). Two facts belong on the record before the gates, because they change the risk
framing. First, the rollback was confounded: four levers moved at once and no server-side parse
error was ever found in the log (results.md 4125-4126). Second, the bisect closed on 2026-11-02
without the W8A8 arms: no recurrence on the Python frontend, and the Rust frontend ignores
`structured_outputs_config` and `enable_auto_tool_choice` outright (TODO.md 64-67). So the arms
were never convicted, and they were also never cleared on the axis that mattered. The gates below
clear them or kill them on exactly that axis.

Order on every candidate boot, before any cell that produces a rate:

| # | gate | command | pass |
|---|---|---|---|
| G1 | boot identity | `boot_check` from `0004-session5.sh` | 9728, block 3232, groups line `(3232, 3232, 3232, 3232, 8, 3232)`, `speculative_config=...method='mtp'`, `error_lines=0`, health 200, env lines read from `/proc/<MainPID>/environ`, no `PHASE_ALIGN`, no probe, no profile route |
| G2 | idle gate | `vllm-cell-gate` | running 0 and waiting 0 held, `bg` 0 |
| G3 | tool-call validity | `tool_call_battery.py --salt 152001 --n 3 --min-valid 100 --stream` | 27/27 OK, and every one of the 9 families at 100%. Baselines: 21/21 on the seven-family set (results.md 4156-4161), 27/27 on the nine-family set (results.md 4291). The tool exits non-zero below `--min-valid`, so the runner must treat rc=1 as a stop |
| G4 | deep-context validity | `tool_call_battery.py --only long_context --deep-tokens 650000 --stream --n 1` | 1/1, the regime where the M>=512 dense path engages |
| G5 | prefix-state needles | `prefix_state_check.py`, 3 serial trials plus 4 concurrent sessions | ok=9, bad=0, cold baseline 3/3, exit 0 |
| G6 | acceptance window | `accept_window.py --trials 3`, fixed salt | tau >= 4.6 (OPS-AGENT numbers of record), and one trial below 4.90 recorded raw |
| G7 | values, against a within-boot floor | `logprob_capture.py` on the candidate boot twice and once on the shipped reference, then `quality_diff.py` | top-1 flip excess over the within-boot floor <= +1.0 pp (patch 13 read +0.2 to +0.7, the W8A16 lane +1.2 to +1.6 against floors 8.975% and 9.235%), mean union KL within the pattern of the patch 13 reads, greedy tail exactness within 2 pp of the 39.4% floor |
| G8 | greedy equivalence panel | 24 fixed prompts, `temperature: 0`, `max_tokens: 256`, same request builder as G3, run on the candidate boot and on the shipped reference boot | Report the first differing position per prompt, plus the target top-2 margin there. Zero divergences is the lossless outcome. See the label rule below |
| G9 | prefill non-regression | read from the same boots' cold c1 cell | TTFT within +1.5% of the control median and in-rate within -1.5%. See 5.4 |

G8 cannot be bit-exact for a W8A8 arm. This lane changes the numbers the verifier computes, so a
greedy divergence is a real possibility and not automatically a bug: the skill's methodology note
says to compare logits at the divergence point before calling it a bug, and records a 0.016 nat
top-2 tie as an example of numerics, not error (`references/methodology.md` 33). So the rule is:

- Divergence at a position where the shipped margin is under 0.05 nats, and G3 to G7 all pass,
  and G7 excess within threshold: label the arm `LOSSY-BUT-GATED`, write the count and the
  positions into FINDINGS, and hand the ship decision to the owner.
- Any prompt whose G3 family rate drops, or any G5 miss, or any G7 excess over +1.0 pp, or any
  G8 divergence with a large shipped margin: the arm is dead that night. Do not trade it.

Never ship silently. A W8A8 promotion needs the label in the commit message, the FINDINGS table
row, and an owner decision recorded in TODO.md. If the same axis is later re-examined by an agent
that did not read this section, the absence of a recorded owner decision is the reason to stop.

## 3. Pre-session mandatory: the N-draw re-anchor (session R005-A)

No arm in section 4 runs before this session exists. The reason is measured, not stylistic: four
shipped boots of one tree in one night spanned 20.74% of wall per emitted token, 19.49% of
`sust agg`, 14.77% of `win avg` and 7.11% of plateau cycle ms, and the 2% control-pair gate was
unreachable on every decode-rate column (0004 session 4 1). The predictions in section 4 are 1.9%
to 6.6% at C7, which sit inside every one of those spreads except the tightest column. Three of 0004's five nights came home
void for timing for exactly this reason (sessions 1, 3 and 4 each say so), and each of those
nights spent 55 to 90 box-minutes on draws that decided nothing. This campaign pays that
bill once, up front, and then never again.

### 3.1 Design

- Tree: the counter tip `55caef5ca1` (`unsplit-lab`, child of shipped `bb199515da`, tree
  `2245512fb5`). It is the carrier for every arm in section 4, so the sigma table must be measured
  on it. Boot 1 doubles as the carrier-cost check: read its plateau cycle ms against the
  shipped-tree band 42.23-45.34 ms of record. If boot 1 sits inside the band, the counter carrier
  is free, as session 2 (43.04 ms on its counter boot against 42.73-42.99 controls) and session 4
  (42.98 ms, D1 counter boot) both said. If boot 1 sits more than 1% outside, arms move to plain
  `bb199515da` and the campaign loses the no-op share instrument, accepting that cadence neutrality
  is then argued from `tok/cycle` and the forward rate. Write which branch was taken into FINDINGS.
- Boots: 6, all the same tree, all the shipped launch config, one timing draw per boot. No drop-in
  beyond the tree, no profiler, no probe, no CUPTI window.
- Salt: one fixed salt per shape, reused on every boot, and the same salt family reused by every
  later arm. This is the session 4 6 fix: the same salt on control and arm on separate boots
  cancels the draw and leaves the machine. One boot per salt per cell, so the prefix-cache trap of
  0002 and session 1 (seeds `salt..salt+6` share 6 of 7 prompts) cannot fire.
  Reserved: C7 n7 salt 167401 on all six boots. Cold C1 salt 180901 on all six.
  Bases must stay more than 100 above the 24 h maximum, and the last values used were 167342 and
  180812, so 1674xx and 1809xx are clear.
- Cells per boot: n7 C7 `bench.py --ctx 1000000 --fills 67 --concurrency 7 --decode 4096` on all
  six boots, and the cold C1 `--concurrency 1 --fills 100 --decode 4096` on boots 1, 3 and 5.
  `--decode 4096` is the session 3 rule, unchanged. No standalone `accept_window` run on the
  re-anchor boots: the in-cell `acc win` column is the one that gates, and the standalone tool
  costs a warm 1M prefill per trial. `accept_window --trials 3` runs on every candidate boot, where
  the tau floor of 4.6 is the thing being tested.
- On boot 1 also: the shipped reference for the quality gates, so later nights need only the
  candidate side. Run G3 `tool_call_battery.py --salt 152001 --n 3 --stream`, G4 deep-context
  battery, G5 needles, G8 greedy panel, and the G7 `logprob_capture.py` fingerprint. Store as
  `reference-shipped-<date>/`.

### 3.2 What the session produces, and how a later arm reads it

The output is the sigma table: one JSON object per (shape, metric), holding the six per-boot
values, the median, and a 10,000-resample bootstrap 95% CI of the median. Metrics: plateau cycle
ms, `tok/cycle`, plateau gen tok/s, forwards/s, `win avg`, `sust agg`, TTFT mean, in-rate, cell
wall, `acc len`, `accept_window` mean, `match`, pool tokens, boot seconds.

From that session, `beats controls` means, for every later arm and for the rest of this campaign:

1. `tok/cycle` within 5% of the control median. If it is not, the draw is content-mismatched and
   is read only as a count, per 0004 session 4 6.
2. The arm's plateau cycle ms (C7) or step ms (C1) sits below the control median by more than the
   control's bootstrap CI half-width. That is the whole test, and there is no extra fixed floor
   bolted onto it, because a floor of 3% chosen before the sigma table exists would be a guess
   dressed as a gate. The half-width is read from `sigma.json` on the boot.
3. `win avg`, `sust agg` and ms per emitted token are reported and never gate. They carry the
   acceptance lottery with `r = -0.819` against `tok/cycle`.
4. Counts are unchanged by the re-anchor and stay single-draw usable: residents, preempts, no-op
   share, pool tokens, boot seconds, needles, battery rate, `bg`, `match`.

The table is written to `logs/smoke-container/0005-reanchor/sigma.json` and every arm script reads
its thresholds from that file. No arm script hard-codes a percentage. That is the pre-condition
the brief asks for: every later arm reads its acceptance thresholds from this session's output.

### 3.3 Budget, and what does not fit in it

Cell and deploy times are the recorded ones: deploy 185-192 s, n7 C7 cell wall 347-364 s, cold C1
cell wall 88 s, C11 cell wall 333 s, artifact write and status 40 s.

| fire | boots | per boot | box-min |
|---|---:|---|---:|
| R005-A, the C7 and C1 sigma | 6 | 190 + 355 C7 + 40, plus C1 88 s on three of them | 62 |
| R005-A2, shipped reference for G3 to G8 | 1 | 190 + battery 300 + deep battery 260 + needles 250 + greedy panel 180 + logprob capture 300 | 25 |
| R005-B, the C11 sigma on the arm-B launcher config | 3 | 190 + 333 + 40 | 19 |

R005-A is 62 min and fits one night with the 90-minute ceiling. R005-A2 and R005-B are separate
fires, and the recommended first night is R005-A plus R005-B (81 min), with the reference fire the
night before arm 0. So the re-anchor costs about 106 box-minutes in total across two nights,
against the brief's ~60, and the difference is the C11 leg plus the reference boot: the brief's
figure covers the six C7 boots, which is where it lands (62 min).

No arm reads a C11 threshold before R005-B exists, and no arm reads a quality floor before
R005-A2 exists. The C11 sigma matters to this campaign only as the shape the int8 lane is most
worth at (four real calls per cycle instead of two, so the shared family is 38.7 GB of the cycle
rather than 19.3), and it is a capacity decision owned by arm B, not by this lane.

## 4. Arm ladder

One change per boot. Each arm runs its own control pair on its own boots, judged against the
R005-A thresholds rather than against a stale band. Each arm is one commit on the counter tree.

### 4.0 Lineage decision: the counter tree, argued

Arms branch from `55caef5ca1`, not from plain `bb199515da`. The reasons:

- An int8 arm's real risk is that it moves content, and content moves `tok/cycle`. The only
  profiler-free instrument that reports the dispatched-call rate, the token-bearing-call rate and
  the no-op share on the same boot as the draw is `vllm:zero_token_steps_total`, and it exists
  only on the counter tree (0004 session 2 3). On plain trees the cycle wall is inferred from
  two forwards per cycle, which is an assumption about the cadence, and the cadence is exactly
  what must be shown unchanged.
- The AC5 launch census and the dense-family ms read need a census boot. A census boot is already
  a counter-plus-probe boot, so the carrier is the same tree either way.
- The carrier is measured free. Counter boot B4 read 43.04 ms against controls at 42.73-42.99 ms,
  with pool 5,340,298 unchanged and boot 188 s (0004 session 2 4). D1's counter boot read 42.98 ms
  at 93.1 calls/s against 92.94 unpatched (session 4 4).
- Both arms and controls sit on the counter tree, so the counter cancels in every comparison. The
  shipped tree stays production and is booted once per session as the restore and the anchor.

The one thing the counter tree does not give is the final artifact: a ship candidate must be
re-run once on plain `bb199515da` plus the arm commit, because that pair is what production would
serve. That is a confirmation boot, not an arm.

### 4.0b The CUPTI-OFF rule

No timing draw shares a boot with a profiler window. The torch profiler reads 46.72 ms per cycle
inside its own window against 43.04 ms measured on the same boot by the counter, +8.6%, and its
export stall costs about 7.5% of `win avg` (0004 session 2 4, THEORY amendment 6). Consequences,
fixed for this campaign:

- Timing boots: no `PROF`, no `/start_profile`, `profile_route_lines=0` asserted by `boot_check`.
- Census boots: the counter gives the cadence without CUPTI. The probe (drain period 31,
  `DUMP_EVERY` 16) gives U. Both are measured cheap.
- If AC5 needs kernel launch counts or per-family GEMM ms, that is a CUPTI boot, and it carries no
  timing claim at all. Its numbers feed the model, not the verdict.

### 4.1 The model, and the one number that validates it

Method. The wall time of a byte family is `bytes / (g·phi)`, and its int8 saving is
`bytes / (g·phi) x (1 - 1/r)`, minus the quant overhead. Inputs, all measured:

| input | value | source |
|---|---:|---|
| `g·phi` at C7 | 855 GB/s x 1.867 = 1.5963 GB per wall-ms | 0002 amendment 3, THEORY amendment 3 |
| baseline cycle `w` | 43.72 ms median (band 42.23-45.34) | 0004 session 4 1 |
| `phi` | 1.867 cards computing on the split cadence | 0002 amendment 3 |
| single-stream rate at c1 | 0.9121 GB per ms, `phi` about 1.005 | THEORY 3.2, 0002 amendment 3 |
| claimed dense per real call | 5.664 GB, from the 1.1b replay | 1.1b |
| `lm_head`, draft head per real call | 1.271 GB, 0.913 GB | THEORY 2, 0004 session 2 4 census split |
| kernel ratio `r` | 1.19-1.50 on the dense shapes at M = 5, 1.39-1.67 on the head shapes | results.md 2598-2608, patch 6 |
| cost of one added launch | 1.10 card-ms / 240 added launches = 4.58 us of device time | results.md 2727-2732 |

Validation, which is why this model is used instead of the 11-14 one. Feed it patch 13's own shape:
147 claimed GEMMs at three quant passes plus their staging copies, 240 added launches, `r` = 1.40 on
the dense family at c1. It predicts a GEMM drop of `5.664 / 0.855 x (1 - 1/1.4) = 1.89` card-ms
against the 1.52 the anatomy measured, and a net of `1.89 - 1.10 = 0.79` card-ms, which is -2.9% of
the 26.89 ms compute sum against the recorded -2.8%. On the step it predicts -3.4% against the
measured -2.3% by rate and -2.8% by anatomy. The model lands on the failed attempt to within a few
tenths of a point. The +32% and -12.7% figures were the same model with the overhead term silently
set to zero.

That is also the answer to the question 0004 left open. The gap between -12.7% modeled and -2.3%
measured was never a mystery about how much of the step the claimed layers occupy. The model now
says the GEMM term is 1.89 card-ms and the overhead is 1.10 of it, and the anatomy independently
counted 1.52 and 1.10. Overhead is 58% of the prize. Design it away and the prize is most of the
GEMM term.

### 4.1b Three designs, three predictions, and the one that pays

The overhead term is a design choice, not a constant, so the ladder is specified as three tiers and
the arm must state which one it builds. Launch counts are per real step summed over the four ranks,
which is the unit the anatomy used.

| tier | design | added launches | patch 13 net, `r` = 1.40 |
|---|---|---:|---|
| T0 | one `scaled_int8_quant` plus one `contiguous` per claimed GEMM. The 11-14 attempt | 240 | -1.9% of the C7 cycle, -2.9% of the c1 step |
| T1 | one quant per distinct activation tensor, no staging copies. The literal "one per layer input" reading | 147 | -3.0%, -4.7% |
| T2 | the twin emitted by the kernel that already writes the tensor. Zero added launches | 0 | -4.6%, -7.6% |

T2 is the requirement in 1.3 and the only tier this campaign will recommend shipping. T0 is
pre-registered as a predicted non-result: if a candidate reaches T0's numbers, it did not change
anything that mattered, and the FINDINGS row says so in those words rather than calling it a small win. The
spread between the tiers, 1.9% to 4.6% at C7, is roughly the whole width of the re-anchored control
band, which is the reason arm 0 exists before arm 1 and not after it.

### 4.2 Arm table

Predictions are at `r` = 1.40 on dense and 1.45 and 1.50 on the two heads, tier T2. The `r` bracket
1.19 to 1.50 is quoted for arm 1 and applies to all three. Every number is relative to the control
median that R005-A produces, never to a figure in this file.

| arm | change | env | lineage | C7 `dw` | C7 `w` | c1 `dstep`, rate | verdict rule |
|---|---|---|---|---|---:|---|---|
| 0 | standalone graph-replay microbench of the T2 variant at the served row classes (5, 10, 15, 25, 35) plus `is_contiguous()` per claimed site. One card, no deploy, no boot | none | none | prices `r` and the tier | - | - | runs first. Its output sets every number below. NO-GO sits here too (6.4) |
| 1 | target dense linears to W8A8 at T2 | `VLLM_QWEN4EXP_DENSE_W8A8=1`, `_MIN_M=1` | `55caef5ca1` plus the 1.3 rewrite | -2.03 ms, -4.6% (-2.6% to -5.4% on `r` = 1.19 to 1.50) | 41.69 ms | -7.6% step, +8.2% rate | beats controls per 3.2 on plateau cycle ms at matched `tok/cycle`. c1 supports, it does not decide |
| 2 | arm 1 plus `lm_head` | plus `VLLM_QWEN4EXP_LMHEAD_W8A8=1` | arm 1 plus one commit | -2.52 ms, -5.8% | 41.20 ms | -9.4% step, +10.4% rate | only if arm 1 cleared. G7 and G8 carry this arm, because it moves verifier logits directly |
| 3 | arm 2 plus the vocab-truncated draft head | plus `VLLM_QWEN4EXP_DRAFT_W8A8=1` | arm 2 plus one commit | -2.90 ms, -6.6% | 40.82 ms | -10.8% step, +12.2% rate | the increment is 0.39 ms at C7, inside one draw's resolution. Propose it only with arms 1 and 2 already cleared, and expect to decide it on acceptance and pool cost |

Worked arithmetic for arm 1, so every number can be checked without re-deriving the model. The
claimed dense family is read once per real call and the cycle holds two real calls, so it costs
`2 x 5.664 / 1.5963 = 7.10` ms of the 43.72 ms wall. At `r` = 1.40 that becomes 5.07 ms, a saving of
2.03 ms, and at T2 nothing is given back. Predicted cycle 41.69 ms, -4.6%. `tok/cycle` is unchanged
by design, so at a matched 35-token cycle plateau gen rises from 801 to 839 tok/s. At `r` = 1.19
the same arithmetic gives -1.13 ms, -2.6%, which sits inside the control cloud and makes arm 1 a
null, and that is the outcome arm 0 exists to rule out before a deploy. At c1 the family is `5.664 / 0.9121 = 6.21` ms of the 23.43 ms step, and T2 saves 0.47 ms of it,
which is -7.6% of the step and +8.2% on rate.

Arm 2 adds `lm_head`: `2 x 1.271 / 1.5963 = 1.59` ms of cycle, saving 0.49 ms at `r` = 1.45.
Cumulative -2.52 ms, -5.8%, and at c1 -9.4% of step, +10.4% on rate. `lm_head` is rank 3 only, and
rank 3 is already the busy card at 23.53 ms against 18.36 to 19.39, so 5.5 bounds how much of that
0.49 ms converts.

Arm 3 adds the draft head: `2 x 0.913 / 1.5963 = 1.14` ms, saving 0.38 ms at `r` = 1.50. Cumulative
-2.90 ms, -6.6%, and at c1 -10.8% of step, +12.2% on rate. Patch 6 measured this head at 1.39-1.67x,
the best ratio in the lane, and it is still the smallest prize, because it is 0.913 GB of a 71.85 GB
cycle.

Two cautions on the whole table. First, the tiers and the `r` bracket overlap in magnitude, so a
result that lands between the T1 and T2 rows does not by itself say which of the two explanations is
right, and AC5 is what separates them. Second, at the byte-ideal `r` = 2.0 the arms read -8.1%, -9.9%
and -11.2% at C7, so the CUTLASS ratio, not the byte count, is the binding constraint on this lane.
5.2 goes after exactly that.

### 4.2b Why C11 is the shape this lane is really for, and why it stays unquantified

The dense and head family is paid once per real call. At C7 that is two calls per cycle, so the
family is 19.34 GB of the 71.85 GB cycle. At eleven residents all four calls in the cycle carry
work (0004 session 5 3: no-op share 0.021, 87.5 token-bearing steps/s against 46.2 at seven
streams, same 44.77 ms cycle), so the family is 38.67 GB per cycle. The byte cut is worth twice as
many cycles per emitted batch there. Two terms block a number: `sum U` at C11 has never been
counted, and `phi` there is unknown, with four busy calls against the 1.867 of the split cycle. So
the prediction for the C11 shape stays directional until R005-B runs, and this campaign's verdict
is written at C7. If arm 1 clears at C7, a C11 confirmation is the first thing the next spec asks
for, and it is where the concurrency decision and the byte decision meet.

### 4.2c Why the campaign predicts 6.7% and the brief says 32%

The +32% in the 0004 closure memo and in THEORY 10 gap 1 is the c1 byte-count ceiling for halving
all 10.49 GB of bf16 dense and head weight with no overhead at all. Three assumptions sit under it,
and this file prices each one.

| assumption | the measured value | effect on the prediction |
|---|---|---|
| all 10.49 GB is in scope | patch 7's own guards claim 7.85 GB of it: dense 5.664, `lm_head` 1.271, draft head 0.913. Hyper-connection 1.381 GB, `down_proj` 0.157, routers 0.126 and conv1d and norms 0.161 stay bf16, because int8 lost below 2M weight elements or K under 1024 in the 2026-10-22 bench | caps the c1 ceiling at +12.2% instead of +32% even at T2 and `r` = 1.40, and at +22.5% at `r` = 2.0 |
| bytes halve, so time halves | the shippable kernel ratio is 1.19-1.50x, not 2.0x. cuBLASLt int8 reached 2.20-2.33x on the same shapes and vLLM exposes no small-M binding for it | the ceiling at C7 is -6.6% at `r` = 1.40 and -11.2% at the ideal `r` = 2.0 |
| zero re-spent overhead | patch 13 re-spent 1.10 of 1.52 card-ms. 1.10 ms of 240 launches at 4.58 us each, against 37.5 KiB of actual quant traffic at 0.045 us per call | T0 loses 58% of the prize, T2 is designed to lose none of it |

So the number this campaign is trying to beat is not 32%. At c1 it is +12.2% for arm 3 at T2, and at
C7, the production shape, it is -6.6% of the cycle wall. Those are the pre-registered targets, and
the gap between them and the headline is now attributed to three named quantities rather than left
as measurement noise. Reaching the rest needs two things this spec does not attempt: a small-M
cuBLASLt int8 binding, and a re-bench of the 2M-element and K-1024 floors to bring hyper-connection
into scope. Both are wave 2, both are listed in 6.4, and neither is a reason to soften arm 1.

### 4.3 Per-boot procedure, identical for every arm

1. `pre.txt`: record `cat state/last_good`, the bootmark, the pool line, the 24 h salt maximum.
2. `fetch_bundle`, then verify head and tree against this file before the first deploy.
3. Deploy the arm tree, write the env drop-in, `daemon-reload`, boot, `boot_check` (G1), and read
   the claim line: `Dense bf16 linears scored as W8A8 int8 via CUTLASS from batch M=1: 39 of ...`
   on all four ranks, at the same counts as the certified boot (`39/36/36/33 + MTP 3`). A wrong
   count means the eligibility moved, and the arm is not the arm.
4. G2 idle gate, then G3 to G8 on the candidate boot. Any failure: no timing draw, restore, end.
5. Timing: C7 draw, then C1 draw, then `accept_window`. One draw each, no retries in the same boot.
6. `emit_row`, write `rows.tsv`, tar and fetch, `st` the arm verdict against `sigma.json`.
7. Remove the drop-in, `daemon-reload`, deploy `state/last_good` by sha (never `rollback`,
   OPS-AGENT promotion trap), full boot verify, health 200.

Abort a boot at: boot over 400 s, unit failed, any ERROR or Traceback after the banner, pool move
worse than -0.5%, bootmark change inside a cell, `bg` non-zero, `preempt` non-zero, `acc len`
under 4.6 on the arm's own cell. `match` is never an abort: it drew 71 to 100 across one tree in
one night (0004 session 4 2, session 5 6.4) and it is content. The content gate is the
`tok/cycle` match in 3.2, and an unmatched draw is demoted to a count, not deleted.

## 5. Risks

### 5.1 The elephant: 0004 already showed that bytes per cycle and the wall come apart

Session 3 removed 20.6 GB per cycle at C7 by construction, the largest union cut available, and the
wall rose from 42.02-46.04 to 46.05-47.84 ms. The recorded reading is that the two real calls per
cycle are where the four cards overlap, so cutting bytes by cutting a call cuts the overlap that
was paying for them (0004 session 3 4, THEORY amendment 3). That result does not transfer to this
lane, and the argument fits in one line: arm 1 removes bytes inside a call that still happens. `F` stays 2, the cadence stays 4 calls, the no-op share stays 0.500, and the
dense family is read by every card on every real call regardless of which phase class it serves.
So `phi` has no reason to fall, and the prediction `dw = w x dB/B` at fixed `g·phi` stands.

The risk is that this reasoning is wrong, and this campaign is the cheapest way to find out. It is
also the cleanest falsification of the byte model available, because it changes a term that the
model says is on the wall and that arm C cannot reach. Pre-register both outcomes now:

- Arm 1 lands at or below its predicted band with the counters showing the cadence unmoved: the
  byte model holds for weight bytes at C7, and THEORY gap 1 becomes a real, bankable lever.
- Arm 1 lands inside the re-anchored control band while AC5 confirms the overhead is gone and the
  launch count did not grow: then the wall is not set by weight bytes at C7 either, `w = B/(g·phi)`
  is dead at this shape for every byte lever, and THEORY section 10 gap 1 and gap 3 close together.
  That is a large negative result, it is worth 45 box-minutes, and it is written down here so that
  nobody later reads a flat arm as a failed experiment rather than an answered question.

One measured fact keeps the optimism modest: the union probe, the counter and the profiler all sat
inside 0.5% of the plateau, and the byte model still missed arm C by 43 to 67%. The model is
trustable for a term only when that term is what the arm changes.

### 5.2 The prediction is only as good as `r`, and `r` is measured under graphs at shapes the arm does not serve

The whole ladder rests on the graph-replay table at results.md 2598-2608: 1.19-1.50x at M = 5 on
five shapes, which is the source of `r` = 1.4. Four problems.

- Eager inverts it. The same two arms timed eagerly lose on four of six shapes, because
  `scaled_int8_quant` costs about 20 us of launch overhead against a 16 to 54 us GEMM. So any
  local, no-GPU, or eager measurement of this lane is worthless (results.md 2610-2615).
- Two shapes are below parity at the M = 40 bucket: `out_proj` 0.92x and `o_proj` 0.82x. The
  captured decode lattice here runs `[1..8]` requests, so 40 rows is served at C8, and 60 rows
  would be C12 with the arm-B grid. At C7 the arm serves the 10-row and 25-row classes, which were
  never benched as such.
- CUTLASS is not the ceiling. cuBLASLt int8 reached 2.20-2.33x on the same shapes, and vLLM exposes
  no small-M cuBLASLt int8 binding because `torch._int_mm` refuses M at or below 16 and stores int32
  behind a separate scale pass (patch 8 message). So the lane ships a 1.4x kernel on a die that can
  do 2.3x, and the 32% headline assumes closer to 2x on the byte count.
- Kernel library matters. The dense bf16 path here is `F.linear` through cuBLAS, and the MoE experts
  run through humming (`--moe-backend humming`, results.md 5919, 1212 GB/s at 91% of ceiling). The
  int8 arm replaces neither the humming path nor the low-latency cute-dsl plans, which have no
  sm_80 entries at all (`low_latency_gemm.py:432-439`). So arm 0 must report achieved GB/s per
  shape, not only the ratio, or a ratio against a starved bf16 GEMM will read like a win.

Mitigation is arm 0, and it is a box cell, not a local one. There is no GPU on this host, so the
microbench runs on the serving box: standalone script, one card, endpoint quiescent through
`vllm-cell-gate`, each arm captured into a CUDA graph, min of 6 rounds of 20 replays, at the row
classes the campaign will actually serve (5, 10, 15, 25, 35) and at both 1 and 3 quant passes per
layer. Cost about 15 min of box time, no deploy, no boot. It produces `r`, the per-pass cost, and
the achieved rate, and section 4's table is re-cut from those three numbers before the first arm
night. NO-GO sits on arm 0 as well as on arm 1 (6.3).

### 5.3 Scale and staging overhead is the failure mode that already killed this lane once

This is the failure that already killed the lane once, and 1.3 is the design answer to it. Patch 13
saved 1.52 card-ms of GEMM and re-spent 1.10 card-ms in `copy/memset`, `elementwise` and `other`,
with launches per real step up from 2540 to 2780 (results.md 2727-2732). Two reads of those numbers
set the rewrite order.

- The 240 added launches break into 147 quant passes, one per claimed GEMM, and 93 staging copies
  behind `x.contiguous()`. At 4.58 us per launch the copies alone are 0.43 card-ms, 38% of the
  re-spend, and they buy nothing. Removing them is T1 and it is a change inside
  `dense_w8a8.py:122-123`.
- The quantization work is not the cost, so removing passes alone does not win much. An M = 5
  activation is 37.5 KiB, and a quant pass moves it at 855 GB/s in 0.045 us, against the 4.58 us the
  launch itself costs. Even the largest decode class here, 35 rows, moves 262 KiB in 0.31 us. The
  lane loses to kernel count, not to activation traffic, which is why the prize is T2, where the twin
  is emitted by a kernel that already runs and adds no launch at all.

Three hazards the record already prices.

- Eager measurement inverts the ranking, so no part of this lane is judged off a graph. The same
  two arms timed eagerly lose on four of six shapes, because roughly 20 us of eager launch overhead
  on `scaled_int8_quant` dwarfs a 16 to 54 us bf16 GEMM, and replay removes it (results.md
  2610-2615).
- Strides, not stand-ins. The int8 QSA lane lost 4.9x for a week because a packed cell produced a
  520-byte stride that failed Triton's divisible-by-16 specialization, and only a whole-step trace
  with production strides found it (GOTCHAS.md 55-63). `out_proj` is fed
  `core_attn_out.flatten(-2)` (`qwen_gdn_linear_attn.py:1402`) from a 3-D tensor, which is exactly
  the family that returns a non-contiguous view, so `x.is_contiguous()` has to be printed per claimed
  site on the box. Nobody has printed it yet, and the answer decides whether T1 is a two-line change
  or a producer rewrite.
- Scale traffic is not a risk at decode size, and that is worth stating because the previous int8 lane
  on this box died on it. Its cost was two per-token fp32 scale gathers per token-head across a
  988k-token context, inherent to that design, unfixable by any tile (results.md 3995-4006). This
  lane's activation scale is M fp32 values, 20 bytes at M = 5.

### 5.4 The compute-bound contradiction at results.md:399, reconciled, plus the prefill gate

results.md 395-399 records that returning four masked SMs (70 to 74) left prefill and TTFT flat,
and draws the rule: "compute-bound phases gain nothing measurable" when the 200 W cap binds. Read
carefully, that entry is about adding compute capacity at fixed power, not about removing bytes,
and the two differ in kind:

- Decode is a bandwidth regime. The step is weight reads, `phi` is 1.867 and each card streams at
  855-880 GB/s in situ. Halving bytes in a bandwidth-bound phase shortens it, and no power argument
  objects, because the memory clock is flat at 1728 MHz in every state (THEORY 1.1) and bytes cut
  memory energy rather than adding compute.
- Prefill is a compute regime, and int8 helps it for a different reason: it doubles the tensor-core
  rate, so it adds effective FLOPs at fixed power. THEORY 5 prices the ceiling at 35,962 tok/s with
  the dense lane at the autotuned int8 rate against 19,638 at bf16, and patch 8 measured cold 1M
  TTFT 90.4 to 85.4 s with +6% in-tps at M at or above 512 (THEORY 10 gap 3, README patch 8 row).
  The contradiction dissolves once the two levers are named separately, but it is the reason a
  prefill non-regression gate belongs in the ladder rather than in a footnote.

The gate, G9: the cold C1 cell on the candidate boot must read TTFT within +1.5% of the control
median and in-rate within -1.5%, and the C7 cell's in-rate must not fall outside the arm's own
control bracket. A prefill regression is a real stop, and the lane has one on record from exactly
this axis: the W8A16 dense lane read TTFT 44.2 s against 40.2 s (+10%) and in-tps -7.7%, because
Marlin weight-only dequant costs prefill (results.md 2793-2795). That is what a byte cut that moves
work into the wrong kernel looks like, and it is the failure mode this gate is built to catch.

### 5.5 The `1/phi` averaging is wrong for rank-3 families

`lm_head` and the draft head live on rank 3 only, and rank 3 is already the busiest card at 23.53 ms
against 18.36 to 19.39 ms on the other three (0002, the `phi` numerator). Dividing its bytes by
`g·phi` assumes the whole machine is the bottleneck at once. If rank 3 is the critical path within
the cycle, an arm 2 byte cut converts closer to `1/g` than to `1/(g·phi)`. On the head family
that factor is `phi` = 1.867, so `lm_head` saves 0.92 ms of the cycle instead of 0.48, and arm 2's
prediction ranges from -4.7% to -5.7% rather than sitting on a point. The dense family is spread
over all four ranks, so its averaging is not in question. This cuts both ways: if the pipeline
stalls on another rank, arm 2 buys nothing. The read that settles it is on the census boot: per-rank busy time against the
cycle wall, per rank, on the candidate. Record it, and do not re-fit the prediction to the measurement.

### 5.6 CUDA graph and allocation risk from the one-quant rewrite

The floor is read once at enable time because "a CUDA graph bakes whichever branch it captures"
(`dense_w8a8.py:160-162`), so a dynamic decision inside `apply` breaks capture. The rewrite must
keep the branch static. Two specific hazards:

- `x.contiguous()` inside `apply` (the line AC2 removes) allocates during capture. If the block
  input is already contiguous the call is free, and nobody has measured whether the hyper-connection
  mix output is contiguous. Arm 0 must print `x.is_contiguous()` per claimed site, on the box, at
  the served row classes. This is the cheapest way to find out whether the staging copy is a bug or
  a non-issue, and patch 13's `copy/memset` category rose 0.36 ms, which suggests it is a bug.
- A shared activation is a lifetime question. If the block-input quant is produced once and read by
  three consumers, the int8 tensor must stay alive across the core-attention op and the
  `combine_and_mix`, and the graph must not reuse its buffer under a live reader. The tree's own
  pattern for this is `QuantizedActivation.weak_ref()` for graph replay
  (`quant_activation.py:57-64`), so copy it rather than inventing a scheme.

### 5.7 Pairing risk: the draft is trained bf16 and `lm_head` sits on the logits path

Arm 2 changes the verifier's logits computation for the whole vocabulary. The draft head that
proposes was trained against the bf16 head, so a quantized target head shifts which proposals get
accepted, which moves acceptance, and acceptance moves every rate column. Patch 13 already showed
the size of the effect on a smaller change: the third cell accepted 4.70 where the control accepted
4.85 on the identical prompt, and the record calls it "the int8 logits steering the greedy path
elsewhere rather than a machine change" (results.md 2748-2751). Three gates cover it, and each
covers a different half:

- G6 `accept_window` tau at or above 4.6 on the candidate boot, and `acc` and `match` printed
  beside every rate. A rate win with a tau drop is not a win.
- G7 values floor, run against a within-boot floor captured on the same boot. The lane has floors
  on record (8.975% and 9.235% top-1 flips) precisely so a quantization shift is read as an excess,
  not as an absolute.
- G5 needles and G3 battery cover the structured-output and resumed-state surface that G7 cannot
  see, which is the surface that went wrong on 2026-10-26.
Arm 3 is the reverse case: the draft head cannot corrupt output at all, because the verifier gates
every token (results.md 4127-4131), so it is judged on acceptance and speed only. That asymmetry is
why `lm_head` is arm 2 and the draft head is arm 3, despite the draft head being the better-measured
kernel (1.39-1.67x, patch 6).

### 5.8 The 10-26 failure mode, named, and what closes it

What happened, from results.md 4114-4140: the owner saw an abnormal rate of tool-call errors on
live agent traffic and rolled back four levers at once (`DRAFT_W8A8` off, `DENSE_W8A8` off,
`DENSE_W8A8_MIN_M` 0, PLE back to pinned host RAM). No server-side parse error existed in the log,
and the rollback is confounded. The reasoning then ran: draft-side quantization cannot mechanically
produce a malformed call, because the verifier gates every token, so the lead suspect was the
verifier-side `DENSE_W8A8` arm, whose dense linears score as int8 at prefill sizes and, with the
MIN_M arm, at decode sizes too. The specific gap named in the record is that the arm's quality
gates (needles, accept-window, corpus floors) "never included qwen3_xml tool-call validity", so a
grammar drift invisible to those gates was the leading hypothesis (results.md 4132-4136).
What has happened since, and it changes the frame. The closure is recorded in the results entry for
the 2026-11-02 rebase, in the owner's words (results.md 4413-4417):

    Tool-call investigation CLOSED per owner: since the 10-30 switch to the Python frontend no
    tool-call errors recurred; most likely the Rust frontend (already known to ignore
    structured_outputs_config and enable_auto_tool_choice). The W8A8 arms stay off as posture, not
    as suspects.

So the lane is off by posture. It is not off by evidence, and it was never cleared on the axis the
incident named either. Two consequences for this spec. The burden is a quality demonstration, not the
rebuttal of a finding, which is why the gates are ordered before timing rather than after it. And the
sentence "stays off as posture" is the thing an owner has to be asked to change, so the FINDINGS row
for any passing arm must quote it and state which evidence now supersedes it. The 27/27 battery on
the certified config and zero production errors since the rollback are also on record
(results.md 4291), and the battery post-dates the incident: results.md 4309-4311 says plainly that
nothing in it spoke to the W8A8 arms. This campaign is the first time those two things meet.

Two things make recurrence unlikely here rather than merely unobserved:

1. G3 and G4 run the battery on the candidate boot before any timing, at nine families, with
   `--min-valid 100` as a hard stop and a per-family table so a drop localizes. The battery was
   built for exactly this and has never been run against a dense int8 decode arm: results.md 4206
   and 4308-4311 both say the battery post-dates the rollback and that nothing in it speaks to the
   W8A8 arms.
2. The T2 design shrinks the number of places where the int8 numerics are decided. Patch 13 decided
   them independently at 147 call sites, each with its own pass and possibly its own staging copy,
   so a scale or a stride bug had 147 chances per step to make the decode path disagree with the
   prefill path. One producer per activation tensor reduces that to one decision per tensor per
   block, and it makes the disagreement impossible to hide between call sites. The battery covers
   whatever residual remains, which is what it is for.

### 5.9 Pool, and the small risks worth one line each

- The int8 cache lives beside the bf16 weight and costs about one extra byte per dense element,
  about 0.2 GB per stage (patch 7 message), measured at -0.12% of pool on the patch 13 boot and
  -2.5% on the README patch 8 row. The gate is a pool move no worse than -0.5% and a boot under
  400 s.
- Acceptance of the shipped draft path is 98% of the MTP-4 maximum (THEORY 9), so the draft arm has
  almost no room to gain and visible room to lose. Read arm 3 as a cost, not a prize.
- Batch-invariant mode disables the arm by design (`dense_w8a8.py:148-150`). Production does not run
  it, and `boot_check` asserts that.

## 6. Budget, salts, scripts, and the pre-registered call

### 6.1 Box time per night, ceiling 90 min including boots

| session | boots | content | box-min |
|---|---:|---|---:|
| R005-A | 6 | re-anchor, C7 on all six, C1 on three | 62 |
| R005-A2 | 1 | shipped reference for G3 to G8 | 25 |
| R005-B | 3 | C11 sigma on the arm-B launcher config | 19 |
| Arm 0 | 0 | one-quant graph-replay microbench, standalone harness, endpoint idle and `bg` 0 | 15 |
| Arm 1 | 3 | control, candidate, control, each one draw, gates G1 to G9 on the candidate | 45 |
| Arm 2 | 3 | as arm 1 | 45 |
| Arm 3 | 3 | as arm 1 | 45 |
| Confirmation | 2 | winner on plain `bb199515da`, plus a repeat draw | 40 |

Two fires per night at most, each fire wrapped by an exit trap that restores production. Each arm
night leaves 45 min of slack for one retry at the next salt, and a retry is census-only in the
style of 0004, never a second timing draw on one boot.

### 6.2 Salt reservation, reserved now for the whole campaign

| block | use | first | last |
|---|---|---:|---:|
| 1674xx | C7 n7 timing, all arms and controls | 167401 | 167470 |
| 1809xx | cold C1 cells and C11 cells | 180901 | 180940 |
| 1675xx | reserved, only if the campaign outlives 1674xx | - | - |

Fixed values, reused boot after boot inside a session, which is the point of the re-anchor: C7
167401, C1 180901, C11 180911. The battery keeps its calibration salt 152001 by design, so battery
rates are comparable with the 21/21 and 27/27 records (results.md 4285-4286). Every fire reads the
24 h maximum from the box log before choosing, and takes the next base 100 clear of it if any of
these numbers is already spent.

### 6.3 Skeleton reuse, newest pattern first

`0004-session5.sh` is the newest pattern and is the base. It contributes, by function name:
`bootmark`, `snap`, `idle_gate`, `post_banner_slice`, `boot_check`, `gate`, `serve_backup`,
`serve_restore`, `dropin_remove`, `deploy`, `pool_watch`, `plateau_read`, `residency`, `_watch`,
`cycle_ms`, `cadence_note`, `emit_row`, `_cell`, `accept_window`, `needles`, `fetch_bundle`,
`restore`, `on_exit`, `rows_header`, and the `--selftest` / `--cellstub` / `--boots <list>` mode
trio. Take from the earlier sessions as well:

- `0004-session4.sh`: the void-guard pattern that refuses an arm verdict while the control cloud is
  open, the c1-shape argument to `census` (`ONE-STREAM-AS-EXPECTED`), and the split-`local`
  discipline that session 3 7.1 made a rule.
- `0004-session3.sh`: the correctness-triple block (needles, cold c1, in-cell columns) and the
  `align_env_lines` isolation read, generalized to a `quant_env_lines` read of
  `/proc/<MainPID>/environ` for the three int8 variables.
- `0004-session2.sh`: the counter and drain plumbing, and the cellstub pattern that exercises the
  real `fetch_probe_dumps` against fake files.
- `0004-session4-analyze.py` and `0004-session5-analyze.py`: the plateau integrator that replaces
  the max-order-statistic read, and the argmax residency histogram.
Add, and it does not exist yet: `battery` and `deep_battery` cell wrappers around
`tool_call_battery.py` with a per-family parse, a `greedy_panel` step over fixed prompts at
temperature 0, a `logprob_capture` plus `quality_diff` pair with a stored within-boot floor, and a
`sigma_read` step that loads `sigma.json` and prints the thresholds it is applying on every arm row.

### 6.4 GO / NO-GO, pre-registered now, before any number exists

Recommend shipping, in this order of preference, if:

- arm 1 clears its control pair on plateau cycle ms at matched `tok/cycle` by the 3.2 rule, and
  G3 to G11 all pass on its boot, and the measured `dw` is at least 60% of the arm 0 prediction for
  the tier the candidate claims to build, which is what proves the overhead is gone rather than merely
  smaller, and
- the confirmation boot on plain `bb199515da` reproduces it within the re-anchored CI. Then the
  recommendation to the owner is: arm 1 default-on, `MIN_M` 1, and arm 2 proposed separately with
  its own battery and values record.

Recommend abandoning the dense int8 lane at decode, and closing THEORY gap 1, if any of:

- arm 0 measures the served row classes below `r` = 1.15 on two or more shapes, which means the
  CUTLASS sm_80 kernel cannot pay for its own launches even at T1.
- arm 1 lands inside the re-anchored CI on both its draws while AC5 confirms the launch count did
  not move, which means the byte model `w = B/(g·phi)` is wrong for weight bytes at C7 in the same
  way 0004 showed it is wrong for call-count bytes, and there is no decode byte lever left.
- G3 or G4 fails on any candidate boot at any arm, which reopens 10-26 on its own terms and puts
  the lane back to default-off with a named failing family instead of a hypothesis.

Recommend protocol work before more arms, if R005-A's own spread on plateau cycle ms across six
same-salt boots exceeds 4%. The arm-1 point prediction is -4.6%, so a 4% control cloud means the
campaign has no test at any arm count. That outcome is a stop, and the next spec is about the instrument.

## 7. Implementation notes: arm 1 lab tree (added 2026-12-03, CPU only)

Arm 1 built as a lab tree: `/home/gab/test/wt-arm1`, branch `arm1-lab`, base `55caef5ca1`
(tree `2245512fb5`, matches 3.1), tip `79ed7854fd`, five commits. Exported as
`0005-arm1-producer-twin.patch` in this directory (verified: `git am` onto `55caef5ca1` in a
throwaway worktree reproduces the tip tree exactly). Nothing in sections 0 to 6 was edited;
the pre-registered predictions stand as written. Where this implementation narrows what a
prediction assumed, that is restated here instead of rewriting section 4.

Paths and line numbers in 1.3's SITES table read on the tree they cite (`bb199515da` at
`wt-rebase-1202`). On `55caef5ca1` the same code lives at `vllm/models/qwen4_exp/nvidia/`
(`dense_w8a8.py`, `hyperconnection.py`, `ops/hc.py`, `mtp.py`, `qsa.py`) and
`vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py`; all were found where 1.3 says.

What was built, commit by commit:

| commit | content |
|---|---|
| `aa70cd9c3c` | `VLLM_QWEN4EXP_DENSE_W8A8_TWIN` (default off), the producer-site table, the tier T2 claim line, and the 1.1b guard replay as tests (claim counts 39/36/36/33 + MTP 3 unchanged; eligibility guards untouched) |
| `cc7d29dc1e` | the T2 producers: `hc_gate_mix` EMIT_INT8 mode, the new GDN gated-norm twin kernel `ops/gdn_norm_twin.py` installed through the open `fused_gdn_gated_rms_norm` seam, `Int8Twin` slots, the enable-time wiring walk |
| `b98a6084fc` | `apply()` reads the twin and scores it with the same `cutlass_scaled_mm` patch 7 uses (the binding exists in this build); a claimed linear never quantizes for itself at T2 |
| `e59cf85029` | env-off identity guards, T0-mode no-wiring guard, and the AC1/AC5 launch-budget test at the kernel-launch boundary |
| `79ed7854fd` | mypy-code parity with base on the touched files |

Coverage against 1.1b, the number 4.1b's T2 row silently assumed:

* Wired producers, 132 of the 144 target claimed GEMMs and 2 of the MTP 3: `in_proj_qkvz`
  36 and `qkv_proj` 12 from the attention `hc_gate_mix`; `gate_up_proj` 48 from the MLP
  `hc_gate_mix`; `out_proj` 36 from the gated norm. Added launches: 0 (the twins ride
  launches that run anyway; the bf16 output is written unchanged and the int8 twin is a
  second store from the same program, per 1.3's "second output pointer").
* Fell out under the AC rule, 13 of 147 (8.8%, far below the one-third collapse rule): the
  QSA `o_proj` (12 target layers) and the MTP `o_proj`. Their input is written by
  `qsa_sparse_paged_attention`, a split-K Triton kernel tiling per (token, head); a
  per-token row amax spans programs, so emitting its twin would need an added pass or
  launch. These GEMMs keep their bf16 dispatch, and per 1.3 no quant moves into them.
* Claimable dense family: 5.664 GB minus 12 x 31.50 MB = 5.286 GB per real call, 93.3% of
  the 1.1b model. Restated with this tree's coverage, 4.2's arm 1 row reads dw = -1.89 ms
  (-4.3%) instead of -2.03 ms (-4.6%) at r = 1.4, and the c1 step effect is -7.1% instead
  of -7.6%. The predictions in 4.1b and 4.2 are not edited; the campaign reads every number
  from arm 0's output per 3.2 anyway, and arm 0 prices exactly these shapes.
* The MTP draft layer is QSA-type (`mtp.py` builds `Qwen4ExpDecoderLayer` with
  `layer_type="qwen_sparse_attention"`), which is why its triple arms 2 of 3. The 1.1b
  accounting caution about the draft's 0.181 GB stays unresolved on purpose; arm 0 settles
  it as 1.1b says.

Mechanism notes:

* Twins travel by `Int8Twin` slots wired at enable time by layer prefix, not through forward
  arguments. Reason: the shared-expert `gate_up_proj` runs inside the FusedMoE module's
  shared-expert call, so a QA argument cannot reach it without touching generic fused-MoE
  code. The slot pins the producer's bf16 buffer and matches the consumer's input by
  (address, rows, K), so a stale or foreign tensor can never be consumed, and every
  declining path (floor, bias, 3-D, hidden key, an input that arrived through a copy)
  falls to the untouched bf16 GEMM (AC3, AC4). Under CUDA graph capture the slot holds the
  capture-time buffers, which replay rewrites in place; this is the same lifetime the tree's
  `weak_ref()` comment assumes.
* The gated-norm twin quantizes from the bf16-rounded row, matching what
  `scaled_int8_quant` consumes at T0; `hc_gate_mix` does the same. Both use the
  `per_token_quant_int8` scale convention (absmax/127, floor 1e-10).
* Enabling the twin callback only on claimed `out_proj`s means env-off and unclaimed layers
  keep the exact `RMSNormGated` call of today; env-off leaves no attribute of this machinery
  anywhere (guarded by tests).
* Configs where the arm degrades to bf16 rather than T0: HC sequence-parallel gathers,
  MoE sequence-parallel chunking, LoRA (hides the key), batch-invariant (whole arm off, as
  before). The campaign's boot config (PP=4, TP=1, no SP, no LoRA) hits none of them; G1
  should read the wired counts anyway.
* QSA `o_proj` and the other kept-bf16 claims still get their int8 weight cache built
  (claim-count invariance beats saving ~190 MB; revisit only if the pool move reads oddly).

For the upcoming boots: R005-A is unaffected (carrier tip unchanged). Arm 1 candidate boots
take three env lines: `VLLM_QWEN4EXP_DENSE_W8A8=1`, `VLLM_QWEN4EXP_DENSE_W8A8_MIN_M=1`, and
the new `VLLM_QWEN4EXP_DENSE_W8A8_TWIN=1`; the `quant_env_lines` read must cover all three,
and the boot log now carries a second grep line, `tier T2: producer-emitted twins wired for
X of Y`, where X = Y minus the rank's QSA-layer count (the QSA placement per rank is what
the first readout settles; the four ranks must sum to 12 unproduced and the draft line
reads "2 of 3"). Arm 0 gains two measurements beyond the GEMM
ratio table: `hc_gate_mix` emit-mode versus plain at the served row classes, and the fused
gated norm with twin versus today's `RMSNormGated` op, because those replace running
kernels and any delta is new to the model's overhead term.

CPU evidence behind this tree: the new `tests/models/qwen4_exp/test_int8_twin.py` (26 CPU
tests, 2 GPU opt-in) and the extended `test_dense_w8a8.py` (46 tests) pass. The parity run
(`tests/models/qwen4_exp` + `tests/v1/core` + `tests/v1/spec_decode`, CPU env, base vs
arm1-lab): base 14 failed / 1732 passed / 485 skipped / 7 errors, arm 15 / 1775 / 487 / 7.
The only failure-set difference is one parameter of
`tests/v1/spec_decode/test_mtp.py::test_glm_mtp_feeds_back_final_normed_hidden`, a known
order-dependent flaky family: on the base tree the same three parameters fail when that
file runs alone, and the parameter that fails moves between runs. ruff is clean on every
touched file; mypy on the touched files reports only the error codes the base tree already
reports on them, and nothing on the new files.
