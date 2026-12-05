# Looped Qwen3.8 at T=2 with CUDA graphs (2026-12-05)

## Verdict

The trained setting works with CUDA graphs. The T=2 boot captured decode
CUDA graphs on all four ranks and passed every cell. It is 3.1x to 7.0x
faster than the T=4 eager boot in 0012, but still 2.3x to 2.6x slower than
stock end to end. The five-stream cell reaches 24% of stock throughput per
request. Quality holds: needles pass, match is 100% in both timing cells,
and acceptance is at the 5.0 ceiling.

The loop is not economically viable at the trained setting on this box.
Even if the model card's 34% output-token saving holds, each answer costs
1.5x to 2.8x more wall time than stock.

## Cell verdict

| Cell | Run | Result | Note |
|---|---|---|---|
| A cold, salt 180920 | RUN 1, T=2 cudagraph | PASS | rc 0, match 100%, acceptance 4.91 |
| B n5, salt 180921 | RUN 1, T=2 cudagraph | PASS | rc 0, match 100%, acceptance 4.79 |
| C acceptance window | RUN 1, T=2 cudagraph | PASS | tau mean 5.000 |
| D needles, depth 60000 | RUN 1, T=2 cudagraph | PASS | all checks passed, after rerun |
| D first attempt | RUN 1, T=2 cudagraph | FAIL | HTTP 404, wrong model id from tool default |
| RUN 1 boot | T=2 cudagraph | PASS | capture 6/6, 0 errors |
| RUN 2 boot | T=2 eager | not run | capture passed, fallback not needed |

The first D call used `prefix_state_check.py` without `--model`. Its
default id is `qwen3.8-flash-next-fp8`, but this boot sets no
`--served-model-name`, so the served id is the model path. The rerun passed
the id resolved from `/v1/models` and ran all 128 s of checks.

## Setup

- Box `vllm@10.0.3.245`, 4x CMP 170HX, container `inference`.
- Looped tree: branch `loopfix-test` at `c79faeeca4`, created with
  `checkout -B loopfix-test loopfix-lab`.
- Model `/home/vllm/models/Qwen3.8-Flash-Next-looped`, adapter
  `/home/vllm/models/Looped-Qwen3.8-Flash-Next/ckpt_final.safetensors`.
- Boot: the supplied command, with `VLLM_LOOPED_NUM_PASSES=2`,
  `VLLM_QWEN4EXP_LOOP_FOLD=none`, PP=4 partition `8,8,16,16`, 131072
  context, block size 1616, fp8 KV, GPU utilization 0.90, 9728 batched
  tokens, 8 sequences, MTP-4, no `--enforce-eager`.
- The boot command sets no `--served-model-name`. The served id is the
  model path, and the D cell resolves it from `/v1/models`.
- Cells use the 0012 salts 180920 and 180921 by instruction, for direct
  comparability. OPS normally asks for fresh salts.
- Tools `/tmp/bench-tools`: `bench.py` (with `mtp_ab_probe.py`),
  `accept_window.py`, `prefix_state_check.py`, plus the new
  `spot_check.py`. All were present and imported before the campaign.

## Boot gates

| Gate | T=2 cudagraph |
|---|---|
| Resolved architecture | `LoopedQwen4ExpForCausalLM`, `LoopedQwen4ExpMTP` |
| Speculative configuration | `method=mtp`, `num_spec_tokens=4` |
| Adapter mapping | rank 2: 714 tensors (16 span), rank 3: 140 tensors (8 coda) |
| Loop layout | rank 2: `runs the loop, 2 passes, 1 pass round` |
| KV group sizes | `(6464, 6464, 6464, 6464, 8, 6464)` |
| Attention block size | 6464 |
| GPU KV cache | 537,395 tokens, 4.10x at 131072 |
| `max_num_batched_tokens` | 9728 |
| Cudagraph mode | `FULL_DECODE_ONLY` (override from `FULL_AND_PIECEWISE`) |
| Cudagraph capture | `Capturing CUDA graphs (FULL): 6/6` on all 4 ranks |
| Capture time and memory | 1 to 2 s, 0.07 to 0.21 GiB per rank |
| Live GPU MiB (rank 0..3) | 26,884 / 25,716 / 49,632 / 56,670 |
| ERROR lines after start | 0 |
| Traceback lines | 0 |
| Boot to health 200 | 265 s |

The log warns that `torch.compile` is turned on but the looped model does
not support it. It also warns that `FULL_AND_PIECEWISE` requires piecewise
capture and overrides the mode to `FULL_DECODE_ONLY`. Decode runs in CUDA
graphs. Prefill runs without graphs. The capture itself is clean.

The KV pool is 537,395 tokens against 553,123 at T=4 eager. The T=2 pool
is 2.8% smaller. Graph memory reservation takes part of the difference.

## Results

### Latency and throughput

`A` is cold 100% fill at concurrency 1. `B` is 67% fill at concurrency 5.
Both use decode 1024 per stream. T=4 and stock rows are from 0012.

| Cell | Server | TTFT mean s | TTFT p95 s | Wall s | In tok/s | Out tok/s | Win avg tok/s/req | Sust agg tok/s | Acc len | Match | Preempt | BG |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | T=2 cudagraph | 24.65 | 24.65 | 32.22 | 3,995 | 31.8 | 135.08 | 138.0 | 4.91 | 100% | 0 | 0 |
| A | T=4 eager | 47.58 | 47.58 | 100.63 | 1,279 | 10.2 | 19.29 | 29.3 | 4.69 | 50% | 0 | 0 |
| A | stock | 8.95 | 8.95 | 13.95 | 9,229 | 73.4 | 204.67 | 214.9 | 4.77 | 100% | 0 | 0 |
| B | T=2 cudagraph | 49.41 | 79.42 | 99.60 | 4,329 | 51.4 | 28.27 | 322.2 | 4.79 | 100% | 0 | 0 |
| B | T=4 eager | 95.16 | 152.73 | 321.27 | 1,342 | 15.9 | 4.77 | 39.9 | 4.85 | 100% | 0 | 0 |
| B | stock | 28.16 | 30.92 | 38.57 | 11,179 | 132.8 | 118.49 | 724.0 | 4.84 | 100% | 0 | 0 |

Deltas use the looped value against the reference value. Lower TTFT and
wall are better. Higher rates are better.

| Metric | A: T=2 vs stock | B: T=2 vs stock | A: T=2 vs T=4 | B: T=2 vs T=4 |
|---|---:|---:|---:|---:|
| TTFT mean | +175.4% (2.75x slower) | +75.5% (1.76x slower) | -48.2% | -48.1% |
| TTFT p95 | +175.4% | +156.9% (2.57x slower) | -48.2% | -48.0% |
| Wall | +131.0% (2.31x slower) | +158.2% (2.58x slower) | -68.0% (3.12x faster) | -69.0% (3.23x faster) |
| In-rate | -56.7% | -61.3% | +212.3% | +222.6% |
| Out-rate | -56.7% | -61.3% | +211.6% | +223.3% |
| Win avg per request | -34.0% | -76.1% (4.19x slower) | +600.2% (7.00x faster) | +492.7% (5.93x faster) |
| Sustained aggregate | -35.8% | -55.5% | +370.9% | +707.6% |
| Acceptance length | +2.9% | -1.1% | +4.7% | -1.3% |

### Acceptance window (`accept_window`, depth 120000, 3 trials)

| Server | Warm pass | Trial 1 | Trial 2 | Trial 3 | Mean | BG pre/post | Wall |
|---|---:|---:|---:|---:|---:|---:|---:|
| T=2 cudagraph | 22.7 s | 11.1 s (183 drafts, 732 accepted) | 11.1 s (183, 732) | 11.0 s (183, 732) | 5.000 | 0/0 | 62 s |
| T=4 eager | 44.0 s | 56.7 s (182, 727) | 56.2 s (182, 727) | 56.1 s (182, 728) | 4.996 | 0/0 | 219 s |
| Stock | 8.4 s | 7.4 s (184, 734) | 7.5 s (184, 732) | 7.4 s (184, 734) | 4.986 | 0/0 | 37 s |

Every T=2 trial accepted every draft. This is a draw at the ceiling, not a
margin over stock.

### Needles (`prefix_state_check`, depth 60000, 3 trials, 4 sessions)

| Server | Serial cold baseline | Serial warm/grown | Concurrent cold/warm | Foreign needles | Verdict | Wall |
|---|---|---|---:|---|---:|---:|
| T=2 cudagraph | 3/3 | all 6 checks passed | 4/4 passed, same payload | none | PASS | 128 s |
| T=4 eager | 3/3 | all 6 checks passed | 4/4 passed, same payload | none | PASS | 253 s |
| Stock | 3/3 | all 6 checks passed | 4/4 passed, same payload | none | PASS | 48 s |

Prefix-cache reuse is unchanged from T=4. A warm 64k prompt cached 58,176
tokens and recomputed 6,193 to 6,220. That is one 6464-token attention
page, as at T=4. The concurrent cold round recomputed 257,662 tokens and
the warm round 24,958.

## Token economy spot check

The linked file `eval_flash_full/aime_2025_T2.jsonl` is reachable from the
workstation. It holds 31 result records with fields `i`, `passed`,
`tokens`, `think_tokens`, `finish`, `arm`, `T`, `omega`, and `text`. It
has no prompt field. The two prompts used here were rebuilt from the
published T2 outputs: AIME 2025 problem 1 and the geometry problem that
starts record 1. This is the source deviation in this section.

Both prompt sends used `/v1/chat/completions`, `max_tokens` 512, and
temperature 0. Looped sends ran on RUN 1 while the server was alive.
Stock sends ran after the restore.

| Server | Prompt | Completion tokens | Finish | Elapsed | Output |
|---|---|---:|---|---:|---|
| T=2 cudagraph | aime2025_p1 | 512 | length | 5.6 s | Coherent, reaches answer 70, final text cut by the cap |
| T=2 cudagraph | aime2025_geom | 512 | length | 5.6 s | Coherent, truncated by the cap |
| Stock | aime2025_p1 | 512 | length | 3.2 s | Reasoning ended (465 tokens), answer text cut by the cap |
| Stock | aime2025_geom | 512 | length | 3.9 s | Reasoning only, no final text |

The looped output restates each problem and starts the correct solution.
For problem 1 it sets `17_b = b+7` and `97_b = 9b+7`, works the
divisibility step, and reaches 70 before the cap. For the geometry problem
it parses the point order and the reflection conditions. Both stop at the
512 cap.

Both sides hit the same cap, so this check does not measure the claimed
34% output-token saving. It only shows that the looped server produces
coherent reasoning tokens in the spot check.

## Run wall times

| Phase | RUN 1 | RUN 1b (D rerun) |
|---|---:|---:|
| Stop production and release GPU | 8 s | 4 s |
| Looped boot to health 200 | 265 s | 210 s |
| Cell A | 43 s | - |
| Cell B | 110 s | - |
| Cell C | 62 s | - |
| Cell D | 0 s (404) | 128 s |
| Spot check looped | 11 s | - |
| Stop looped and release GPU | 8 s | 8 s |
| Stock restore to health 200 | 225 s | 225 s |
| Spot check stock | 7 s | - |
| Campaign total | 753 s | 579 s |

Both campaigns together took 1,332 s (22.2 min).

## Anomalies

- Cell D failed at once on HTTP 404 because the tool default model id did
  not match the served path. The rerun resolved the id from `/v1/models`
  and passed.
- Cell A match was 50% at T=4 and 100% at T=2. The T=4 warning read this
  as deep-greedy content drift at healthy acceptance. The T=2 run does not
  show the drift.
- The cudagraph mode is `FULL_DECODE_ONLY`, not the stock
  `FULL_AND_PIECEWISE`, because the looped model has no compiled submodule
  and breakable graphs are disabled. Prefill has no graph.
- The looped server has no reasoning parser. The spot check content
  therefore includes reasoning text that the stock server splits into a
  separate field.
- The salts are reused from 0012 by instruction. Read the 0012 stock
  column and these rows as one comparison.

## Final state

- Production health: 200 on port 8000.
- Unit `qwen38-fn.service`: active.
- Port 8001: no listener, health 000.
- `vllm.entrypoints.openai.api_server` processes: none.
- Tree: `bb199515da2cded0ca8ea3fbe8b90fc1bc2aba5f`, no dirty entries.
- `state/last_good`: unchanged.
- Stock restore gates: pool 5,373,134 tokens, groups
  `(3232, 3232, 3232, 3232, 8, 3232)`, 0 ERROR lines.
- No writes under `/opt/ai`.

## Artifacts

- `0013-logs/run1/`: boot log, gates, cudagraph status, loop plan, A/B/C
  cell logs, spot JSONs, campaign log, restore logs, stock boot and gates.
- `0013-logs/run1b/`: D rerun boot and gate logs, needles log, campaign log,
  restore logs, stock boot and gates.
- `0013-logs/t2-180920.json`, `0013-logs/t2-180921.json`: bench JSON.
- `0013-logs/campaign-0013.sh`, `0013-logs/campaign-0013b.sh`: campaign
  scripts that ran on the box.
- `0013-logs/prompts.jsonl`, `0013-logs/spot_check.py`: spot check inputs
  and tool.
