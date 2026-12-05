# Looped Qwen3.8 benchmark against stock (2026-12-05)

## Verdict

All eight cells ran to completion on the MTP-4 configuration. The looped server
passed the needles check and reached the same draft acceptance as stock: tau
mean 4.996 against 4.986, both near the 5.0 ceiling. Its speed is far below
stock. The cold single-stream cell gives 19.3 tok/s per request against 204.7
tok/s, and the five-stream cell gives 4.8 tok/s per request against 118.5 tok/s.
The looped server runs eager and executes four span passes on one pipeline
stage, so the near-perfect acceptance does not translate into throughput.

Cell A on the looped server matched 50% of the repeat-task tail against 100%
on stock. Its acceptance stayed at 4.69, so this is the known deep-greedy
content drift, not a values failure. Cell B matched 100% on both.

## Cell verdict

| Cell | Server | Result | Note |
|---|---|---|---|
| A cold, salt 180920 | looped | PASS | rc 0, match 50%, acceptance healthy |
| B n5, salt 180921 | looped | PASS | rc 0, match 100% |
| C acceptance window | looped | PASS | tau mean 4.996 |
| D needles, depth 60000 | looped | PASS | all checks passed |
| E cold, salt 180920 | stock | PASS | rc 0 |
| F n5, salt 180921 | stock | PASS | rc 0 |
| G acceptance window | stock | PASS | tau mean 4.986 |
| H needles, depth 60000 | stock | PASS | all checks passed |

## Setup

- Box: `vllm@10.0.3.245`, 4x CMP 170HX, container `inference`.
- Looped tree: branch `loopfix-test` at `c79faeeca4`, model
  `/home/vllm/models/Qwen3.8-Flash-Next-looped`, adapter
  `/home/vllm/models/Looped-Qwen3.8-Flash-Next/ckpt_final.safetensors`.
- Looped boot: PP=4, partition `8,8,16,16`, 4 passes, `VLLM_QWEN4EXP_LOOP_FOLD=none`,
  131072 context, block size 1616, fp8 KV, GPU utilization 0.90, 9728 batched
  tokens, 8 sequences, eager, MTP-4.
- The supplied boot command omitted `--speculative-config`. The primary run
  adds `--speculative-config '{"method":"mtp","num_speculative_tokens":4}'`,
  which matches the 0011 harness (`/tmp/loop-iter2.sh:44`) and the stock
  server. Section "Run without MTP" shows what happens without it.
- Stock: production unit `qwen38-fn`, tree `bb199515da`, 1M context, PP=4,
  partition `13,12,12,11`, MTP-4, CUDA graphs and torch.compile.
- The stock unit was stopped for the looped phase and restored with
  `qwen38-fn start`. Health returned 200 after 225 s. The tree is back at
  `bb199515da`, `state/last_good` is unchanged, and no drop-ins were present.
- Tools: `bench.py` plus its local `mtp_ab_probe` module, `accept_window.py`,
  and `prefix_state_check.py` from the workstation benchmark directory.
- Cells: context 131072, decode 1024, salts 180920 and 180921.
  `accept_window` used depth 120000 and 3 trials. `prefix_state_check` used
  depth 60000, 3 trials, and 4 sessions.
- `bench.py` used `--timeout 900` per HTTP request as a failure guard. It did
  not cut any request.

## Boot gates

| Gate | Looped (MTP-4) | Stock |
|---|---|---|
| Resolved architecture | `LoopedQwen4ExpForCausalLM`, `LoopedQwen4ExpMTP` | `Qwen4ExpForConditionalGeneration`, `Qwen4ExpMTP` |
| Speculative configuration | `method=mtp`, `num_spec_tokens=4` | `method=mtp`, `num_spec_tokens=4` |
| Adapter mapping | rank 2: 714 tensors, rank 3: 140 tensors | not applicable |
| KV group sizes | `(6464, 6464, 6464, 6464, 8, 6464)` | `(3232, 3232, 3232, 3232, 8, 3232)` |
| Attention block size | 6464 | 3232 |
| GPU KV cache | 553,123 tokens, 4.22x at 131072 | 5,373,134 tokens, 5.37x at 1000000 |
| Live GPU MiB (rank 0..3) | 26,890 / 25,722 / 49,904 / 56,652 | 61,732 / 62,522 / 53,500 / 53,500 |
| `max_num_batched_tokens` | 9728 | 9728 |
| ERROR lines after start | 0 | 0 |
| Boot to health 200 | 205 s | 225 s |

The looped pool is exactly the 0011 value: 553,123 tokens with the MTP group
at 8. The live pool is much smaller than stock because the loop holds 16 layers
on rank 2 and the context cap is 131k instead of 1M.

## Results

### Latency and throughput

`A` is cold 100% fill at concurrency 1. `B` is 67% fill at concurrency 5.
Both use decode 1024 per stream.

| Cell | Server | TTFT mean s | TTFT p95 s | Wall s | In tok/s | Out tok/s | Win avg tok/s/req | Sust agg tok/s | Acc len | Match | Preempt | BG |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | looped | 47.58 | 47.58 | 100.63 | 1,279 | 10.2 | 19.29 | 29.3 | 4.69 | 50% | 0 | 0 |
| A | stock | 8.95 | 8.95 | 13.95 | 9,229 | 73.4 | 204.67 | 214.9 | 4.77 | 100% | 0 | 0 |
| B | looped | 95.16 | 152.73 | 321.27 | 1,342 | 15.9 | 4.77 | 39.9 | 4.85 | 100% | 0 | 0 |
| B | stock | 28.16 | 30.92 | 38.57 | 11,179 | 132.8 | 118.49 | 724.0 | 4.84 | 100% | 0 | 0 |

Looped deltas relative to stock:

| Metric | A cold | B n5 |
|---|---:|---:|
| TTFT mean | +432% (5.32x slower) | +238% (3.38x slower) |
| TTFT p95 | +432% | +394% (4.94x slower) |
| Wall | +622% (7.21x) | +733% (8.33x) |
| In-rate | -86.1% | -88.0% |
| Out-rate | -86.1% | -88.0% |
| Win avg per request | -90.6% (10.6x slower) | -96.0% (24.8x slower) |
| Sustained aggregate | -86.3% | -94.5% |
| Acceptance length | -1.7% | +0.3% |

### Acceptance window (`accept_window`, depth 120000, 3 trials)

| Server | Warm pass | Trial 1 | Trial 2 | Trial 3 | Mean | BG pre/post | Wall |
|---|---:|---:|---:|---:|---:|---:|---:|
| Looped | 44.0 s | 4.995 (182 drafts, 727 accepted) | 4.995 (182, 727) | 5.000 (182, 728) | 4.996 | 0/0 | 219 s |
| Stock | 8.4 s | 4.989 (184, 734) | 4.978 (184, 732) | 4.989 (184, 734) | 4.986 | 0/0 | 37 s |

The looped tau mean is 0.2% above stock. Both values are at the 5.0 ceiling.
The stock mean moved from 4.922 to 4.986 between two boots of the same tree,
so a 0.01 difference between one looped draw and one stock draw is not
significant.

### Needles (`prefix_state_check`, depth 60000, 3 trials, 4 sessions)

| Server | Serial cold baseline | Serial warm/grown | Concurrent cold/warm | Foreign needles | Verdict | Wall |
|---|---|---:|---:|---:|---|---:|
| Looped | 3/3 | all 6 checks passed | 4/4 passed, same payload | none | PASS | 253 s |
| Stock | 3/3 | all 6 checks passed | 4/4 passed, same payload | none | PASS | 48 s |

The requested depth of 60000 produced prompts of 64,235 to 64,464 tokens. This
is below the 131,072 cap, so no cap was needed.

Prefix-cache reuse differs. On the looped server a warm 64k prompt cached
58,176 tokens and recomputed about 6,180. That is 9 full 6464-token attention
pages. The stock server cached 64,400 tokens and recomputed 2 to 17. One stock
grown turn recomputed 2,996 tokens. The looped server therefore pays up to one
6464-token page on every warm turn. The looped boot uses 6464-token attention
pages and does not set `--prefix-match-unit`. The stock launcher sets
`--prefix-match-unit 16`.

## Run wall times

| Phase | Wall |
|---|---:|
| Looped boot to health 200 | 205 s |
| Cell A looped | 111 s |
| Cell B looped | 332 s |
| Cell C looped | 219 s |
| Cell D looped | 253 s |
| Stop looped and release GPU | 8 s |
| Stock restore to health 200 | 225 s |
| Cell E stock | 24 s |
| Cell F stock | 49 s |
| Cell G stock | 37 s |
| Cell H stock | 48 s |
| Whole campaign | 1,534 s (25.6 min) |

## Run without MTP

The supplied looped command omits `--speculative-config`. A diagnostic run with
that exact command booted `speculative_config=None` and pooled 1,210,488 tokens
with groups `(6464, 6464, 6464, 6464, 4, 6464)`. The missing drafter group is
what changes the pool.

| Cell | Result without MTP | Result with MTP-4 |
|---|---|---|
| A cold | TTFT 47.9 s, wall 281.8 s, out 4 tok/s, win 4.4 tok/s/req, acc len `nan` | wall 100.6 s, out 10.2 tok/s, win 19.3 tok/s/req, acc len 4.69 |
| B n5 | TTFT 95.7/153.5 s, wall 978.6 s, out 5 tok/s, win 1.2 tok/s/req, acc len `nan` | wall 321.3 s, out 15.9 tok/s, win 4.8 tok/s/req, acc len 4.85 |
| C acceptance | failed with `KeyError: 'vllm:spec_decode_num_drafts_total'` | tau mean 4.996 |

This is the single most important caveat. Without the explicit MTP
flag the looped server has no drafter and publishes no spec-decode counters.
The acceptance cell cannot run, and decode is about 3x slower than the MTP-4
numbers in the main table.

## Anomalies

- Cell A looped matched 50% of the repeat-task tail. The bench warning reads
  this together with acceptance 4.69, which points to deep-greedy content
  drift. Cell B at the same model and a different salt matched 100%.
- The looped acceptance is at the ceiling in two trials (4.995) and at 5.000 in
  one trial. Every one of the 182 drafts was accepted in the last trial. Read
  this as one draw at the ceiling, not as a margin over stock.
- The stock n5 cell has no `acc win` value because its 38.6 s wall gives the
  sampler no all-decode window under the tool's rules. Its full-window
  acceptance is 4.84.
- No cell reported a preemption. Background drafts were 0 before and after
  every cell.
- The looped boot logs warnings for `VLLM_QWEN4EXP_LOOP_FOLD`,
  `VLLM_LOOPED_NUM_PASSES`, and `VLLM_LOOPED_CKPT` as unknown vLLM variables.
  The looped code reads them and the boot is healthy.
- The looped server has no reasoning parser (`reasoning_parser=''`), while the
  stock server sets `qwen3`. None of the cells uses a reasoning parser.

## Final state

- Production health: 200 on port 8000.
- Unit `qwen38-fn.service`: active.
- Port 8001: no listener, health 000.
- `vllm.entrypoints.openai.api_server` processes: none.
- `vllm serve` processes: one, the stock server on port 8000.
- Tree: `bb199515da2cded0ca8ea3fbe8b90fc1bc2aba5f`, no dirty entries.
- `state/last_good`: `bb199515da2cded0ca8ea3fbe8b90fc1bc2aba5f`, unchanged.

## Artifacts

- Raw JSON: `looped-180920.json`, `looped-180921.json`,
  `stock-180920.json`, `stock-180921.json`.
- Cell logs: `A-looped.log` through `H-needles-stock.log`.
- Boot logs and gates: `looped-boot-1.log`, `looped-gates.log`,
  `stock-boot.log`, `stock-gates.log`, `looped-probe.json`,
  `stock-probe.json`, `looped-spec-metrics.txt`, `stock-spec-metrics.txt`.
- Campaign log and state: `campaign.log`, `runner.log`, `cells.txt`,
  `final.txt`, `campaign-0012.sh`.
- No-MTP diagnostic run: `diagnostics/no-mtp-run2/`.
