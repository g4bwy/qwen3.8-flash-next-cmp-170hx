# Looped Qwen3.8 eval: per-pass cache and packed buffers (2026-12-13)

## Verdict

PARK. No configuration measured on this rig ties stock. Correctness holds
after the per-pass cache fix, but savings on natural prompts are 7.4 to
10.8%, far below the card's 31.5 to 38.3%. TTFT alone (22.4 s) exceeds
the whole stock request (13.7 s).

## Correctness first

The port was not equivalent to the reference at `VLLM_QWEN4EXP_LOOP_FOLD=none`.
Runtime-slice passes shared one KV and GDN cache slot, while the reference
gives each pass its own cache (`infer_cache.py:1028-1029`, `:924`,
`:1035-1053`, `:1131-1147`).

Probe before the fix: first-token logits diff 0.266, 200-step diff 1.47,
192 of 201 token ids differ. After the per-pass cache fix: 6.7e-08
first-token diff, 201/201 agreement, zero state diff, using the core_exit
mixer on both sides.

Merged branch `loop-fix-a1` at `e8f02e5af8` combines per-pass cache identity
(`VLLM_QWEN4EXP_LOOP_CACHE=perpass|shared`) and packed persistent LoRA
buffers (`VLLM_QWEN4EXP_LOOP_BUFFERS=packed|legacy`). Packed saved
2.9 ms/step and 1.3 s TTFT against legacy in campaign 0030. 60 loop tests
pass in the four flag combinations.

## Setup

Box 4x CMP 170HX, one server at a time. Campaign 0030 arms run at T=2 with
split 8,8,16,16 and salt 180920 against stock split 13,12,12,11. Campaign
0031 eval runs 60 checked integer prompts, cap 4096, greedy.

## Campaign 0030 arms

| Arm | TTFT s | Wall s | Win tok/s | Sust tok/s | Acc | Pool | ms/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| stock | 9.125 | 13.942 | 212.4 | 224.0 | 4.817 | 5,107,462 | 22.66 |
| perpass+packed rep1 | 22.458 | 29.258 | 150.44 | 161.68 | 4.822 | 1,373,134 | 32.02 |
| perpass+packed rep2 | 22.459 | 29.371 | 148.02 | 161.53 | 4.711 | 1,543,283 | 31.80 |
| perpass+packed rep3 | 22.487 | 29.272 | 150.76 | 159.77 | 4.799 | 1,543,283 | 31.80 |
| perpass+legacy | 23.772 | 31.666 | 129.59 | 146.37 | 4.515 | 1,343,283 | 34.81 |
| shared+legacy | 23.782 | 31.016 | 141.42 | 146.35 | 4.938 | 1,698,507 | 34.88 |

## Campaign 0031 eval

| Config | TTFT s | Wall s | Sust tok/s | Acc | Tokens | Tok ratio |
|---|---:|---:|---:|---|---:|---:|
| stock | 8.880 | 13.657 | 223.264 | 60/60 | 21288 | 1.0000 |
| perpass+packed T=2 | 22.402 | 29.453 | 160.140 | 59/60 | 18997 | 0.8924 |
| perpass+packed T=3 | 32.818 | 47.159 | 92.510 | 60/60 | 19718 | 0.9263 |

The T=2 row runs at wall ratio 2.1566 and decode ratio 0.7173. The single
miss is e05, a formatting failure: 5 output tokens with no ANSWER line,
against 417 tokens from stock. Excluding e05, the token ratio is about
0.910.

The T=3 row runs at `max_model_len` 512000, a declared divergence. 1M needs
13.17 GiB KV against 11.23 GiB available. It reads 2.713 acceptance and
38.002 ms/step.

## Profile, 128k prefill

Perpass+packed: 4022 kernels, 32.678 ms compute, 33.383 ms cadence, 16
prefill forwards, 3 decode steps carrying MTP rows, and +1316 kernels over
stock.

## Break-even

- T=2 needs token savings above `1 - 160.14/223.26` = 28.3%.
- T=3 needs above 58.6%.
- The two-visit split-core design (TTFT about 14 s, decode about 180.5
  tok/s) needs above 19.3%. It beats stock only past roughly 4.9k output
  tokens per request at 38% savings.
- Measured savings are 7.4 to 10.8%.

## What would reopen it

Repeatable token savings above 28% on long reasoning workloads at T=2,
or above 19% with the two-visit design. Both need a quality check that
shows the shorter outputs are not degenerate.

## Caveat

Decode is not boot-to-boot reproducible. Three boots gave acceptance 4.822,
4.711 and 4.799 for identical args, so single-draw comparisons carry about
0.1 acceptance noise.
