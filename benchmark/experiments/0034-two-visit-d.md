# Two-visit split-core boot, campaign 0034 (2026-12-13)

Campaign 0034, run 20261213T221420Z, exit 0, 1275 s. The lane was restored
to dsv41 after the run.

## Design targets

- TTFT 13.6-14.5 s.
- Decode about 180.5 tok/s.
- Pool about 2,160,000 tokens.

## Plan and boot gates

- Split 16,8,8,16, T=2, causal arch, perpass cache, packed buffers, omega 0.0.
- Plan PASS: rank 1 head 16..23, rank 2 tail 24..31, visits 0,1, rounds 1,
  ranks 0 and 3 inactive.
- Regime PASS, 0 override lines, piecewise complete.
- All looped boot gates PASS, arch causal only.

## Pool

- Pool 1,695,522 tokens, floor 1,100,000, expected 2,160,000, old 1,373,000.
- Ratio against the old split 1.2349, against the expected ratio 1.5732,
  464,478 tokens below the expectation.
- Carry buffers 2 x 199 MiB at 9728 rows, shift 46,938 tokens, 0.0277 of
  the pool.

## Cells

| cell | TTFT s | p95 s | wall s | prefill tok/s | out tok/s | win tok/s | sustained tok/s | acc | pool |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| stock c=1, 100 % fill | 8.912 | - | 13.724 | 14,443.9 | 74.6 | 212.6 | 223.5 | 4.817 | 5,107,462 |
| two-visit-d c=1 | 32.219 | - | 39.502 | 3,995.3 | 25.9 | 140.5 | 155.6 | 4.706 | 1,695,522 |
| stock c=8, 67 % fill | 37.099 | - | 57.579 | 18,587.7 | 142.3 | 61.1 | 1,060.4 | 4.845 | - |
| two-visit-d c=8 | 138.568 | 168.698 | 187.376 | 4,976.5 | 43.7 | 31.9 | 646.3 | 4.552 | - |

Ratios of two-visit-d against stock:

- c=1: prefill 0.2766, decode 0.6607, sustained 0.6961, wall 2.8783.
- c=8: prefill 0.2677, decode 0.5217, sustained 0.6095, wall 3.2542.

Against the old split from campaign 0032: c=1 TTFT 22.476, sustained 160.84,
prefill 5,727. c=8 TTFT 95.768, sustained 604.14.

## Chat probe

Temperature 0, 32 tokens. Both arms produced the same first 32 tokens,
tokens_sha256 25db2d25, text_sha256 9732e673, with different first-token
logprobs, no NaN, and empty content outside reasoning false. The
loop_prev_delta line is absent from the boot logs, and the carry key is
present in the source at model.py on 3 lines.

## Restore

Health 200, model deepseek-v4.1-flash, prod_restored 1, containment fails 0.

## Analysis

The two visits cost two pipeline hops per prefill chunk. At 14 chunks that
adds about 9.7 s over the old split, 32.2 against 22.5 s TTFT, on Gen2 x4.
The design estimate of 2.64 s wire for 62.85 chunks was off by more than 10x
on this link.

Pool growth is 23 percent, not the expected 57 percent. Carry buffers cover
47k tokens, so the shortfall comes from doubled graph capture memory and
per-visit metadata.

Decode at c=8 improves against the old split, 646 against 604, but stays at
0.61x stock.

Verdict: D does not make the looped lane competitive. TTFT is 32 s against
stock 8.9 s, and the pool gain is a quarter, not a half.

What would change it: fewer prefill chunks per visit, overlap of the backward
hop with compute, or a link with more bandwidth. None is in hand.

Caveat from earlier: decode is not boot-to-boot reproducible, acceptance 4.7
to 4.8.
