# Opportunity handoff: pipeline bubbles at multi-session load

Date: 2026-12-04. For: local model work. Server touch: none needed to start this.

## Why this exists

This rig is not aimed at single-stream serving. It must hold about 4 to 5 agent
sessions at once. The optimization campaigns of 2026-12-03/04 were judged mostly on
one and seven stream cells. One measured question stayed open: at the real target
load, how much idle time does the four-stage pipeline still contain, and is it
worth reclaiming in software?

## What is already measured

- The four pipeline stages run as a chain. Each stage waits for the one before it.
  At n7 the last stage takes about 8.9 ms against about 6.0 ms on the others
  (benchmark/results.md:763-780).
- Per decode step, total busy compute is about 1.87 cards of 4 (phi = 1.867,
  benchmark/experiments/0002-n7-diagnostic-FINDINGS.md). More than two cards sit
  idle during a step.
- At one stream, the interconnect spin/wait is about 98 ms of a 130 ms cycle
  (benchmark/results.md:764) and about 35.6% of prefill time
  (benchmark/results.md:1271).
- The scheduler gives each stream a fixed pipeline slot, its step count modulo 4
  (decode_stagger = pp_size; benchmark/experiments/0004-unsplit-step-SPEC.md).
  With 4 to 5 streams, several slots carry one stream only.
- More streams already fill some bubbles by themselves. At 11 residents the
  zero-token call share fell from 0.500 to 0.021
  (benchmark/experiments/0004-unsplit-step-FINDINGS.md, session 5).
- Merging scheduled calls into one bigger call made the cycle slower, not faster,
  because the movement between calls is what overlaps the cards
  (arm C, same findings document). Do not revive that idea.

## Verdicts to reconcile before designing

- An older note said there is "no comms lever"
  (benchmark/results.md:772). It is about cutting interconnect traffic. It does not
  rule out scheduling useful work into the waiting windows.
- The serial-sum rule in benchmark/THEORY.md holds for one stream only. Step
  duration is set by the slowest stage, not the sum.
- Arm B measured that raising the request cap lets more streams share the pipeline
  (benchmark/experiments/0004-unsplit-step-FINDINGS.md, session 5). Its
  configuration is not shipped.

## The idea to evaluate

Overlap the next step's stage-0 work with the current step's last-stage wait.
Options, cheapest first:

1. A scheduler change that lets an idle stage pick up another stream's chunk
   instead of a zero-token call.
2. A hybrid pipeline schedule: start the next micro-step on early stages while the
   last stage is still generating draft candidates.

Separately, check whether stage balance (39/36/36/33 layers plus heads) matters at
4 to 5 concurrent streams. It matters at one stream. It is not known at five.

## How to measure

Use the instruments this project already has:

- Empty-slot count: the metric `vllm:zero_token_steps_total` on the counter tree
  (commit 55caef5ca1 in worktree wt-unsplit; export it as a patch first).
- Fill and idle split: `vllm-pp-trace-analyze` (tools catalog) over profiler traces.
- Speed: paired cells at 4 to 7 streams with the integrated-cycle estimator
  (benchmark/bench.py as patched in 0005B). Never trust a single draw: the same
  software measured 20% apart across runs.
- Current census run: `benchmark/experiments/0006-c5-census.sh` measures the
  zero-token share at 5 and 6 streams. Read its result before starting design work.

## Deliverable wanted

A design note and a CPU-feasible prototype sketch. No server boots are required to
start. Put the note in this repo as `experiments/0007-pp-bubble-design.md` and
report the result to the orchestrator.

## Known traps

- A merged call is slower. Movement between calls is where overlap happens.
- The no-op call is about 0.07 ms of host work. Making it cheaper is not worth it.
- The torch profiler inflates its own window by about 8.6%. Do not read timing
  from a profiled boot.
- Pipeline depth and async scheduling change the census, not the split. Do not
  expect them to un-latch streams.
