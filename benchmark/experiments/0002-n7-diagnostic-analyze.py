#!/usr/bin/env python3
"""0002 n7 diagnostic: phi, duty, in-situ g and the kernel-side U bound from traces.

SPEC 6.2: recompute phi by clipping kernels to step windows rather than trusting
phase_report's whole-capture budgets. NCCL kernels longer than WAITER_US are
pipeline wait spin, not compute, so busy excludes them and reports them apart.

PP staggers each rank's step annotations, so work is aggregated over the engine
cycle (two consecutive real steps), which is alignment invariant.

usage: 0002-n7-diagnostic-analyze.py <prof-dir> <trace-id[,id...]> [layers=r0,r1,r3]
"""
import gzip
import json
import re
import sys
from collections import defaultdict
from glob import glob

STEP_RE = re.compile(r"^execute_context_(\d+)\((\d+)\)_generation_(\d+)\((\d+)\)")
GPU_CATS = {"kernel", "gpu_memcpy", "gpu_memset"}
WAITER_US = 2000.0
DENSE_GB = 7.484
CATS = [
    ("moe", r"topkGating|moe_align|count_and_sort|expert|moe_fused|Quantiz"),
    ("qsa-attn", r"qsa|persistent_topk"),
    ("gdn/state", r"gdn|causal_conv|hc_|delta|chunk|scan|post_update"),
    ("humming", r"humming"),
    ("gemm-bf16", r"gemm|nvjet|cutlass|Matmul|matmul"),
    ("marlin-int8", r"[Mm]arlin"),
    ("copy/memset", r"[Mm]emcpy|[Mm]emset|cast|[Cc]opy"),
]
NCCL_RE = re.compile(r"nccl", re.I)


def cat_of(name):
    for c, pat in CATS:
        if re.search(pat, name):
            return c
    return "other"


def union(intervals):
    total, cs, ce = 0.0, None, None
    for a0, a1 in sorted(intervals):
        if ce is None or a0 > ce:
            if cs is not None:
                total += ce - cs
            cs, ce = a0, a1
        else:
            ce = max(ce, a1)
    return total + (ce - cs if cs is not None else 0.0)


def load(path):
    with gzip.open(path, "rt") as f:
        ev = json.load(f)["traceEvents"]
    ann, gpu = [], []
    for e in ev:
        if e.get("ph") != "X" or "dur" not in e:
            continue
        cat, name = e.get("cat", ""), e.get("name", "")
        if cat in GPU_CATS:
            gpu.append((e["ts"], e["ts"] + e["dur"], name))
        elif cat == "user_annotation":
            m = STEP_RE.match(name)
            if m:
                ann.append((e["ts"], int(m.group(3)), int(m.group(4))))
    ann.sort()
    gpu.sort()
    return ann, gpu


def main():
    d = sys.argv[1]
    data = {}
    for one in sys.argv[2].split(","):
        for path in sorted(glob(f"{d}/*rank*.{one}*.pt.trace.json*")):
            data[int(re.search(r"rank(\d+)", path).group(1))] = load(path)
    nl = ([int(x) for x in sys.argv[3].split(",")]
          if len(sys.argv) > 3 else [12] * len(data))
    ranks = sorted(data)
    real = {r: [a for a in data[r][0] if a[2] > 0] for r in ranks}
    empty = {r: [a for a in data[r][0] if a[2] == 0] for r in ranks}
    w0 = max(real[r][0][0] for r in ranks)
    w1 = min(real[r][-1][0] for r in ranks)
    inw = {r: [a for a in real[r] if w0 <= a[0] <= w1] for r in ranks}
    ncy = min(len(inw[r]) for r in ranks) // 2
    wall = (w1 - w0) / 1e3
    wcycle = wall / ncy
    cls = defaultdict(int)
    for r in ranks:
        for i in range(0, 2 * ncy, 2):
            cls[(inw[r][i][2], inw[r][i + 1][2])] += 1
    nem = sum(1 for a in empty[ranks[0]] if w0 <= a[0] <= w1)
    print(f"== window {wall:.1f} ms, {ncy} cycles/rank (real steps/rank "
          f"{[len(inw[r]) for r in ranks]}), cycle row-classes {dict(cls)}, "
          f"empty calls {nem} ({nem/ncy:.1f}/cycle)")

    busy, spin, cat = {}, {}, defaultdict(float)
    for r in ranks:
        b, sp = [], 0.0
        for gs, ge, name in data[r][1]:
            lo, hi = max(gs, w0), min(ge, w1)
            if hi <= lo:
                continue
            if NCCL_RE.search(name) and ge - gs > WAITER_US:
                sp += hi - lo
                continue
            b.append((lo, hi))
            cat[(r, cat_of(name))] += hi - lo
        busy[r] = union(b) / 1e3
        spin[r] = sp / 1e3
    tot = sum(busy.values())
    print(f"cycle wall={wcycle:.2f} ms   (tokens/cycle at acc 4.97: "
          f"{7 * 4.97:.1f} -> {7 * 4.97 / wcycle * 1000:.0f} tok/s)")
    print("rank | busy_ms/cycle | duty | spin_ms/cycle | idle_ms/cycle | "
          "hum+moe ms/cyc (U' tot) | gemm ms/cyc (g)")
    for i, r in enumerate(ranks):
        hm = (cat[(r, "humming")] + cat[(r, "moe")]) / 1e3 / ncy
        gm = cat[(r, "gemm-bf16")] / 1e3 / ncy
        dense = DENSE_GB * nl[i] / 48 * 2
        print(f"  r{r} {busy[r]/ncy:13.2f} {busy[r]/wall:10.3f} {spin[r]/ncy:14.2f} "
              f"{(wall-busy[r])/ncy:14.2f} {hm:13.2f} ({hm/nl[i]*1e3/4.06:5.1f}) "
              f"{gm:11.2f} ({dense/gm*1e3:5.0f} GB/s)")
    print(f"phi = sum busy/wall = {tot/wall:.3f} cards   "
          f"box busy/cycle={tot/ncy:.2f} ms-card   "
          f"skew={max(busy.values())/min(busy.values()):.3f}")
    print("category ms/cycle summed over ranks: " + " ".join(
        f"{c}={sum(cat[(r, c)] for r in ranks)/1e3/ncy:.2f}"
        for c in ("gemm-bf16", "humming", "moe", "qsa-attn", "gdn/state",
                  "marlin-int8", "copy/memset", "other")))


if __name__ == "__main__":
    main()
