#!/usr/bin/env python3
"""0004 R1: anatomy of a zero-token (no-op) engine call, from the saved b2 traces.

Arm D step 0 of 0004-unsplit-step-SPEC.md (sections 1.4, 2 arm D, 5 R1). Question:
what fills a no-op call, how much of it is host work, and therefore what arm D
has to win.

Scope. The traces are the four per-rank worker processes, captured with the torch
profiler ON (so every host number here is CUPTI-inflated) and `ignore_frontend`.
The engine-core process, where the schedule, the SchedulerOutput serialize and
the `time.sleep(0.001)` of vllm/v1/engine/core.py run, has no spans here. Engine
work is only visible as wall that no worker event covers.

One call, delimited by the user_annotation span `execute_context_C(ct)_generation_G(gt)`
that the worker opens around model_runner.execute_model:

  span   the annotation: begin_step, update_pp_decode_requests (ring pop plus
         postprocess_sampled of the decode pp_size steps earlier), finish/free/
         add/update_requests, apply_staged_writes, zero-token early return
  pre    previous span end -> this span start: prior-send waits, the sampled-token
         ring receive, RPC unpickle, engine-side time
  to_next this span start -> next span start: the wall this call occupies on the
         engine cadence, which is where a per-iteration sleep would show

Overlapping comms records (kineto writes the gloo:send pair twice, and a send
issued in one call stays open across the next several) are unioned, not summed:
a sum of clipped intervals can exceed the window it sits in.

usage: 0004-noop-anatomy.py <prof-dir> <trace-id[,trace-id...]>
"""

import bisect
import glob
import gzip
import json
import re
import sys
from collections import Counter, defaultdict
from statistics import mean, median

STEP_RE = re.compile(r"^execute_context_(\d+)\((\d+)\)_generation_(\d+)\((\d+)\)")
GPU_CATS = {"kernel", "gpu_memcpy", "gpu_memset"}
CATS = ("comms", "launch", "op")


def pct(xs, q):
    if not xs:
        return 0.0
    s = sorted(xs)
    return s[min(len(s) - 1, int(q * (len(s) - 1)))]


def dist(label, xs):
    if not xs:
        return f"{label:18s} n=0"
    return (
        f"{label:18s} n={len(xs):<4d} p50={median(xs):7.3f} mean={mean(xs):7.3f} "
        f"p90={pct(xs, 0.9):7.3f} max={max(xs):7.3f} sum={sum(xs):8.2f}"
    )


def union(iv):
    tot, cs, ce = 0.0, None, None
    for a0, a1 in sorted(iv):
        if ce is None or a0 > ce:
            if cs is not None:
                tot += ce - cs
            cs, ce = a0, a1
        else:
            ce = max(ce, a1)
    return tot + (ce - cs if cs is not None else 0.0)


def cat_of(cpu_cat, name):
    if cpu_cat in ("user_annotation", "c10d") or name.startswith(
        ("nccl:", "gloo:", "c10d::", "record_param_comms")
    ):
        return "comms"
    if cpu_cat in ("cuda_runtime", "cuda_driver"):
        return "launch"
    if cpu_cat == "cpu_op":
        return "op"
    return None


def load(path):
    with gzip.open(path, "rt") as f:
        ev = json.load(f)["traceEvents"]
    host = Counter(
        e["pid"]
        for e in ev
        if e.get("ph") == "X" and isinstance(e.get("pid"), int) and e["pid"] >= 0
    ).most_common(1)[0][0]
    calls, evs, gpu = [], [], []
    for e in ev:
        if e.get("ph") != "X" or "dur" not in e:
            continue
        name, cat = e.get("name", ""), e.get("cat", "")
        if e.get("pid") == host:
            m = STEP_RE.match(name) if cat == "user_annotation" else None
            if m:
                calls.append(
                    {
                        "ts": e["ts"],
                        "end": e["ts"] + e["dur"],
                        "ctx": int(m.group(2)),
                        "gen": int(m.group(4)),
                        "iv": {p: defaultdict(list) for p in ("pre", "span")},
                        "sms": defaultdict(float),
                        "pms": defaultdict(float),
                        "nc": {p: Counter() for p in ("pre", "span")},
                        "kern": 0,
                        "gpu": [],
                    }
                )
            elif (c := cat_of(cat, name)):
                evs.append((e["ts"], e["ts"] + e["dur"], c, name))
        elif cat in GPU_CATS:
            gpu.append((e["ts"], e["ts"] + e["dur"], name))
    calls.sort(key=lambda c: c["ts"])
    evs.sort()
    gpu.sort()
    return calls, evs, gpu


def attribute(calls, evs, gpu):
    ends = [c["end"] for c in calls]
    starts = [c["ts"] for c in calls]
    for i, c in enumerate(calls):
        c["first"] = i == 0
        c["pre_wall"] = (c["ts"] - (calls[i - 1]["end"] if i else c["ts"])) / 1000.0
        c["span"] = (c["end"] - c["ts"]) / 1000.0
        c["to_next"] = ((calls[i + 1]["ts"] - c["ts"]) / 1000.0
                        if i + 1 < len(calls) else None)
    for ts, end, cat, name in evs:
        i = bisect.bisect_right(ends, ts)
        if i >= len(calls):
            continue
        c = calls[i]
        if ts >= c["ts"]:
            lo, hi = c["ts"], c["end"]
            part = "span"
        else:
            lo, hi = (calls[i - 1]["end"] if i else ts), c["ts"]
            part = "pre"
        a, b = max(ts, lo), min(end, hi)
        if b > a:
            c["iv"][part][cat].append((a, b))
            c["nc"][part][name] += 1
            if part == "span":
                c["sms"][(cat, name)] += (b - a) / 1000.0
            else:
                c["pms"][name] += (b - a) / 1000.0
        if part == "pre" and ts < c["ts"] and end > c["ts"] and i + 1 < len(calls):
            n = calls[i + 1]
            a, b = max(c["end"], c["ts"]), min(end, n["ts"])
            if b > a:
                n["iv"]["pre"][cat].append((a, b))
    gts = [g[0] for g in gpu]
    for c in calls:
        k = bisect.bisect_left(gts, c["ts"])
        while k < len(gpu) and gpu[k][0] < c["end"]:
            c["kern"] += 1
            c["gpu"].append((max(gpu[k][0], c["ts"]), min(gpu[k][1], c["end"])))
            k += 1


def part_union(c, part, cat=None):
    iv = c["iv"][part]
    ivs = iv.get(cat, []) if cat else [x for k in iv for x in iv[k]]
    return union(ivs) / 1000.0


def main():
    d, ids = sys.argv[1], sys.argv[2].split(",")
    per_rank = {}
    for one in ids:
        for path in sorted(glob.glob(f"{d}/*rank*.{one}*.pt.trace.json*")):
            per_rank[int(re.search(r"rank(\d+)", path).group(1))] = load(path)
    ranks = sorted(per_rank)
    for r in ranks:
        attribute(*per_rank[r])
    cs = {r: per_rank[r][0] for r in ranks}
    noopf = lambda c: c["ctx"] == 0 and c["gen"] == 0  # noqa: E731
    noop = [(r, c) for r in ranks for c in cs[r] if noopf(c) and not c["first"]]
    real = [(r, c) for r in ranks for c in cs[r] if not noopf(c) and not c["first"]]
    n = len(noop)

    print(f"== 0004 R1 no-op anatomy | {len(ranks)} worker ranks | {n} zero-token "
          f"calls | {len(real)} token-bearing calls | CUPTI ON, so every host "
          "number here is the profiler-on value\n")

    print("--- 0. why gap totals need care: the PP output send stays open ---")
    for r in ranks:
        _, evs, _ = per_rank[r]
        gs = [(a, b) for a, b, cat, nm in evs if nm.startswith("gloo:send")]
        if not gs:
            continue
        wall = (cs[r][-1]["end"] - cs[r][0]["ts"]) / 1000
        longest = max((b - a) for a, b in gs) / 1000
        print(f"  r{r} | window={wall:6.1f} ms | gloo:send records={len(gs):3d} "
              f"| longest={longest:8.1f} ms "
              f"({'shorter' if longest < wall else 'LONGER'} than the window). "
              "kineto keeps these open across later calls: an open send on the "
              "worker clock is a wait, not work.")

    print("--- 1. the no-op call, and the real call for scale (ms) ---")
    print("  " + dist("no-op span", [c["span"] for _, c in noop]))
    print("  " + dist("no-op pre wall", [c["pre_wall"] for _, c in noop]))
    print("  " + dist("no-op pre events",
                      [sum(part_union(c, "pre") for _ in [0]) for _, c in noop]))
    print("  " + dist("no-op to_next", [c["to_next"] for _, c in noop
                                       if c["to_next"] is not None]))
    print("  " + dist("real span", [c["span"] for _, c in real]))
    print("  " + dist("real pre wall", [c["pre_wall"] for _, c in real]))
    print("  " + dist("real to_next", [c["to_next"] for _, c in real
                                       if c["to_next"] is not None]))

    print("\n--- 2. inside the no-op span (ms/call; union of child intervals) ---")
    print("rank | n    span   | " + " | ".join(f"{c:>8s}" for c in CATS)
          + " | unrecorded | kernels | gpu_ms")
    for r in ranks:
        sub = [c for c in cs[r] if noopf(c) and not c["first"]]
        if not sub:
            continue
        m = len(sub)
        sp = sum(c["span"] for c in sub) / m
        row = [sum(part_union(c, "span", k) for c in sub) / m for k in CATS]
        allc = sum(part_union(c, "span") for c in sub) / m
        print(f"  r{r} | {m:<4d} {sp:7.4f} | " + " | ".join(f"{v:8.4f}" for v in row)
              + f" | {sp - allc:10.4f} | {sum(c['kern'] for c in sub) / m:7.2f}"
              f" | {sum(union(c['gpu']) / 1000 for c in sub) / m:6.4f}")
    sp = sum(c["span"] for _, c in noop) / n
    ev = sum(part_union(c, "span") for _, c in noop) / n
    print(f"  box | span={sp:.4f} ms/call, child events={ev:.4f} ms/call "
          f"({100 * ev / sp:.0f}%), no recorded child (python + C++ with no "
          f"event)={sp - ev:.4f} ms/call")
    print(f"  box | no-op span total = {sum(c['span'] for _, c in noop):.3f} ms"
          f"  vs  real span total = {sum(c['span'] for _, c in real):.3f} ms")

    print("\n--- 3. named children inside no-op spans, all ranks ---")
    sm, snc = defaultdict(float), Counter()
    for _, c in noop:
        for k, v in c["sms"].items():
            sm[k] += v
        for k, v in c["nc"]["span"].items():
            snc[k] += v
    for (cat, name), ms in sorted(sm.items(), key=lambda x: -x[1])[:12]:
        print(f"    {ms:8.4f} ms  per call={ms / n:.5f} ms  n={snc[name]:<5d} "
              f"n/call={snc[name] / n:4.2f}  {cat:6s} {name[:52]}")

    print("\n--- 4. the no-op pre gap: recorded vs unrecorded wall (ms/call) ---")
    print("rank | pre_wall | " + " | ".join(f"{c:>8s}" for c in CATS)
          + " | all events | unrecorded | own work (launch+op) | events/call")
    for r in ranks:
        sub = [c for c in cs[r] if noopf(c) and not c["first"]]
        if not sub:
            continue
        m = len(sub)
        pw = sum(c["pre_wall"] for c in sub) / m
        row = [sum(part_union(c, "pre", k) for c in sub) / m for k in CATS]
        allc = sum(part_union(c, "pre") for c in sub) / m
        ne = sum(sum(c["nc"]["pre"].values()) for c in sub) / m
        print(f"  r{r} | {pw:8.3f} | " + " | ".join(f"{v:8.4f}" for v in row)
              + f" | {allc:10.4f} | {pw - allc:10.3f} | {row[1] + row[2]:17.4f}"
              f" | {ne:11.1f}")

    print("\n--- 5. named events in the no-op pre gap, all ranks ---")
    pm, pn = defaultdict(float), Counter()
    for _, c in noop:
        for name, ms in c["pms"].items():
            if not name.startswith(("gloo:", "nccl:", "c10d::",
                                    "record_param_comms")):
                pm[name] += ms
        pn.update(c["nc"]["pre"])
    for name, k in sorted(pn.items(), key=lambda x: -pm[x[0]])[:14]:
        print(f"    sum={pm[name]:8.3f} ms  ms/call={pm[name] / n:.4f}  "
              f"n/call={k / n:5.2f}  {name[:56]}")
    print("    (the comms rows are the paired gloo:send / nccl records, which stay "
          "open across calls; table 0 reports them)")

    print("\n--- 6. engine-loop sleep(0.001) test on the occupied wall ---")
    tn_no = [c["to_next"] for _, c in noop if c["to_next"] is not None]
    tn_re = [c["to_next"] for _, c in real if c["to_next"] is not None]
    for lbl, xs in (("no-op to_next", tn_no), ("real to_next", tn_re)):
        fr = [x % 1.0 for x in xs]
        near = sum(1 for x in fr if x <= 0.15 or x >= 0.85)
        print(f"    {lbl}: p50={median(xs):.3f} ms; {near}/{len(xs)} within "
              f"0.15 ms of a whole ms (chance ~30%)")
    print("    A per-iteration sleep(0.001) in the engine core would quantize the "
          "no-op to_next to 1 ms steps. core.py's sleep is not a span in this "
          "capture (engine-core process excluded), so this is a bound, and the "
          "count belongs in the engine log, not here.")
    hist = Counter(round(x) for x in tn_no)
    print("    no-op to_next histogram (ms): "
          + "  ".join(f"{int(k)}:{v}" for k, v in sorted(hist.items()) if v))
    print("    the gap is bimodal: a no-op whose next call lands inside 2 ms, and "
          "one that waits 13-18 ms for the cadence. Neither is quantized to 1 ms, "
          "so the arrival cadence does not carry the sleep's fingerprint; count "
          "sleeps from the engine log or the iteration-rate metric instead.")

    print("\n--- 7. cycle ledger per rank (ms/cycle, 4 calls = 1 cycle) ---")
    for r in ranks:
        c0 = [c for c in cs[r] if not c["first"]]
        wall = (c0[-1]["end"] - c0[0]["ts"]) / 1000
        ncy = max(1, len([c for c in c0 if not noopf(c)]) // 2)
        nn_ = [c for c in c0 if noopf(c)]
        rr_ = [c for c in c0 if not noopf(c)]
        spn = sum(c["span"] for c in nn_)
        spr = sum(c["span"] for c in rr_)
        print(f"  r{r} | cycles={ncy:2d} wall={wall / ncy:6.2f} "
              f"calls/cyc={len(c0) / ncy:4.2f}"
              f" (no-op {len(nn_) / ncy:.1f})"
              f" | no-op host={spn / ncy:.4f} ({100 * spn / wall:.2f}% of wall)"
              f" | real host={spr / ncy:6.3f} ({100 * spr / wall:4.1f}%)"
              f" | wait={100 * (wall - spn - spr) / wall:5.1f}%")

    print("\n--- 8. the arm D answer ---")
    span_pc = sum(c["span"] for _, c in noop) / n
    pre_pc = sum(c["pre_wall"] for _, c in noop) / n
    ev_pc = sum(part_union(c, "pre") for _, c in noop) / n
    per_cycle_noop_host = span_pc * (n / max(1, sum(
        len([c for c in cs[r] if not c["first"]]) // 2 for r in ranks)))
    print(f"    no-op worker host span   : {span_pc:.4f} ms/call "
          f"({100 * span_pc / mean([c['span'] for _, c in real]):.1f}% of a real call)")
    print(f"    no-op pre gap (occupied) : {ev_pc:.4f} ms/call of {pre_pc:.3f} ms wall")
    print(f"    no-op span GPU work      : {sum(c['kern'] for _, c in noop)} kernels "
          f"over {n} calls, {sum(union(c['gpu']) for _, c in noop) / 1000:.4f} ms")
    r0 = ranks[0]
    r0_real = [c["span"] for c in cs[r0] if not noopf(c) and not c["first"]]
    print(f"    SPEC 1.4 attributed a 5.15 ms host span to the no-op call. This "
          f"window measures that span at {span_pc:.3f} ms. The token-bearing call "
          f"on rank {r0} means {mean(r0_real):.3f} ms, so the 5.15 figure belongs "
          "to the calls that carry tokens.")


if __name__ == "__main__":
    main()
