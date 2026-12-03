#!/usr/bin/env python3
"""0002 n7 diagnostic: U (distinct experts per layer-step) from the union probe.

The exit dumps (/tmp/moe-union-rank<r>.json) keep, per local layer, the list of
distinct counts of every accepted drain in acceptance order. The boot's
MOE-UNION log lines carry rows= and step= for the same sequence, so joining the
two by index gives U per layer per rows-class. That separates decode samples
from prefill samples and lets an outlier be attributed to a rows class instead
of being averaged away.

usage: 0002-n7-diag-u.py <dump-dir> <log-file> [--since HH:MM:SS] [--until HH:MM:SS] [--join]
--since and --until scope both tables. The per-layer list join is index based and
only valid when the log filter starts at the boot's first accepted drain, so it
runs on --join alone. The log-derived table is window safe.
"""
import json
import re
import sys
from collections import defaultdict

LINE_RE = re.compile(
    r"(?P<t>\d\d:\d\d:\d\d) .*MOE-UNION rank=(?P<r>\d+) step=(?P<s>\d+) "
    r"rows=(?P<rows>\d+) topk=(?P<k>\d+) accepted=1 distinct_total=(?P<dt>\d+) "
    r"per_layer=(?P<pmin>\d+),(?P<pmax>\d+),(?P<pmean>[\d.]+) "
    r"layers=(?P<ok>\d+)/(?P<loc>\d+)")


def pct(xs, p):
    xs = sorted(xs)
    if not xs:
        return float("nan")
    return xs[min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1))))]


def arg(name, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


def main():
    dumps, logf = sys.argv[1], sys.argv[2]
    since, until = arg("--since"), arg("--until")
    samples = defaultdict(list)
    for line in open(logf, errors="replace"):
        m = LINE_RE.search(line)
        if not m:
            continue
        t = m["t"]
        if since and t < since or until and t > until:
            continue
        samples[int(m["r"])].append(m)

    data = {r: json.load(open(f"{dumps}/moe-union-rank{r}.json")) for r in samples}
    print("rank | log lines | dump samples | layers | accepted/rejected/dropped")
    for r in sorted(samples):
        d = data[r]
        n = [len(v) for v in d["distinct_counts"].values()]
        print(f"  r{r} {len(samples[r]):10d} {max(n):12d} {d['local_layers']:7d} "
              f"{d['accepted']:9d}/{d['rejected']}/{d['dropped']}")

    lr = defaultdict(list)
    for r in samples:
        for m in samples[r]:
            lr[int(m["rows"])].append((int(m["dt"]) / int(m["ok"]),
                                       int(m["pmin"]), int(m["pmax"])))
    print("\nFrom log lines: mean distinct per layer = distinct_total/layers_ok")
    print("rows | drains | mean-per-layer p50/p90/mean | per-drain min p50 | "
          "per-drain max p50 | 48x mean")
    for rows in sorted(lr, key=lambda x: -len(lr[x])):
        if len(lr[rows]) < 3:
            continue
        v = [x[0] for x in lr[rows]]
        print(f"{rows:6d} | {len(v):6d} | {pct(v,50):8.1f} {pct(v,90):8.1f} "
              f"{sum(v)/len(v):8.2f} | {pct([x[1] for x in lr[rows]],50):16.1f} | "
              f"{pct([x[2] for x in lr[rows]],50):15.1f} | {48*sum(v)/len(v):7.1f}")

    by_rows = defaultdict(lambda: defaultdict(list))
    outliers = []
    if "--join" not in sys.argv:
        return
    for r in sorted(samples):
        lists = {int(k): v for k, v in data[r]["distinct_counts"].items()}
        for i, m in enumerate(samples[r]):
            for l, vals in lists.items():
                if i < len(vals):
                    by_rows[int(m["rows"])][l].append(vals[i])
                    if vals[i] > 200:
                        outliers.append((int(m["rows"]), r, l, vals[i], m["t"], m["s"]))

    print(f"\nU per layer-step by rows class (window {since or 'boot start'}"
          f"..{until or 'end'}), pooled over layers and ranks")
    print("rows | layer-samples | p50 | p90 | mean | min | max | 48x mean")
    keyed = sorted(by_rows, key=lambda x: -sum(len(v) for v in by_rows[x].values()))
    for rows in keyed:
        allv = [v for l in by_rows[rows] for v in by_rows[rows][l]]
        if len(allv) < 12:
            continue
        print(f"{rows:6d} | {len(allv):11d} | {pct(allv,50):5.1f} "
              f"| {pct(allv,90):5.1f} "
              f"| {sum(allv)/len(allv):6.2f} | {min(allv):5.1f} | {max(allv):5.1f} "
              f"| {48*sum(allv)/len(allv):7.1f}")

    if outliers:
        cnt = defaultdict(int)
        for o in outliers:
            cnt[o[0]] += 1
        print("\nU>200 samples by rows class:", dict(cnt))
        print("first/last:", outliers[:3], outliers[-3:])


if __name__ == "__main__":
    main()
