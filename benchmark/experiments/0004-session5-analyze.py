#!/usr/bin/env python3
"""Count reads for 0004 session 5: residents, preempts, cadence, TTFT.

Reads logs/session5/{rows.tsv,pool-*.csv,n7-*.log,c11-*.log}. No timing verdict:
session 4 6 voids a single n7 draw below ~7%, so this prints counts and shares.
"""

import csv
import json
import re
import sys
from pathlib import Path

PP_CALLS = 4


def samples(path):
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    out = []
    for r in rows:
        try:
            out.append({
                "t": float(r["time"]),
                "run": int(float(r["running"])),
                "wait": int(float(r["waiting"])),
                "gen": int(float(r["gen_tokens"])),
                "prompt": int(float(r["prompt_tokens"])),
                "usage": float(r["usage"]),
                "preempt": int(float(r["preempt"])),
                "iters": int(float(r["iter_count"])),
                "zero": int(float(r["zero_steps"])),
            })
        except (KeyError, ValueError):
            continue
    return out


def residency(path, want):
    rows = samples(path)
    hist, dtot, dgen, dfor, dzer = {}, {}, {}, {}, {}
    for prev, cur in zip(rows, rows[1:]):
        dt = cur["t"] - prev["t"]
        dp = cur["prompt"] - prev["prompt"]
        dg = cur["gen"] - prev["gen"]
        if dt <= 0 or dp != 0 or dg <= 0:
            continue
        k = cur["run"]
        hist[k] = hist.get(k, 0) + 1
        dtot[k] = dtot.get(k, 0.0) + dt
        dgen[k] = dgen.get(k, 0) + dg
        dfor[k] = dfor.get(k, 0) + (cur["iters"] - prev["iters"])
        dzer[k] = dzer.get(k, 0) + (cur["zero"] - prev["zero"])
    if not hist:
        return {"error": "no-decode-sample"}
    counts = sorted(hist)
    mode = max(counts, key=lambda k: (hist[k], k))
    top = counts[-1]
    at = lambda k: {  # noqa: E731
        "samples": hist[k],
        "gen_s": round(dgen[k] / dtot[k], 1),
        "fwd_s": round(dfor[k] / dtot[k], 1),
        "zero_s": round(dzer[k] / dtot[k], 1),
        "noop_share": round(dzer[k] / max(1, dfor[k] + dzer[k]), 3),
        "cycle_ms": round(1000 * PP_CALLS * dtot[k] / max(1, dfor[k] + dzer[k]), 2),
    }
    return {
        "want": want,
        "max_run": top,
        "mode_run": mode,
        "hist": {k: hist[k] for k in counts},
        "decode_seconds": round(sum(dtot.values()), 1),
        "at_top": at(top),
        "at_want": at(want) if want in hist else None,
        "peak_usage": max((r["usage"] for r in rows), default=None),
        "preempt_delta": (rows[-1]["preempt"] - rows[0]["preempt"]) if rows else None,
        "top_two": {k: at(k) for k in counts[-2:]},
    }


ROW = re.compile(r"^\|\s*([0-9.]+)\s*\|\s*(\d+)\s*\|\s*([\d,]+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*([\d,]+)\s*\|\s*([\d,]+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*(\d+)\s*\|\s*(\d+)%\s*\|\s*([\d.-]+)\s*\|\s*(\d+)\s*\|")


def bench_row(path):
    for line in Path(path).read_text().splitlines():
        m = ROW.match(line)
        if m:
            f = lambda i: float(m.group(i).replace(",", ""))  # noqa: E731
            return {
                "each": f(3), "ttft_mean": f(4), "ttft_p95": f(5), "wall": f(6),
                "in_tps": f(7), "out_tps": f(8), "win": f(9), "sust": f(10),
                "acc": f(11), "preempt": f(12), "match": f(13), "accwin": f(14),
                "bg": f(15),
            }
    return {}


def burst(path, min_steps_s=40.0):
    rows = samples(path)
    runs, cur = [], None
    for prev, c in zip(rows, rows[1:]):
        dt = c["t"] - prev["t"]
        di = c["iters"] - prev["iters"]
        dg = c["gen"] - prev["gen"]
        dz = c["zero"] - prev["zero"]
        ok = dt > 0 and di / dt >= min_steps_s
        if ok:
            cur = cur or {"s": 0.0, "gen": 0, "iters": 0, "zero": 0}
            cur["s"] += dt
            cur["gen"] += dg
            cur["iters"] += di
            cur["zero"] += dz
        elif cur:
            runs.append(cur)
            cur = None
    if cur:
        runs.append(cur)
    if not runs:
        return {"error": "no-all-decode-run"}
    b = max(runs, key=lambda r: r["gen"] / r["s"])
    counted = any(c["zero"] for c in samples(path))
    per_cycle = PP_CALLS if counted else 2
    steps = b["iters"] + (b["zero"] if counted else 0)
    cycles = steps / per_cycle
    return {
        "runs": len(runs),
        "seconds": round(b["s"], 1),
        "gen_s": round(b["gen"] / b["s"], 1),
        "basis": f"{per_cycle}-steps-per-cycle" + ("" if counted else "(no-call-counter)"),
        "real_steps_s": round(b["iters"] / b["s"], 1),
        "tok_per_real_call": round(b["gen"] / max(1, b["iters"]), 1),
        "steps_s": round(steps / b["s"], 1),
        "zero_s": round(b["zero"] / b["s"], 1) if counted else None,
        "noop_share": round(b["zero"] / steps, 3) if counted else None,
        "cycle_ms": round(1000 * b["s"] / cycles, 2),
        "tok_per_cycle": round(b["gen"] / cycles, 1),
        "tokens": b["gen"],
    }


def ttft_dist(path):
    d = json.loads(Path(path).read_text())
    for row in d["rows"]:
        t = sorted(row.get("ttfts_s") or [])
        if not t:
            continue
        return {
            "n": len(t), "min": round(t[0], 1), "median": round(t[len(t) // 2], 1),
            "max": round(t[-1], 1), "mean": round(row["ttft_mean_s"], 1),
            "p95": round(row["ttft_p95_s"], 1),
            "sust_agg": row["sustained_agg_tps"], "win": round(row["win_avg_tps_per_req"], 1),
            "bg": row["bg_drafts_pre"] + row["bg_drafts_post"],
            "preempts": row["preemptions"], "match": row["tail_match_frac"],
            "acc": round(row["mean_acceptance_length"], 2),
        }
    return {}


def main(outdir):
    out = Path(outdir)
    salts = {}
    with open(out / "rows.tsv") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            salts[f"{r['label']}/{r['shape']}"] = r
    for key, row in salts.items():
        salt, shape = key.split("/")
        csvp = out / f"pool-{row['salt']}.csv"
        want = int(row["conc"])
        print(f"== {key} salt={row['salt']} shape={shape} fills={row['fill']} "
              f"conc={want} bootmark={row['bmsame']}")
        if csvp.exists():
            res = residency(csvp, want)
            print(f"   residency {res}")
            print(f"   alldecode {burst(csvp)}")
        jrow = out / f"cell-{row['salt']}.json"
        if jrow.exists():
            print(f"   ttft      {ttft_dist(jrow)}")
        blog = out / f"{shape}-{row['salt']}.log"
        if blog.exists():
            print(f"   bench     {bench_row(blog)}")
        cols = ("noop_share", "real_share", "calls_per_s", "cycle_ms", "dzero",
                "dforwards", "plateau")
        print("   cell      " + " ".join(f"{c}={row.get(c)}" for c in cols))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parents[2]
         / "logs/smoke-container/session5")
