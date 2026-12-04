#!/usr/bin/env python3
"""C5 census read for 0006: the zero-token-call share and forward rate per cell.

Reads a 0006-c5 directory (rows.tsv, pool-<cell>.csv, cell-<cell>.json). The
share table comes from a whole-cell window and from a plateau window: all-decode
pairs at running == concurrency with the prompt total unchanged. No timing
verdict is made. A single 1 s sample is noise at this cadence (OPS-AGENT rule 3),
so every column here is a ratio of integrated counters over a window.
"""

import csv
import json
import sys
from pathlib import Path

PP_CALLS = 4
DECODE_RATE_FLOOR = 2.0  # tokens per token-carrying call; below this a call is emptying out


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
                "iters": int(float(r["iter_count"])),
                "zero": int(float(r["zero_steps"])),
            })
        except (KeyError, ValueError):
            continue
    return out


def rates(a, b):
    dt = b["t"] - a["t"]
    if dt <= 0:
        return None
    real = b["iters"] - a["iters"]
    zero = b["zero"] - a["zero"]
    gen = b["gen"] - a["gen"]
    calls = real + zero
    return {
        "dt": dt, "gen": gen, "real": real, "zero": zero, "calls": calls,
        "gen_s": gen / dt,
        "real_s": real / dt,
        "gen_per_real": gen / real if real else float("nan"),
        "zero_s": zero / dt,
        "calls_s": calls / dt,
        "noop_share": zero / calls if calls else float("nan"),
        "cycle_ms": 1000 * PP_CALLS * dt / calls if calls else None,
        "tok_per_cycle": gen / calls * PP_CALLS if calls else None,
    }


def whole_cell(rows):
    return rates(rows[0], rows[-1])


def plateau(rows, want, floor=DECODE_RATE_FLOOR):
    """Start and end of the contiguous all-decode stretch at running == want.

    A pair starts the window when prompts are unchanged across it and the decode
    rate clears the floor, and the window grows while pairs keep that state.
    """
    picks = []
    for prev, cur in zip(rows, rows[1:]):
        r = rates(prev, cur)
        if r is None:
            continue
        ok = (prev["run"] == want and cur["run"] == want
              and prev["prompt"] == cur["prompt"] and r["gen_per_real"] >= floor)
        picks.append((prev, cur, ok))
    best = cur = None
    for prev, nxt, ok in picks:
        if ok:
            cur = cur or {"a": prev, "b": nxt}
            cur["b"] = nxt
        elif cur:
            if best is None or rates(**cur)["gen_s"] > rates(**best)["gen_s"]:
                best = cur
            cur = None
    if cur is not None and (best is None or rates(**cur)["gen_s"] > rates(**best)["gen_s"]):
        best = cur
    return rates(best["a"], best["b"]) if best else None


def json_cycle(path):
    d = json.loads(Path(path).read_text())
    row = (d.get("rows") or d.get("cells"))[-1]
    return row.get("cycle_int_ms")


def main(outdir):
    out = Path(outdir)
    rows = list(csv.DictReader(open(out / "rows.tsv"), delimiter="\t"))
    print("cell  conc  window        share  calls/s  fwd/s  gen/s  cycle4 ms  tok/cyc  cyc_int")
    shares = {}
    for row in rows:
        label = row["label"]
        want = int(row["conc"])
        csvp = out / f"pool-{label}.csv"
        cyc = out / f"cell-{label}.json"
        ci = json_cycle(cyc) if cyc.exists() else None
        if not csvp.exists():
            print(f"{label}     {want}     no sampler file")
            continue
        s = samples(csvp)
        for name, w in (("cell", whole_cell(s)), ("plateau", plateau(s, want))):
            if w is None:
                print(f"{label}     {want}     {name:12s}  no window")
                continue
            shares[(label, name)] = w["noop_share"]
            print(f"{label}     {want}     {name:12s}  {w['noop_share']:.3f}  {w['calls_s']:7.1f}"
                  f"  {w['real_s']:5.1f}  {w['gen_s']:5.0f}  {w['cycle_ms']:8.2f}  "
                  f"{w['tok_per_cycle']:6.1f}  {ci if ci is not None else 'absent'}")
    a, b = shares.get(("A", "plateau")), shares.get(("B", "plateau"))
    if a is not None and b is not None:
        delta = abs(a - b)
        verdict = "UNSTABLE" if delta > 0.05 else "stable"
        print(f"\nC5 stability: a={a:.3f} b={b:.3f} delta={delta:.3f} ({verdict}, gate 0.05)")
        mid = (a + b) / 2
        print(f"C5 midpoint share={mid:.3f}; idle fraction per 4-call cycle = "
              f"{mid * 2 / 4:.3f}; reclaimable wall = {mid * 0.5:.1%} of the cycle")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
