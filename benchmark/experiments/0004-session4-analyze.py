#!/usr/bin/env python3
"""0004 session 4: control-cloud statistics for the n7 target column.

Two estimators of the same quantity, wall time per emitted token at the
all-decode plateau, are read off the 5 s pool sampler of each cell:

  max   the fastest qualifying sample, the estimator sessions 2 and 3 judged on
  integ the whole qualifying window that contains that sample, sum(dg) / sum(dt)

The script reports the shipped-control dispersion under each, the arm row against
the control median, and the acceptance correlation, because the target column is
a rate over emitted tokens and tokens per cycle follow the draft acceptance of
whatever prompt the salt drew. Reference numbers are quoted from the FINDINGS
sections named in the constants.

Usage:
  python3 0004-session4-analyze.py --dir <session4 artifact dir>
"""

import argparse
import csv
import statistics
from pathlib import Path

S2_COUNTER_CYCLE = (42.73, 42.99, 43.04)
S2_CYCLE_NOTE = "session 2 2 and 3: control band and counter boot B4, ms/cycle"
S2_MSPT = 1.227
N7_COLUMNS = {
    "time": 0,
    "running": 1,
    "gen": 3,
    "prompt": 4,
    "iter_count": 8,
    "zero_steps": 10,
}
COL_LABEL, COL_SALT, COL_MODE, COL_SHAPE = 0, 1, 2, 3
COL_TTFT, COL_WALL, COL_IN, COL_WIN, COL_SUST = 7, 9, 10, 12, 13
COL_ACC, COL_MATCH = 14, 16
COL_CYCLE_MS, COL_MSPT = 27, 28


def num(value):
    return float(str(value).replace(",", "").replace("%", ""))


def samples(path):
    with open(path, newline="") as handle:
        for row in csv.reader(handle):
            if len(row) < 11 or row[0] == "time":
                continue
            yield [float(v) for v in row]


def plateau(path, want_running, has_counter):
    """Best qualifying 5 s sample and the integrated window around it."""
    rows = list(samples(path))
    rates = []
    for i in range(1, len(rows)):
        prev, cur = rows[i - 1], rows[i]
        dt = cur[N7_COLUMNS["time"]] - prev[N7_COLUMNS["time"]]
        if dt <= 0:
            continue
        dgen = cur[N7_COLUMNS["gen"]] - prev[N7_COLUMNS["gen"]]
        dprompt = cur[N7_COLUMNS["prompt"]] - prev[N7_COLUMNS["prompt"]]
        dcalls = (cur[N7_COLUMNS["iter_count"]] - prev[N7_COLUMNS["iter_count"]]) + (
            cur[N7_COLUMNS["zero_steps"]] - prev[N7_COLUMNS["zero_steps"]]
        )
        if not has_counter:
            dcalls = cur[N7_COLUMNS["iter_count"]] - prev[N7_COLUMNS["iter_count"]]
        ok = dprompt == 0 and cur[N7_COLUMNS["running"]] == want_running and dgen > 0
        rates.append((ok, dgen / dt, dcalls / dt, dt, dgen))
    best_at, best = -1, 0.0
    for i, (ok, gen_rate, _, _, _) in enumerate(rates):
        if ok and gen_rate > best:
            best, best_at = gen_rate, i
    if best_at < 0:
        return None
    lo = best_at
    while lo > 0 and rates[lo - 1][0]:
        lo -= 1
    hi = best_at
    while hi + 1 < len(rates) and rates[hi + 1][0]:
        hi += 1
    span_dt = sum(rates[i][3] for i in range(lo, hi + 1))
    span_gen = sum(rates[i][4] for i in range(lo, hi + 1))
    span_calls = sum(rates[i][2] * rates[i][3] for i in range(lo, hi + 1))
    integ = span_gen / span_dt if span_dt else 0.0
    call_rate = span_calls / span_dt if span_dt else 0.0
    ncalls = 4 if has_counter else 2
    per_cycle = call_rate / ncalls if call_rate else 0.0
    return {
        "mspt_max": 1000.0 / best,
        "mspt_integ": 1000.0 / integ if integ else float("nan"),
        "gen_max": best,
        "gen_integ": integ,
        "cycle_max": 1000.0 / per_cycle if per_cycle else float("nan"),
        "window_s": span_dt,
        "nsamples": hi - lo + 1,
    }


def read_rows(path):
    out = []
    with open(path, newline="") as handle:
        for row in csv.reader(handle, delimiter="\t"):
            if not row or row[COL_LABEL] == "label":
                continue
            out.append(row)
    return out


def spread(values):
    lo, hi = min(values), max(values)
    med = statistics.median(values)
    return (hi - lo) * 100.0 / med, med


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=".", type=Path)
    ap.add_argument("--controls", default="T1,T2,T3,T6")
    ap.add_argument("--arms", default="T4,T5")
    args = ap.parse_args()

    rows = read_rows(args.dir / "rows.tsv")
    controls = args.controls.split(",")
    arms = args.arms.split(",")
    by_label = {}
    for row in rows:
        if row[COL_SHAPE] != "n7":
            continue
        by_label[row[COL_LABEL]] = row

    print("boot  mode     acc   match  gen_max  mspt_max  gen_integ  mspt_integ "
          "window  nsamp  cycle_max")
    computed = {}
    for label in controls + arms:
        row = by_label.get(label)
        if row is None:
            print(f"{label}  MISSING from rows.tsv")
            continue
        has_counter = row[COL_MODE] in ("counter", "probe")
        pool = args.dir / f"pool-{row[COL_SALT]}.csv"
        plat = plateau(pool, num(row[5]), has_counter) if pool.exists() else None
        if plat is None:
            print(f"{label}  no-plateau-sample in {pool.name}")
            continue
        computed[label] = (row, plat)
        print(f"{label:<5} {row[COL_MODE]:<8} {num(row[COL_ACC]):5.2f} "
              f"{num(row[COL_MATCH]):5.0f}  {plat['gen_max']:7.1f}  {plat['mspt_max']:8.3f}  "
              f"{plat['gen_integ']:9.1f}  {plat['mspt_integ']:9.3f} {plat['window_s']:6.0f}  "
              f"{plat['nsamples']:4d}  {plat['cycle_max']:8.2f}   "
              f"run-says mspt={num(row[COL_MSPT]):.3f} cycle={num(row[COL_CYCLE_MS]):.2f}")

    have = [c for c in controls if c in computed]
    if len(have) >= 2:
        for key, name in (("mspt_max", "max-sample"), ("mspt_integ", "integrated")):
            vals = [computed[c][1][key] for c in have]
            sp, med = spread(vals)
            print(f"\ncontrol cloud ({name}): {' '.join(f'{c}={computed[c][1][key]:.3f}' for c in have)}")
            print(f"  median={med:.3f} ms/token  dispersion={sp:.2f}%  gate=2.0%  "
                  f"{'WITHIN' if sp < 2.0 else 'OVER'}")
        accs = [num(computed[c][0][COL_ACC]) for c in have]
        mspts = [computed[c][1]["mspt_max"] for c in have]
        if len(have) > 2 and statistics.pstdev(accs) > 0:
            r = statistics.correlation(accs, mspts)
            print(f"\ncontrol mspt_max vs acceptance: r={r:+.3f} "
                  f"(acc {min(accs):.2f}-{max(accs):.2f}, mspt {min(mspts):.3f}-{max(mspts):.3f})")
        cyc = [computed[c][1]["cycle_max"] for c in have]
        print(f"control cycle ms (max-sample): {min(cyc):.2f}-{max(cyc):.2f}, "
              f"session 2 band {S2_COUNTER_CYCLE[0]}-{S2_COUNTER_CYCLE[1]} ({S2_CYCLE_NOTE})")

    for arm in arms:
        if arm not in computed or not have:
            continue
        max_vals = [computed[c][1]["mspt_max"] for c in have]
        int_vals = [computed[c][1]["mspt_integ"] for c in have]
        _, med_max = spread(max_vals)
        _, med_int = spread(int_vals)
        row, plat = computed[arm]
        twin = min(have, key=lambda c: abs(num(computed[c][0][COL_ACC]) - num(row[COL_ACC])))
        print(f"\n{arm} ({row[COL_MODE]}): mspt_max {plat['mspt_max']:.3f} "
              f"= {(med_max - plat['mspt_max']) * 100 / med_max:+.2f}% vs control median "
              f"{med_max:.3f}; mspt_integ {plat['mspt_integ']:.3f} "
              f"= {(med_int - plat['mspt_integ']) * 100 / med_int:+.2f}% vs {med_int:.3f}")
        print(f"  nearest-acceptance control {twin} (acc {num(computed[twin][0][COL_ACC]):.2f} "
              f"vs {num(row[COL_ACC]):.2f}): mspt {computed[twin][1]['mspt_max']:.3f}, "
              f"delta {(computed[twin][1]['mspt_max'] - plat['mspt_max']) * 100 / computed[twin][1]['mspt_max']:+.2f}%")
        print(f"  cycle ms {plat['cycle_max']:.2f} vs session 2 counter boot "
              f"{S2_COUNTER_CYCLE[2]}, shipped control band {S2_COUNTER_CYCLE[0]}-{S2_COUNTER_CYCLE[1]}")


if __name__ == "__main__":
    main()
