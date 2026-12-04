#!/usr/bin/env python3
"""0005B night 2: paired arm-P-versus-control analysis and the pre-registered verdict.

Reads a session-B rows.tsv plus fire 2's sigma2.json, pairs every arm C1 draw with the
control boot that drew the same salt, and reports each delta against the control CI.
The estimator is the night-1 one: a 10,000-resample bootstrap of the median with a fixed
seed, the same shape as the 0005A analyzer, so a session-A and a session-B read alike.

Usage:
    .venv/bin/python benchmark/experiments/0005B-night2-analyze.py \
        --rows <rows.tsv> --sigma2 <sigma2.json> [--arm-label P1]
"""

import argparse
import json
import os
import random
import statistics

ARM_C1_SALTS = {180910: "R6", 180911: "R4", 180912: "R5"}
ARM_N7_SALTS = {167410: "R1"}
ARM_MODE = "arm-p2048"
COLS = {"ttft": 8, "in": 11, "accwin": 18, "cycle_int": 33, "tok_cycle": 30, "wall": 10}
FLAG_COL = 37
MIN_CLAIM = {"c1": {"ttft": 0.446, "in": 0.500, "cycle_int": 2.019},
             "n7": {"ttft": 1.664, "in": 1.218}}
PRED = {"ttft": -4.7, "in": 3.7, "n7_ttft": -4.1, "n7_in": 4.3}
TAU_FLOOR, TAU_STOP, TAU_CONTROL = 4.85, 4.6, 4.95
SHIP_EFFECT, EFFECT_FLOOR = 2.8, 1.0


def load_rows(path):
    out = []
    with open(path) as handle:
        header = handle.readline().rstrip("\n").split("\t")
        for line in handle:
            f = line.rstrip("\n").split("\t")
            if len(f) < len(header):
                continue
            out.append(f)
    return out


def num(field):
    try:
        return float(field.replace(",", ""))
    except ValueError:
        return None


def cell(rows, shape, salt=None, label=None, mode=None):
    out = []
    for f in rows:
        if f[3] != shape or f[FLAG_COL - 1] != "ok":
            continue
        if salt is not None and int(float(f[1])) != salt:
            continue
        if label is not None and f[0] != label:
            continue
        if mode is not None and f[2] != mode:
            continue
        out.append(f)
    return out


def arm_cell(rows, arm_label, shape, salt=None):
    return cell(rows, shape, salt=salt, mode=ARM_MODE)


def ctl_cell(rows, label, shape):
    return cell(rows, shape, label=label)


def boot_ci(vals, seed=167410, res=10000):
    rng = random.Random(seed)
    n = len(vals)
    meds = sorted(statistics.median(rng.choices(vals, k=n)) for _ in range(res))
    return meds[int(0.025 * res)], meds[int(0.5 * res)], meds[int(0.975 * res)]


def paired(rows, shape, salts):
    out = {}
    for metric, col in (("ttft", COLS["ttft"]), ("in", COLS["in"]),
                        ("cycle_int", COLS["cycle_int"]), ("accwin", COLS["accwin"]),
                        ("tok_cycle", COLS["tok_cycle"])):
        deltas = []
        per = []
        for salt, ctl in salts.items():
            a = arm_cell(rows, None, shape, salt=salt)
            c = ctl_cell(rows, ctl, shape)
            if not a or not c:
                continue
            av, cv = num(a[-1][col - 1]), num(c[-1][col - 1])
            if av is None or cv is None or cv == 0:
                continue
            d = (av - cv) * 100.0 / cv
            deltas.append(d)
            per.append((salt, ctl, cv, av, d))
        if not deltas:
            continue
        lo, med, hi = boot_ci(deltas)
        out[metric] = {"per": per, "median_pct": med, "ci95_pct": [lo, hi],
                       "n": len(deltas),
                       "min_claimable_pct": MIN_CLAIM[shape].get(metric)}
    return out


def tau_reads(rows, accwin_means):
    reads = []
    for salt in ARM_C1_SALTS:
        for f in arm_cell(rows, None, "c1", salt=salt):
            v = num(f[COLS["accwin"] - 1])
            if v:
                reads.append(("cell-%d" % salt, v))
    for i, v in enumerate(accwin_means):
        reads.append(("accept_window%d" % (i + 1), v))
    return reads


def verdict(results, taus, g11_live, quality_clean):
    tt = results.get("ttft", {})
    med = tt.get("median_pct")
    lo, hi = tt.get("ci95_pct", (None, None))
    floor = tt.get("min_claimable_pct", 0.446)
    if not quality_clean:
        return 4, "quality regression below a hard stop: rollback-to-off memo, arm closed"
    tau_med = statistics.median(v for _, v in taus[:4]) if len(taus) >= 4 else None
    tau_bad = any(v < TAU_STOP for _, v in taus)
    if tau_bad:
        return 4, "an acceptance read is under the %.2f hard stop" % TAU_STOP
    if med is None:
        return 3, "no paired TTFT read"
    gain = -med
    speed_win = gain >= SHIP_EFFECT and (hi is not None and -hi >= floor)
    tau_ok = tau_med is not None and tau_med >= TAU_FLOOR
    if speed_win and tau_ok and g11_live:
        return 1, ("CONFIRMED-PREFILL-WIN: paired TTFT %.2f%% (CI %.2f..%.2f), "
                   "clears the %.3f%% floor and the %.1f%% ship bar, tau %.3f"
                   % (med, lo, hi, floor, SHIP_EFFECT, tau_med))
    if speed_win and not tau_ok:
        return 2, ("LOSSY-BUT-GATED: the speed win is there but the four-read tau median "
                   "%.3f sits in the %.2f..%.2f memo band" % (tau_med, TAU_STOP, TAU_FLOOR))
    if gain < EFFECT_FLOOR or (hi is not None and -hi < floor):
        return 3, ("REFUTED: paired TTFT %.2f%% (CI %.2f..%.2f) is inside the instrument's "
                   "noise; the model said %.1f%%" % (med, lo, hi, PRED["ttft"]))
    return 2, ("between the bars: %.2f%% move, below the %.1f%% ship threshold"
               % (med, SHIP_EFFECT))


def greedy_diff(a_path, b_path):
    """Prompt-by-prompt greedy divergence: where shipped and arm stop agreeing.

    Temperature 0 with a fixed corpus makes the two texts comparable per prompt, so a
    divergence is a fact about that prompt rather than a rate.
    """
    def tails(path):
        out = {}
        with open(path) as handle:
            for line in handle:
                r = json.loads(line)
                if r.get("kind") == "greedy" and "text" in r:
                    out[r["prompt_i"]] = r["text"]
        return out

    a, b = tails(a_path), tails(b_path)
    keys = sorted(set(a) & set(b))
    same = 0
    print("%-5s %-6s %-9s %-7s %s" % ("prompt", "equal", "prefix_ch", "len_ctl", "first divergence"))
    for k in keys:
        ta, tb = a[k], b[k]
        p = len(os.path.commonprefix([ta, tb]))
        equal = ta == tb
        same += equal
        if equal:
            print("%-5d %-6s %-9d %-7d -" % (k, "yes", p, len(ta)))
        else:
            window = tb[p:p + 44].replace("\n", "\\n")
            print("%-5d %-6s %-9d %-7d ctl:%s | arm:%s"
                  % (k, "no", p, len(ta), ta[p:p + 20].replace("\n", "\\n"), window))
    if keys:
        print("\n%d/%d exact-equal (%.1f%%), mean common prefix %.0f of mean len %.0f"
              % (same, len(keys), 100.0 * same / len(keys),
                 statistics.mean(len(os.path.commonprefix([a[k], b[k]])) for k in keys),
                 statistics.mean(len(a[k]) for k in keys)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows")
    ap.add_argument("--sigma2")
    ap.add_argument("--accwin", default="", help="comma list of accept_window MEANs")
    ap.add_argument("--g11", default="LIVE")
    ap.add_argument("--quality", default="clean")
    ap.add_argument("--greedy-diff", nargs=2, metavar=("SHIPPED", "ARM"))
    args = ap.parse_args()

    if args.greedy_diff:
        greedy_diff(*args.greedy_diff)
        return 0
    if not args.rows or not args.sigma2:
        raise SystemExit("--rows and --sigma2 are required unless --greedy-diff is used")

    rows = load_rows(args.rows)
    sigma = json.load(open(args.sigma2))["metrics"]
    acc = [float(x) for x in args.accwin.split(",") if x.strip()]
    g11_live = args.g11.upper() == "LIVE"
    quality_clean = args.quality.lower() == "clean"

    print("=== control medians and claim floors (sigma2) ===")
    for k in ("c1.ttft", "c1.in", "c1.cycle_int_ms", "n7.ttft", "n7.in"):
        m = sigma[k]
        print("  %-18s median=%-10s ci95=%s min_claimable=%s%%"
              % (k, m["median"], m["ci95"], m["min_claimable_effect_pct"]))

    c1 = paired(rows, "c1", ARM_C1_SALTS)
    n7 = paired(rows, "n7", ARM_N7_SALTS)

    print("\n=== PAIRED C1 (arm boot vs the control boot at the same salt) ===")
    print("%-8s %-10s %-9s %-9s %-9s %s" % ("salt", "control", "ctl", "arm", "delta%", "note"))
    for metric in ("ttft", "in", "cycle_int", "accwin", "tok_cycle"):
        if metric not in c1:
            continue
        for salt, ctl, cv, av, d in c1[metric]["per"]:
            print("%-8s %-10s %-9.3f %-9.3f %+8.3f  %s" % (salt, ctl, cv, av, d, metric))
    for metric in ("ttft", "in", "cycle_int", "tok_cycle"):
        if metric not in c1:
            continue
        r = c1[metric]
        print("  median %-10s %+7.3f%%  ci95 [%+.3f, %+.3f]  n=%d  floor=%s"
              % (metric, r["median_pct"], r["ci95_pct"][0], r["ci95_pct"][1],
                 r["n"], r["min_claimable_pct"]))

    print("\n=== n7 (regression columns only) ===")
    for metric in ("ttft", "in", "cycle_int"):
        if metric in n7:
            r = n7[metric]
            print("  median %-10s %+7.3f%%  n=%d  floor=%s"
                  % (metric, r["median_pct"], r["n"], r["min_claimable_pct"]))

    taus = tau_reads(rows, acc)
    print("\n=== acceptance reads (floor %.2f, stop %.2f, control median %.2f) ===" %
          (TAU_FLOOR, TAU_STOP, TAU_CONTROL))
    for name, v in taus:
        print("  %-16s %.3f" % (name, v))
    if len(taus) >= 4:
        four = statistics.median(v for _, v in taus[:4])
        print("  median of the first four C1-class reads: %.3f" % four)

    print("\n=== G11 census: %s ===" % args.g11)
    num_, why = verdict(c1, taus, g11_live, quality_clean)
    print("\nVERDICT %d: %s" % (num_, why))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
