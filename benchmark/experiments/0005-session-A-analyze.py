#!/usr/bin/env python3
"""0005 session A analysis: the R005-A sigma table and the arm 0 pricing reads.

Reads a fetched session-A artifact directory (rows.tsv, STATUS.log, boot-*.txt)
and writes `sigma.json` in the SPEC 3.2 form: one object per (shape, metric)
with the per-boot values, the median, and a 10,000-resample bootstrap 95% CI of
the median. It applies the SPEC 6.4 kill switch, states the `beats controls`
threshold every later arm reads from that file, and re-cuts the arm 1
prediction from the arm 0 `r` and the measured producer twin costs.

    .venv/bin/python 0005-session-A-analyze.py <artifact-dir> [--arm0 <json>]
"""

import argparse
import csv
import json
import random
import re
import statistics
import sys
from pathlib import Path

BOOT_SECONDS_RE = re.compile(r"\|DEPLOY-END-(\S+)\|\d+\|.*?seconds=(\d+)")
PLATEAU_ALIAS = {"calls_per_s": ("calls",), "gen_per_s": ("gen",),
                 "cycle_ms": ("cycleC", "cycle2")}
CYCLE_CLOUD_GATE_PCT = 4.0
TOK_CYCLE_MATCH_PCT = 5.0
# SPEC 4.1 model inputs, all measured before this campaign.
GPHI_C7 = 1.5963           # GB per wall-ms at C7 (855 GB/s x phi 1.867)
PHI_C7 = 1.867             # cards computing on the split cadence
GB_PER_MS_C1 = 0.9121      # single-stream rate at c1
C7_REAL_CALLS = 2          # real calls per cycle at C7
CLAIMABLE_GB = 5.286       # SPEC 7 coverage: 5.664 less the 12 QSA o_proj
HC_CALLS_PER_STEP = 96     # attn and MLP block inputs, 48 layers each
GDN_NORM_CALLS_PER_STEP = 36
W_MEDIAN_FALLBACK = 43.72  # 0004 session 4 band median, only without a cloud
DECODE_M_MAX = 35
GDN_OUT_PROJ_GB_FROM = 36 * 31.50 / 1000
GATE_UP_GB_FROM = 48 * 6.55 / 1000


def fnum(value):
    if value is None:
        return None
    text = str(value).replace(",", "").replace("%", "").strip()
    if text in ("", "-", "absent", "none", "NaN"):
        return None
    try:
        return float(text)
    except ValueError:
        return None


def median(values):
    return statistics.median(values) if values else None


def bootstrap_ci(values, resamples=10000, seed=167401):
    """95% CI of the median by resampling; its half-width is the arm gate."""
    if len(values) < 2:
        return None, None, None
    rng = random.Random(seed)
    n = len(values)
    meds = sorted(
        statistics.median([values[rng.randrange(n)] for _ in range(n)])
        for _ in range(resamples)
    )
    lo = meds[int(0.025 * resamples)]
    hi = meds[min(resamples - 1, int(0.975 * resamples))]
    return round((lo + hi) / 2, 4), round(lo, 4), round(hi, 4)


def read_rows(outdir):
    with (Path(outdir) / "rows.tsv").open() as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def boot_costs(outdir):
    path = Path(outdir) / "STATUS.log"
    if not path.exists():
        return {}
    out = {}
    for line in path.read_text(errors="replace").splitlines():
        m = BOOT_SECONDS_RE.search(line)
        if m:
            out[m.group(1)] = int(m.group(2))
    return out


METRICS = [
    ("cycle_ms", "plateau cycle ms"),    ("tok_per_cycle", "tokens per cycle"),
    ("gen_per_s", "plateau gen tok/s"),
    ("calls_per_s", "dispatched calls per s"),
    ("dforwards", "forward steps (cell delta)"),
    ("noop_share", "no-op share"),
    ("win", "win avg tok/s/req"),
    ("sust", "sust agg tok/s"),
    ("ttft", "TTFT mean s"),
    ("in", "in-rate tok/s"),
    ("wall", "cell wall s"),
    ("acc", "acceptance length"),
    ("accwin", "in-cell accept window"),
    ("match", "tail match %"),
    ("pool_tokens", "pool tokens"),
]


PLATEAU_KEYS = {"calls_per_s", "noop_share", "cycle_ms", "tok_per_cycle", "gen_per_s"}


def plateau_value(plateau, key):
    for name in (PLATEAU_ALIAS.get(key, (key,)) if isinstance(key, str) else (key,)):
        m = re.search(rf"{name}=([0-9.]+)", plateau or "")
        if m:
            return float(m.group(1))
    return None


def sigma_table(rows, shapes=("n7", "c1")):
    table = {}
    for shape in shapes:
        boots = {}
        for r in rows:
            if r["shape"] != shape:
                continue
            boots.setdefault(r["label"], (r, (r.get("flags") or "ok").strip()))
        for key, label in METRICS:
            used, void = [], []
            for boot, (r, flags) in sorted(boots.items()):
                v = (plateau_value(r.get("plateau"), key)
                     if key in PLATEAU_KEYS else fnum(r.get(key)))
                if v is None:
                    continue
                (used if flags == "ok" else void).append((boot, v))
            vals = [v for _, v in used]
            if not vals:
                continue
            med, lo, hi = bootstrap_ci(vals)
            mid = median(vals)
            table[f"{shape}.{key}"] = {
                "label": label,
                "boots": [b for b, _ in used],
                "values": [round(v, 4) for _, v in used],
                "void_boots": [b for b, _ in void],
                "n": len(vals),
                "median": round(mid, 4),
                "boot_median": med,
                "ci95": [lo, hi],
                "ci_half_width_pct": (
                    round((hi - lo) / 2 / mid * 100, 3)
                    if lo is not None and mid else None
                ),
                "min": round(min(vals), 4),
                "max": round(max(vals), 4),
                "spread_pct": (
                    round((max(vals) - min(vals)) / mid * 100, 3) if mid else None
                ),
            }
    return table


def kill_switch(rows):
    """SPEC 6.4: six same-salt counter boots must span at most 4% on plateau
    cycle ms once the content-mismatched draws are out of the class."""
    cloud = []
    for r in rows:
        if not re.fullmatch(r"B[1-6]", r["label"]) or r["shape"] != "n7":
            continue
        if (r.get("flags") or "ok").strip() != "ok":
            continue
        cyc, tpc = fnum(r.get("cycle_ms")), fnum(r.get("tok_per_cycle"))
        if cyc and tpc:
            cloud.append((r["label"], cyc, tpc))
    if len(cloud) < 2:
        return {"verdict": "NO-CLOUD", "n_all": len(cloud)}
    tpc_med = median(sorted(c[2] for c in cloud))
    kept = [c for c in cloud
            if abs(c[2] - tpc_med) * 100 / tpc_med < TOK_CYCLE_MATCH_PCT]
    if len(kept) < 2:
        return {"verdict": "NO-MATCHED-CLASS", "n_all": len(cloud),
                "n_matched": len(kept), "tok_cycle_median": round(tpc_med, 2),
                "cloud": {c[0]: [c[1], c[2]] for c in cloud}}
    cycles = sorted(c[1] for c in kept)
    med = median(cycles)
    spread = (max(cycles) - min(cycles)) * 100 / med
    return {
        "verdict": "PASS" if spread <= CYCLE_CLOUD_GATE_PCT else "STOP-NOTICE",
        "gate_pct": CYCLE_CLOUD_GATE_PCT,
        "n_all": len(cloud),
        "n_matched": len(kept),
        "dropped": [c[0] for c in cloud if c not in kept],
        "tok_cycle_median": round(tpc_med, 2),
        "cycle_ms_median": round(med, 3),
        "cycle_ms_lo": round(min(cycles), 3),
        "cycle_ms_hi": round(max(cycles), 3),
        "spread_pct": round(spread, 3),
        "cloud": {c[0]: [c[1], c[2]] for c in kept},
    }


def thresholds(sigma, verdict):
    entry = sigma.get("n7.cycle_ms", {})
    cloud = [v for b, v in zip(entry.get("boots", []), entry.get("values", []))
             if re.fullmatch(r"B[1-6]", b)]
    _, lo, hi = bootstrap_ci(cloud)
    med = median(cloud)
    half = round((hi - lo) / 2 / med * 100, 3) if lo is not None else None
    return {
        "source": "n7.cycle_ms over the B1..B6 counter cloud only",
        "kill_switch": verdict["verdict"],
        "rule_1_tok_per_cycle_within_pct": TOK_CYCLE_MATCH_PCT,
        "rule_2_cut_must_exceed_ci_half_width_pct": half,
        "control_median_cycle_ms": round(med, 3) if med else None,
        "control_ci95": [lo, hi],
        "control_n": len(cloud),
        "control_spread_pct": verdict.get("spread_pct"),
        "note": ("an arm beats controls when its plateau cycle ms sits below "
                 "the control median by more than the bootstrap CI half-width, "
                 "at tok/cycle within 5%; win avg, sust agg and ms per emitted "
                 "token are reported and never gate (SPEC 3.2 rule 3)"),
    }


def us_at(rows, key, lo, hi):
    sel = [r for r in rows if lo <= r["m"] <= hi and key in r]
    return median([r[key]["us_median"] for r in sel]) if sel else None


def lst(value):
    return value if isinstance(value, list) else []


def load_arm0(paths):
    """Merge the arm 0 JSONs newest-first, section by section, so a re-run that
    only fixes one section still yields a complete table."""
    merged, src, docs = {}, {}, []
    for p in sorted(paths, reverse=True):
        try:
            data = json.loads(Path(p).read_text())
        except (json.JSONDecodeError, OSError) as exc:
            print(f"skipping unreadable arm0 json {p}: {type(exc).__name__}",
                  file=sys.stderr)
            continue
        if not isinstance(data, dict):
            continue
        docs.append((p, data))
    for key in ("gemms", "hc_gate_mix", "gated_norm"):
        for p, data in docs:
            if isinstance(data.get(key), list):
                merged[key] = data[key]
                src[key] = Path(p).name
                break
    if docs:
        base = dict(docs[0][1])
        base.update(merged)
        base["section_sources"] = src
        base["sections_merged_from"] = [str(Path(p).name) for p, _ in docs]
        return base
    return None


def predict_arm1(arm0, w_median):
    gemms = lst(arm0.get("gemms"))
    sections = {k: ("ok" if isinstance(arm0.get(k), list) else arm0.get(k))
                for k in ("gemms", "hc_gate_mix", "gated_norm")}
    wired_dec = [g for g in gemms if g["wired_t2"] and g["m"] <= DECODE_M_MAX]
    if not wired_dec:
        return {"error": "no wired arm0 GEMM rows at the decode row classes",
                "sections": sections}
    r_dec = (sum(g["bf16_us"]["us_median"] for g in wired_dec)
             / sum(g["t2_int8_us"]["us_median"] for g in wired_dec))
    r_pre_all = [g for g in gemms if g["wired_t2"] and g["m"] > DECODE_M_MAX]
    r_pre = None
    if r_pre_all:
        r_pre = (sum(g["bf16_us"]["us_median"] for g in r_pre_all)
                 / sum(g["t2_int8_us"]["us_median"] for g in r_pre_all))
    hc, norm = lst(arm0.get("hc_gate_mix")), lst(arm0.get("gated_norm"))
    hc_delta = us_at(hc, "emit_int8_us", 1, DECODE_M_MAX)
    hc_plain = us_at(hc, "plain_us", 1, DECODE_M_MAX)
    twin_norm = us_at(norm, "twin_us", 1, DECODE_M_MAX)
    plain_norm = us_at(norm, "rmsnormgated_us", 1, DECODE_M_MAX)
    hc_delta = None if hc_delta is None or hc_plain is None else hc_delta - hc_plain
    norm_delta = None
    if twin_norm is not None and plain_norm is not None:
        norm_delta = twin_norm - plain_norm
    w_med = w_median or W_MEDIAN_FALLBACK
    saving = C7_REAL_CALLS * CLAIMABLE_GB / GPHI_C7 * (1 - 1 / r_dec)
    twin_card_per_call = (HC_CALLS_PER_STEP * (hc_delta or 0.0)
                          + GDN_NORM_CALLS_PER_STEP * (norm_delta or 0.0)) / 1000.0
    twin_card = C7_REAL_CALLS * twin_card_per_call
    twin_wall = twin_card / PHI_C7
    dw = -(saving - twin_wall)
    out = {
        "sections": sections,
        "inputs": {
            "r_decode_weighted_by_bf16_time": round(r_dec, 3),
            "r_prefill_weighted_by_bf16_time": round(r_pre, 3) if r_pre else None,
            "claimable_gb_per_real_call": CLAIMABLE_GB,
            "control_median_cycle_ms": w_med,
            "hc_gate_mix_emit_delta_us_per_call": (
                round(hc_delta, 3) if hc_delta is not None else None),
            "gated_norm_twin_delta_us_per_call": (
                round(norm_delta, 3) if norm_delta is not None else None),
            "hc_calls_per_step": HC_CALLS_PER_STEP,
            "gdn_norm_calls_per_step": GDN_NORM_CALLS_PER_STEP,
        },
        "gemm_saving_wall_ms_per_cycle": round(saving, 3),
        "twin_cost_card_ms_per_call": round(twin_card_per_call, 4),
        "twin_cost_card_ms_per_cycle": round(twin_card, 4),
        "twin_cost_wall_ms_per_cycle": round(twin_wall, 4),
        "predicted_dw_ms_at_C7": round(dw, 3),
        "predicted_dw_pct_at_C7": round(dw / w_med * 100, 2),
        "spec_7_prediction_for_comparison_pct": -4.3,
        "variants": {},
    }
    free_card = (C7_REAL_CALLS * (HC_CALLS_PER_STEP + GDN_NORM_CALLS_PER_STEP)
                 * (hc_delta or 0.0)) / 1000.0
    free_dw = -(saving - free_card / PHI_C7)
    out["variants"]["norm_twin_priced_like_the_hc_twin"] = {
        "note": ("what the lane is worth if the gated norm twin is rewritten to "
                 "cost what the hc_gate_mix twin costs"),
        "predicted_dw_ms_at_C7": round(free_dw, 3),
        "predicted_dw_pct_at_C7": round(free_dw / w_med * 100, 2),
    }
    keep = [g for g in wired_dec if g["site"] != "out_proj"]
    if keep:
        gb = CLAIMABLE_GB - GDN_OUT_PROJ_GB_FROM
        r_keep = (sum(g["bf16_us"]["us_median"] for g in keep)
                  / sum(g["t2_int8_us"]["us_median"] for g in keep))
        sv = C7_REAL_CALLS * gb / GPHI_C7 * (1 - 1 / r_keep)
        cost = C7_REAL_CALLS * HC_CALLS_PER_STEP * (hc_delta or 0.0) / 1000.0
        dw_keep = -(sv - cost / PHI_C7)
        out["variants"]["hc_twins_only_no_gdn_norm"] = {
            "note": ("the 96 block-input and 48 gate_up GEMMs keep int8, all "
                     "fed by hc_gate_mix, whose twin is the producer that paid "
                     "for itself; out_proj and its gated-norm twin stay bf16"),
            "claimable_gb_per_real_call": round(gb, 3),
            "r_decode_weighted_by_bf16_time": round(r_keep, 3),
            "twin_cost_card_ms_per_cycle": round(cost, 4),
            "predicted_dw_ms_at_C7": round(dw_keep, 3),
            "predicted_dw_pct_at_C7": round(dw_keep / w_med * 100, 2),
        }
    if r_pre:
        c1_saving = CLAIMABLE_GB / GB_PER_MS_C1 * (1 - 1 / r_pre)
        out["c1"] = {
            "step_ms_of_record": 23.43,
            "gemm_saving_ms": round(c1_saving, 3),
            "twin_cost_ms": round(twin_card_per_call, 4),
            "predicted_dstep_pct": round(
                -(c1_saving - twin_card_per_call) / 23.43 * 100, 2),
        }
    return out


def no_go(arm0):
    if not arm0:
        return {"triggered": None, "reason": "no arm 0 json in this artifact dir"}
    per_site = {}
    for g in lst(arm0.get("gemms")):
        if g["m"] <= DECODE_M_MAX:
            per_site.setdefault(g["site"], []).append(g["r_t2"])
    failing = sorted(k for k, v in per_site.items() if median(v) < 1.15)
    return {"rule": "SPEC 6.4: r below 1.15 on two or more served shapes",
            "triggered": len(failing) >= 2,
            "shapes_below_1_15": failing,
            "r_t2_median_by_site": {k: round(median(v), 3)
                                    for k, v in sorted(per_site.items())}}


def arm0_report(arm0):
    gemms = lst(arm0.get("gemms"))
    hc = {r["m"]: r for r in lst(arm0.get("hc_gate_mix"))}
    nm = {r["m"]: r for r in lst(arm0.get("gated_norm"))}
    print("\n=== arm 0: r by site and row class (cutlass int8 twin path vs the "
          "served bf16 GEMM, CUDA graph replay, median of rounds) ===")
    if not gemms:
        print(f"gemm section unavailable: {arm0.get('gemms')}")
    order, ms = [], []
    for g in gemms:
        if g["site"] not in order:
            order.append(g["site"])
        if g["m"] not in ms:
            ms.append(g["m"])
    ms.sort()
    print("site            M   bf16us  int8us   r_t2  q+gemm  r_t0  quantus q%  "
          "wGB/s-bf16 wGB/s-int8 TF/s-bf16 TF/s-int8")
    for site in order:
        for m in ms:
            row = next((g for g in gemms if g["site"] == site and g["m"] == m), None)
            if not row:
                continue
            print(f"{site:<15}{m:>5} {row['bf16_us']['us_median']:>7} "
                  f"{row['t2_int8_us']['us_median']:>7} {row['r_t2']:>6} "
                  f"{row['t0_quant_plus_gemm_us']['us_median']:>7} {row['r_t0']:>6} "
                  f"{row['quant_pass_us']['us_median']:>7} "
                  f"{row['quant_share_of_t0_pct']:>4} "
                  f"{row['bf16_weight_stream_gbps']:>9} "
                  f"{row['int8_weight_stream_gbps']:>10} "
                  f"{row['bf16_tflops']:>8} {row['int8_tflops']:>9}")
    print("\n=== arm 0: producer twins (the two section 7 deltas) ===")
    if not hc and not nm:
        print(f"producer sections unavailable: hc={arm0.get('hc_gate_mix')} "
              f"norm={arm0.get('gated_norm')}")
        return
    print("M    hc_plain  hc_emit  delta   quant_alone  |  norm  norm+q  twin  "
          "twin-norm  twin-(norm+q)")
    for m in sorted(set(hc) | set(nm)):
        h, e = hc.get(m), nm.get(m)
        if h and e:
            print(f"{m:<4} {h['plain_us']['us_median']:>9} "
                  f"{h['emit_int8_us']['us_median']:>8} "
                  f"{h['delta_emit_vs_plain_us']:>7} "
                  f"{h['standalone_quant_us']['us_median']:>11}  |  "
                  f"{e['rmsnormgated_us']['us_median']:>5} "
                  f"{e['rmsnormgated_plus_quant_us']['us_median']:>7} "
                  f"{e['twin_us']['us_median']:>5} {e['delta_twin_vs_norm_us']:>9} "
                  f"{e['delta_twin_vs_norm_plus_quant_us']:>11}")
        else:
            print(f"{m:<4} only one producer section returned this row class")
    if gemms:
        print("\ncontiguity of the tensor each GEMM site is handed: "
              + str({g["site"]: g["input_contiguous"] for g in gemms}))
    if hc:
        print("hc_gate_mix (bf16 out, twin) contiguous per row class: "
              + str({m: [r["out_contiguous"], r["twin_contiguous"]]
                     for m, r in sorted(hc.items())}))
    if nm:
        print("gated norm twin beats the norm+quant pair it replaces: "
              + str({m: r["twin_beats_the_pair_it_replaces"]
                     for m, r in sorted(nm.items())}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir")
    ap.add_argument("--arm0", default=None)
    ap.add_argument("--w-median", type=float, default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    rows = read_rows(args.outdir)
    if not rows:
        print("nothing in rows.tsv", file=sys.stderr)
        return 1
    costs = boot_costs(args.outdir)
    print("=== anchor table (rows.tsv; cycle_ms is the plateau read) ===")
    print("boot mode      shape salt   cycle_ms tok/cyc calls/s noop  TTFT    "
          "in-rate wall   win  sust  acc  match bg bm        boot_s flags")
    for r in rows:
        print(f"{r['label']:<5} {r['mode']:<12} {r['shape']:<5} {r['salt']:<6} "
              f"{(r.get('cycle_ms') or '-'):>8} {(r.get('tok_per_cycle') or '-'):>7} "
              f"{(r.get('calls_per_s') or '-'):>7} {(r.get('noop_share') or '-'):>5} "
              f"{(r.get('ttft') or '-'):>7} {(r.get('in') or '-'):>8} "
              f"{(r.get('wall') or '-'):>6} {(r.get('win') or '-'):>4} "
              f"{(r.get('sust') or '-'):>5} {(r.get('acc') or '-'):>4} "
              f"{(r.get('match') or '-'):>5} {(r.get('bg') or '-'):>2} "
              f"{(r.get('bmsame') or '-')[:9]:<9} {costs.get(r['label'], '-')!s:>6} "
              f"{(r.get('flags') or '-')}")

    sigma = sigma_table(rows)
    if costs:
        vals = [v for k, v in costs.items() if k.startswith("B")]
        if vals:
            med, lo, hi = bootstrap_ci(vals)
            sigma["boot.boot_seconds"] = {
                "label": "deploy wall seconds", "boots": sorted(costs),
                "values": vals, "n": len(vals), "median": median(vals),
                "ci95": [lo, hi],
                "ci_half_width_pct": round((hi - lo) / 2 / median(vals) * 100, 3)
                if lo is not None else None,
                "min": min(vals), "max": max(vals),
                "spread_pct": round((max(vals) - min(vals)) / median(vals) * 100, 3),
            }
    verdict = kill_switch(rows)
    th = thresholds(sigma, verdict)
    arm0_path = args.arm0
    arm0_files = ([Path(arm0_path)] if arm0_path
                  else sorted(Path(args.outdir).glob("arm0-*.json")))
    arm0 = load_arm0(arm0_files) if arm0_files else None
    w_med = (sigma.get("n7.cycle_ms") or {}).get("median")
    result = {
        "spec": "0005 section 3.2 sigma table, section 6.4 kill switch",
        "outdir": str(args.outdir),
        "arm0_json": [str(p) for p in arm0_files],
        "sigma": sigma,
        "kill_switch": verdict,
        "beats_controls_thresholds": th,
        "no_go_arm0": no_go(arm0),
        "arm1_prediction_from_measured_r": predict_arm1(arm0, w_med) if arm0 else {
            "skipped": "arm 0 json not present; the R005-A phase alone writes no r"},
    }
    out = Path(args.out or Path(args.outdir) / "sigma.json")
    out.write_text(json.dumps(result, indent=1) + "\n")

    print("\n=== sigma: per (shape, metric) median and 10k-resample bootstrap CI ===")
    for key, e in sigma.items():
        print(f"{key:<24} n={e['n']} median={e['median']} ci95={e['ci95']} "
              f"half={e.get('ci_half_width_pct')}% spread={e.get('spread_pct')}% "
              f"void={e.get('void_boots')}")
    print(f"\nkill switch: {verdict['verdict']} "
          f"spread={verdict.get('spread_pct')}% gate={CYCLE_CLOUD_GATE_PCT}% "
          f"matched={verdict.get('n_matched')}/{verdict.get('n_all')} "
          f"dropped={verdict.get('dropped')}")
    print(f"beats controls needs a plateau cycle-ms cut above "
          f"{th['rule_2_cut_must_exceed_ci_half_width_pct']}% at "
          f"tok/cycle within {TOK_CYCLE_MATCH_PCT}% of {th['control_median_cycle_ms']}")
    if arm0:
        arm0_report(arm0)
        print("\n=== arm 1 prediction recomputed on measured numbers ===")
        print(json.dumps(result["arm1_prediction_from_measured_r"], indent=1))
        print(json.dumps(result["no_go_arm0"], indent=1))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
