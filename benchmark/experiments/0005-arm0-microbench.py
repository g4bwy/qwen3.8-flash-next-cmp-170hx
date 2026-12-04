#!/usr/bin/env python3
"""0005 arm 0: price the dense int8 lane's kernels on this box, per kernel.

Runs standalone on the serving box (one card, endpoint quiescent, outside any
cell) and writes `arm0-<stamp>.json` plus a printed table. It measures the
three things SPEC 7 says arm 1 depends on and SPEC 5.2 says no eager number can
answer:

  1. `r`, the int8/bf16 GEMM ratio at the served weight shapes and the served
     row classes, priced three ways: the twin path (int8 GEMM alone, tier T2),
     the per-call quant path (quant + GEMM, tier T0/T1), and bf16.
  2. `hc_gate_mix` with `EMIT_INT8` on against off: the twin rides a kernel
     that already runs, so any delta there is new to the overhead term.
  3. the fused gated norm with twin against today's `RMSNormGated` call, the
     kernel pair the GDN `out_proj` producer replaces.

Every timing is a CUDA graph replay: eager inverts this ranking (results.md
2610-2615). Rounds are interleaved across arms and each arm reports the median
of `--rounds` rounds of `--replays` replays, with the spread.

Usage on the box:
    CUDA_VISIBLE_DEVICES=3 .venv/bin/python 0005-arm0-microbench.py --out <dir>
"""

import argparse
import json
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import vllm

# Importing this module registers torch.ops.vllm.fla_rms_norm_gated, the served
# GDN gated norm. The RMSNormGated CustomOp itself cannot be built here: its
# dispatch reads a VllmConfig, which only exists inside the server.
from vllm import _custom_ops as ops
from vllm.model_executor.layers import layernorm as _layernorm  # noqa: F401
from vllm.models.qwen4_exp.nvidia.dense_w8a8 import quantize_weight_per_channel
from vllm.models.qwen4_exp.nvidia.ops.hc import hc_gate_mix

M_CLASSES = [5, 10, 25, 35, 128, 512, 2048, 9728]

# Claimed target set, the SPEC 1.1b replay at PP=4/TP=1: the GDN block-input
# and out_proj pair (36 layers), the QSA pair (12), the shared-expert gate/up
# (48). `layers` is the count over the whole model, summed across ranks.
# `wired_t2` marks the GEMMs the arm-1 tree can serve from a producer twin; the
# QSA `o_proj` has no producer (SPEC 7) and stays bf16, so its row is context.
GEMM_SITES = [
    ("in_proj_qkvz", 16384, 2560, 36, True, "hc_gate_mix"),
    ("out_proj", 2560, 6144, 36, True, "gated_norm_twin"),
    ("qkv_proj", 13952, 2560, 12, True, "hc_gate_mix"),
    ("o_proj", 2560, 6144, 12, False, "sparse_attn_none"),
    ("gate_up_proj", 1280, 2560, 48, True, "hc_gate_mix"),
]

HC_COUNT = 4
HC_HIDDEN = 2560
GDN_V_HEADS = 48
GDN_HEAD_DIM = 128
GDN_EPS = 1e-6


def stamp():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def med(samples):
    return statistics.median(samples)


def summarize(samples):
    return {
        "us_median": round(med(samples), 3),
        "us_min": round(min(samples), 3),
        "us_max": round(max(samples), 3),
        "n": len(samples),
    }


def gbps(bytes_moved, us):
    return round(bytes_moved / (us * 1e-3) / 1e6, 1) if us > 0 else None


def tflops(m, n, k, us):
    return round(2 * m * n * k / (us * 1e-6) / 1e12, 2) if us > 0 else None


def graph_time(fn, replays, rounds):
    """Interleaved CUDA-graph timing: median over rounds of one graph replay."""
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(True), torch.cuda.Event(True)
    samples = []
    for _ in range(rounds):
        start.record()
        for _ in range(replays):
            graph.replay()
        end.record()
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(end) * 1000.0 / replays)
    del graph
    torch.cuda.empty_cache()
    return samples


def make_weights(n, k, device):
    """The served pair: bf16 (N,K) weight and the int8 (K,N) column-major B."""
    w = torch.randn(n, k, dtype=torch.bfloat16, device=device) * 0.02
    b_t, scale_b = quantize_weight_per_channel(w)
    return w, b_t, scale_b


def skinny_plan(n, k):
    from vllm.model_executor.kernels.linear.cute_dsl.skinny_gemm_plans import (
        get_skinny_gemm_plan,
    )

    return get_skinny_gemm_plan(n, k) is not None


def bench_gemms(device, rounds, replays, ms):
    rows = []
    for name, n, k, layers, wired, producer in GEMM_SITES:
        w_bf16, b_int8, scale_b = make_weights(n, k, device)
        weight_bytes = n * k
        for m in ms:
            x = torch.randn(m, k, dtype=torch.bfloat16, device=device) * 0.05
            x_q, x_scale, _ = ops.scaled_int8_quant(x, None, None, symmetric=True)

            def bf16(x=x, w=w_bf16):
                return torch.nn.functional.linear(x, w)

            def twin(a=x_q, sa=x_scale, b=b_int8, sb=scale_b):
                return ops.cutlass_scaled_mm(a, b, sa, sb, torch.bfloat16)

            def percall(x=x, b=b_int8, sb=scale_b):
                q, s, _ = ops.scaled_int8_quant(x, None, None, symmetric=True)
                return ops.cutlass_scaled_mm(q, b, s, sb, torch.bfloat16)

            def quant_only(x=x):
                return ops.scaled_int8_quant(x, None, None, symmetric=True)

            t_bf16 = graph_time(bf16, replays, rounds)
            t_twin = graph_time(twin, replays, rounds)
            t_all = graph_time(percall, replays, rounds)
            t_quant = graph_time(quant_only, replays, rounds)
            v_bf16, v_twin, v_all, v_quant = (
                med(t_bf16), med(t_twin), med(t_all), med(t_quant)
            )
            rows.append({
                "site": name, "layers": layers, "wired_t2": wired,
                "producer": producer, "n": n, "k": k, "m": m,
                "skinny_bf16_plan": skinny_plan(n, k),
                "input_contiguous": bool(x.is_contiguous()),
                "bf16_us": summarize(t_bf16),
                "t2_int8_us": summarize(t_twin),
                "t0_quant_plus_gemm_us": summarize(t_all),
                "quant_pass_us": summarize(t_quant),
                "r_t2": round(v_bf16 / v_twin, 3),
                "r_t0": round(v_bf16 / v_all, 3),
                "quant_share_of_t0_pct": round(100 * v_quant / v_all, 1),
                "bf16_weight_stream_gbps": gbps(2 * weight_bytes, v_bf16),
                "int8_weight_stream_gbps": gbps(weight_bytes, v_twin),
                "bf16_tflops": tflops(m, n, k, v_bf16),
                "int8_tflops": tflops(m, n, k, v_twin),
                "bf16_round_spread_pct": round(
                    100 * (max(t_bf16) - min(t_bf16)) / v_bf16, 1),
            })
            del x, x_q, x_scale
        del w_bf16, b_int8, scale_b
        torch.cuda.empty_cache()
    return rows


def bench_hc_gate_mix(device, rounds, replays, ms):
    dim = HC_HIDDEN * HC_COUNT
    rows = []
    for m in ms:
        x = torch.randn(m, dim, dtype=torch.bfloat16, device=device) * 0.05
        gate = torch.randn(m, dim, dtype=torch.bfloat16, device=device)
        block_input = hc_gate_mix(x, gate, HC_COUNT)

        def plain(x=x, gate=gate):
            return hc_gate_mix(x, gate, HC_COUNT)

        def emit(x=x, gate=gate):
            return hc_gate_mix(x, gate, HC_COUNT, emit_int8=True)

        def quant_row(y=block_input):
            return ops.scaled_int8_quant(y, None, None, symmetric=True)

        t_plain, t_emit, t_quant = (
            graph_time(fn, replays, rounds) for fn in (plain, emit, quant_row)
        )
        v_plain, v_emit, v_quant = med(t_plain), med(t_emit), med(t_quant)
        out, q, scale = emit()
        rows.append({
            "m": m, "dim_in": dim, "dim_out": HC_HIDDEN,
            "plain_us": summarize(t_plain),
            "emit_int8_us": summarize(t_emit),
            "standalone_quant_us": summarize(t_quant),
            "delta_emit_vs_plain_us": round(v_emit - v_plain, 3),
            "delta_emit_vs_plain_pct": round(100 * (v_emit - v_plain) / v_plain, 1),
            "emit_total_vs_plain_plus_quant_pct": round(
                100 * v_emit / (v_plain + v_quant) - 100, 1),
            "out_contiguous": bool(out.is_contiguous()),
            "twin_contiguous": bool(q.is_contiguous()),
            "twin_dtype": str(q.dtype),
            "scale_shape": list(scale.shape),
        })
        del x, gate, block_input, out, q, scale
    return rows


def bench_gated_norm(device, rounds, replays, ms):
    from vllm.models.qwen4_exp.nvidia.ops.gdn_norm_twin import (
        gdn_gated_rms_norm_int8_twin,
    )

    width = GDN_V_HEADS * GDN_HEAD_DIM
    # The served GDN gated norm is RMSNormGated.forward_cuda, which is this one
    # custom op. It is called directly because building the CustomOp needs a
    # VllmConfig, which a standalone harness outside the server does not have.
    gated_norm_op = torch.ops.vllm.fla_rms_norm_gated
    weight = torch.ones(GDN_HEAD_DIM, dtype=torch.float32, device=device)
    rows = []
    for m in ms:
        x3 = torch.randn(m, GDN_V_HEADS, GDN_HEAD_DIM, dtype=torch.bfloat16,
                         device=device) * 0.05
        z3 = torch.randn(m, GDN_V_HEADS, GDN_HEAD_DIM, dtype=torch.bfloat16,
                         device=device)
        x2, z2 = x3.view(m, width), z3.view(m, width)
        buf = torch.empty_like(x2)
        q = torch.empty(m, width, dtype=torch.int8, device=device)
        scale = torch.empty(m, 1, dtype=torch.float32, device=device)

        def shipped(x3=x3, z3=z3, w=weight):
            return gated_norm_op(x3, z3, w, GDN_EPS, None, True, "silu").flatten(-2)

        def shipped_plus_quant(x3=x3, z3=z3, w=weight):
            y = gated_norm_op(x3, z3, w, GDN_EPS, None, True, "silu").flatten(-2)
            return ops.scaled_int8_quant(y, None, None, symmetric=True)

        def twin(x2=x2, buf=buf, q=q, scale=scale, z2=z2):
            gdn_gated_rms_norm_int8_twin(
                x=x2, z=z2, weight=weight, out=buf, eps=GDN_EPS,
                num_v_heads=GDN_V_HEADS, head_v_dim=GDN_HEAD_DIM,
                norm_before_gate=True, activation="silu", q=q, scale=scale,
            )
            return buf

        t_norm, t_pair, t_twin = (
            graph_time(fn, replays, rounds)
            for fn in (shipped, shipped_plus_quant, twin)
        )
        v_norm, v_pair, v_twin = med(t_norm), med(t_pair), med(t_twin)
        rows.append({
            "m": m, "width": width,
            "rmsnormgated_us": summarize(t_norm),
            "rmsnormgated_plus_quant_us": summarize(t_pair),
            "twin_us": summarize(t_twin),
            "delta_twin_vs_norm_us": round(v_twin - v_norm, 3),
            "delta_twin_vs_norm_pct": round(100 * (v_twin - v_norm) / v_norm, 1),
            "delta_twin_vs_norm_plus_quant_us": round(v_twin - v_pair, 3),
            "twin_beats_the_pair_it_replaces": bool(v_twin < v_pair),
            "input_contiguous": bool(x2.is_contiguous()),
            "out_contiguous": bool(buf.is_contiguous()),
        })
        del x3, z3, x2, z2, buf, q, scale
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=".")
    ap.add_argument("--rounds", type=int, default=11)
    ap.add_argument("--replays", type=int, default=20)
    ap.add_argument("--m-classes", default=",".join(str(m) for m in M_CLASSES))
    ap.add_argument("--only", default="gemm,hc,norm")
    ap.add_argument("--label", default="arm0")
    ap.add_argument("--smoke", action="store_true",
                    help="few rounds, two row classes: plumbing check only")
    args = ap.parse_args()
    if args.smoke:
        args.rounds, args.replays = 3, 5
        args.m_classes = "5,9728"

    ms = sorted(int(v) for v in args.m_classes.split(",") if v.strip())
    if not torch.cuda.is_available():
        print(json.dumps({"error": "no-cuda"}))
        return 2
    device = torch.device("cuda")
    props = torch.cuda.get_device_properties(0)
    only = set(a.strip() for a in args.only.split(","))
    result = {
        "label": args.label, "stamp": stamp(),
        "device": props.name, "capability": f"{props.major}.{props.minor}",
        "vllm_file": str(Path(vllm.__file__).resolve()),
        "torch": torch.__version__,
        "rounds": args.rounds, "replays": args.replays, "m_classes": ms,
        "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    print(f"# {args.label} on {props.name} sm_{props.major}{props.minor}, "
          f"torch {torch.__version__}, vllm {result['vllm_file']}, "
          f"rounds={args.rounds} replays={args.replays} m={ms}", flush=True)

    Path(args.out).mkdir(parents=True, exist_ok=True)
    path = f"{args.out}/{args.label}-{stamp()}.json"

    def dump():
        result["ended"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with open(path, "w") as fh:
            json.dump(result, fh, indent=1)

    sections = (("gemm", "gemms", lambda: bench_gemms(device, args.rounds,
                                                      args.replays, ms)),
                ("hc", "hc_gate_mix", lambda: bench_hc_gate_mix(
                    device, args.rounds, args.replays, ms)),
                ("norm", "gated_norm", lambda: bench_gated_norm(
                    device, args.rounds, args.replays, ms)))
    for name, key, fn in sections:
        if name not in only:
            continue
        try:
            result[key] = fn()
        except Exception as exc:
            result[key] = {"error": f"{type(exc).__name__}: {exc}"}
            print(f"SECTION {name} FAILED: {type(exc).__name__}: {exc}", flush=True)
        dump()

    if isinstance(result.get("gemms"), list):
        print("\n| site | lay | t2 | M | bf16 us | int8 us | r_t2 | q+gemm us "
              "| r_t0 | quant us | q% | wGB/s bf16 | wGB/s int8 | TF/s bf16 "
              "| TF/s int8 |", flush=True)
        for r in result["gemms"]:
            print(f"| {r['site']} | {r['layers']} | {'yes' if r['wired_t2'] else 'no'} "
                  f"| {r['m']} | {r['bf16_us']['us_median']} "
                  f"| {r['t2_int8_us']['us_median']} | {r['r_t2']} "
                  f"| {r['t0_quant_plus_gemm_us']['us_median']} | {r['r_t0']} "
                  f"| {r['quant_pass_us']['us_median']} "
                  f"| {r['quant_share_of_t0_pct']} | {r['bf16_weight_stream_gbps']} "
                  f"| {r['int8_weight_stream_gbps']} | {r['bf16_tflops']} "
                  f"| {r['int8_tflops']} |", flush=True)
    if isinstance(result.get("hc_gate_mix"), list):
        print("\n| hc_gate_mix M | plain us | emit us | delta us | delta % "
              "| quant us | emit vs plain+quant | contig |", flush=True)
        for r in result["hc_gate_mix"]:
            print(f"| {r['m']} | {r['plain_us']['us_median']} "
                  f"| {r['emit_int8_us']['us_median']} "
                  f"| {r['delta_emit_vs_plain_us']} "
                  f"| {r['delta_emit_vs_plain_pct']}% "
                  f"| {r['standalone_quant_us']['us_median']} "
                  f"| {r['emit_total_vs_plain_plus_quant_pct']}% "
                  f"| {r['out_contiguous']}/{r['twin_contiguous']} |", flush=True)
    if isinstance(result.get("gated_norm"), list):
        print("\n| gated norm M | fla_rms_norm_gated us | norm+quant us | twin us "
              "| twin-norm us | twin-(norm+quant) us | beats pair |", flush=True)
        for r in result["gated_norm"]:
            print(f"| {r['m']} | {r['rmsnormgated_us']['us_median']} "
                  f"| {r['rmsnormgated_plus_quant_us']['us_median']} "
                  f"| {r['twin_us']['us_median']} "
                  f"| {r['delta_twin_vs_norm_us']} "
                  f"| {r['delta_twin_vs_norm_plus_quant_us']} "
                  f"| {r['twin_beats_the_pair_it_replaces']} |", flush=True)

    dump()
    print(f"\nwrote {path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
