#!/usr/bin/env python3
"""roofline.py -- arithmetic-intensity and roofline calculator for the GEMM ladder.
Run:  python3 roofline.py --peak-tflops 30 --bw-gbs 900 --size 4096
No GPU needed. The default peaks are HYPOTHETICAL placeholders: pass your own GPU's FP32 peak
(TFLOP/s) and DRAM bandwidth (GB/s) from its datasheet. Output is a model, not a measurement.
"""
import argparse

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--peak-tflops", type=float, default=30.0, help="FP32 peak, TFLOP/s (placeholder)")
    p.add_argument("--bw-gbs", type=float, default=900.0, help="DRAM bandwidth GB/s (placeholder)")
    p.add_argument("--size", type=int, default=4096, help="M=N=K")
    a = p.parse_args()
    S = a.size
    flops = 2 * S**3                       # 1 mul + 1 add per (m,n,k)
    peak = a.peak_tflops * 1e12
    bw = a.bw_gbs * 1e9
    print(f"M=N=K={S}: {flops/1e9:.1f} GFLOP;  ridge point = {peak/bw:.1f} FLOP/byte\n")

    # Global-memory bytes under each scheme (FP32 = 4 B). Ignores L2 caching -> pessimistic for early rungs.
    sch = {
        "ideal (A,B read once, C written once)": 4 * 3 * S * S,
        "naive: every thread streams its row+col": 4 * 2 * S**3 + 4 * S * S,
        "smem tile 32x32 (reuse x32)": 4 * (2 * S**3 / 32) + 4 * S * S,
        "block tile 64x64": 4 * (2 * S**3 / 64) + 4 * S * S,
        "block tile 128x128": 4 * (2 * S**3 / 128) + 4 * S * S,
    }
    print(f"{'scheme':45s} {'GB moved':>10s} {'FLOP/B':>8s} {'ceiling TFLOP/s':>16s}  bound")
    for name, b in sch.items():
        ai = flops / b
        ceil = min(peak, ai * bw)
        print(f"{name:45s} {b/1e9:10.2f} {ai:8.2f} {ceil/1e12:16.2f}  {'compute' if ai*bw >= peak else 'memory'}")
    print("\nShared-memory loads per FMA (per thread, per k step):")
    for name, tm, tn in [("step 3 (1x1)", 1, 1), ("step 4 (8x1)", 8, 1), ("step 5 (8x8)", 8, 8)]:
        print(f"  {name:14s}: {(tm+tn)/(tm*tn):.3f}")

if __name__ == "__main__":
    main()
