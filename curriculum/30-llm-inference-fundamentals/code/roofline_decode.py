#!/usr/bin/env python3
"""
roofline_decode.py -- Roofline model of one decode step vs. batch size.

Run:   python3 roofline_decode.py
       python3 roofline_decode.py --params-b 70 --tp 4 --bw 3.35e12 --flops 989e12
Needs: Python 3.8+, stdlib only. UNTESTED here; every number is formula output,
       not a measurement.

MODEL OF ONE DECODE STEP (batch B, context length S per sequence):
   bytes moved = weight_bytes                      (read ONCE, shared by whole batch)
               + B * S * kv_bytes_per_token        (each sequence reads its own KV cache)
   FLOPs       = B * 2 * params                    (matmuls) + small attention term
   t_memory    = bytes / bandwidth
   t_compute   = FLOPs / peak_flops
   t_step      ~ max(t_memory, t_compute)          (the roofline idealisation)

Defaults are ILLUSTRATIVE spec-sheet-class numbers (H100-SXM-like: ~3.35 TB/s HBM,
~989 TFLOP/s dense FP16/BF16 tensor). Real kernels achieve a fraction of both.
"""
import argparse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--params-b", type=float, default=8.03, help="parameters, billions")
    ap.add_argument("--w-bytes", type=float, default=2.0, help="bytes per weight (2=fp16, 1=fp8, 0.5=int4)")
    ap.add_argument("--kv-per-token", type=float, default=131072, help="KV bytes/token (Llama-3-8B fp16 = 131072)")
    ap.add_argument("--ctx", type=int, default=2048, help="context length per sequence")
    ap.add_argument("--bw", type=float, default=3.35e12, help="memory bandwidth, bytes/s (per GPU)")
    ap.add_argument("--flops", type=float, default=989e12, help="peak FLOP/s (per GPU)")
    ap.add_argument("--tp", type=int, default=1, help="tensor-parallel GPUs; weights+KV split, ignores comm cost")
    a = ap.parse_args()

    bw, fl = a.bw * a.tp, a.flops * a.tp
    wbytes = a.params_b * 1e9 * a.w_bytes
    print(f"ridge point (FLOPs/byte) = {fl/bw:.0f}   -> arithmetic intensity above this = compute-bound")
    print(f"weights = {wbytes/1e9:.1f} GB   ctx = {a.ctx}   TP = {a.tp}\n")
    print(f"{'B':>5} {'bytes(GB)':>10} {'t_mem(ms)':>10} {'t_cmp(ms)':>10} {'step(ms)':>9} "
          f"{'tok/s total':>12} {'tok/s/seq':>10} {'bound':>8} {'AI(F/B)':>8}")
    for B in [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]:
        kv_bytes = B * a.ctx * a.kv_per_token
        total_bytes = wbytes + kv_bytes
        flops = B * 2 * a.params_b * 1e9
        t_mem = total_bytes / bw
        t_cmp = flops / fl
        t = max(t_mem, t_cmp)
        bound = "memory" if t_mem >= t_cmp else "compute"
        print(f"{B:5d} {total_bytes/1e9:10.1f} {t_mem*1e3:10.2f} {t_cmp*1e3:10.2f} {t*1e3:9.2f} "
              f"{B/t:12.0f} {1/t:10.1f} {bound:>8} {flops/total_bytes:8.1f}")
    print("\nREAD IT: at small B the step time barely changes as B grows (weights dominate bytes),")
    print("so total tok/s grows ~linearly with B for free. That is why batching is THE decode optimisation.")
    print("KV bytes grow with B*ctx, so long contexts push the 'knee' earlier and eventually cap B by memory.")


if __name__ == "__main__":
    main()
