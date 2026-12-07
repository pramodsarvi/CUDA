#!/usr/bin/env python3
"""
capacity_planner.py -- Back-of-envelope GPU count for a serving workload.

Run:   python3 capacity_planner.py
       python3 capacity_planner.py --qps 20 --in-tok 1000 --out-tok 300 --itl-slo-ms 40
Needs: Python 3.8+, stdlib only. UNTESTED here. Output is a PLANNING ESTIMATE from a
       roofline model with an efficiency fudge factor; always validate with a real
       load test of your actual engine and model.

STEPS
 1. Memory: weights + KV for the concurrency you need must fit (per replica).
 2. Decode: choose batch B so that step time <= ITL SLO; tokens/s = B / t_step.
 3. Prefill: compute-bound, tokens/s ~= eff * peak_flops / (2*params).
 4. Replicas needed = max(decode demand, prefill demand) (they compete for the same GPU
    unless disaggregated -- we add them, the conservative co-located assumption).
"""
import argparse
import math


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qps", type=float, default=10, help="requests per second (steady state)")
    ap.add_argument("--in-tok", type=int, default=1000)
    ap.add_argument("--out-tok", type=int, default=250)
    ap.add_argument("--params-b", type=float, default=8.03)
    ap.add_argument("--w-bytes", type=float, default=2.0)
    ap.add_argument("--kv-per-token", type=float, default=131072)
    ap.add_argument("--gpu-gb", type=float, default=80)
    ap.add_argument("--util", type=float, default=0.90)
    ap.add_argument("--bw", type=float, default=3.35e12)
    ap.add_argument("--flops", type=float, default=989e12)
    ap.add_argument("--bw-eff", type=float, default=0.65, help="achieved fraction of peak bandwidth (typical 0.5-0.8)")
    ap.add_argument("--mfu", type=float, default=0.40, help="achieved fraction of peak FLOPs in prefill (typical 0.3-0.6)")
    ap.add_argument("--itl-slo-ms", type=float, default=50)
    a = ap.parse_args()

    wbytes = a.params_b * 1e9 * a.w_bytes
    avg_ctx = a.in_tok + a.out_tok / 2                 # mean cached length while decoding
    kv_budget = a.gpu_gb * 1e9 * a.util - wbytes - 2e9  # minus ~2 GB workspace guess
    if kv_budget <= 0:
        raise SystemExit("weights do not fit on one GPU; use TP>1 or quantize (extend this script)")
    b_mem = int(kv_budget / (avg_ctx * a.kv_per_token))   # memory-limited concurrency

    # largest B whose modelled step time meets the ITL SLO
    def step_s(B):
        bytes_ = wbytes + B * avg_ctx * a.kv_per_token
        t_mem = bytes_ / (a.bw * a.bw_eff)
        t_cmp = B * 2 * a.params_b * 1e9 / (a.flops * a.mfu)
        return max(t_mem, t_cmp)
    B = 1
    while B < b_mem and step_s(B + 1) * 1e3 <= a.itl_slo_ms:
        B += 1
    t = step_s(B)
    dec_tps = B / t

    pre_tps = a.mfu * a.flops / (2 * a.params_b * 1e9)

    need_dec = a.qps * a.out_tok / dec_tps               # GPU-seconds of decode per second
    need_pre = a.qps * a.in_tok / pre_tps
    total = need_dec + need_pre
    print(f"avg cached ctx while decoding : {avg_ctx:.0f} tokens")
    print(f"memory-limited concurrency    : {b_mem} sequences/GPU")
    print(f"chosen decode batch B         : {B}  (step {t*1e3:.1f} ms <= SLO {a.itl_slo_ms} ms)"
          f"{'  [memory-limited]' if B == b_mem else ''}")
    print(f"decode throughput / GPU       : {dec_tps:,.0f} tok/s")
    print(f"prefill throughput / GPU      : {pre_tps:,.0f} tok/s")
    print(f"GPU-equivalents: decode {need_dec:.2f} + prefill {need_pre:.2f} = {total:.2f}")
    print(f"=> provision ~{math.ceil(total / 0.7)} GPUs (target 70% utilisation headroom for bursts)")
    print("Caveat: model ignores scheduler overhead, attention FLOPs, TP communication, prefix-cache hits.")


if __name__ == "__main__":
    main()
