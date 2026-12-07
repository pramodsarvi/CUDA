#!/usr/bin/env python3
"""allreduce_cost.py -- alpha-beta cost model for collectives and TP decode/prefill.

Run:  python3 allreduce_cost.py            (pure Python, no dependencies)

STATUS: run with Python 3 during review; output matches the README tables. Constants are assumptions.

Model (alpha-beta):  time = steps * alpha + (bytes moved per GPU) / B
  alpha = per-step latency (seconds), B = per-GPU link bandwidth (bytes/s, one direction)
All hardware constants below are ILLUSTRATIVE ASSUMPTIONS. Edit them to match
your machine (measure with nccl_allreduce.cu / nccl-tests).
"""

def ring_allreduce(S, N, B, alpha):
    """Ring: reduce-scatter (N-1 steps) + all-gather (N-1 steps), each moves S/N per step."""
    steps = 2 * (N - 1)
    return steps * alpha + 2 * (N - 1) / N * S / B

def tree_allreduce(S, N, B, alpha):
    """Simplified binary tree: ~2*log2(N) latency steps, but bandwidth term ~2*S/B (no N-1/N saving).
    Real NCCL trees are pipelined double trees; this is only to show the latency/bandwidth trade."""
    import math
    steps = 2 * math.ceil(math.log2(N))
    return steps * alpha + 2 * S / B

def allgather(S_total, N, B, alpha):
    """Each GPU ends with S_total bytes; ring moves (N-1)/N * S_total per GPU."""
    return (N - 1) * alpha + (N - 1) / N * S_total / B

def all_to_all(S_per_gpu, N, B, alpha):
    """Each GPU sends S_per_gpu in total, split evenly; fraction (N-1)/N leaves the GPU."""
    return (N - 1) * alpha + (N - 1) / N * S_per_gpu / B

def fmt_us(t): return f"{t*1e6:10.1f} us"

if __name__ == "__main__":
    # ---- ILLUSTRATIVE constants (assumptions, not measurements) ----
    B_NVLINK = 450e9    # bytes/s per direction, NVLink-class (assumed)
    B_PCIE   = 25e9     # bytes/s, PCIe-Gen4-x16-class effective (assumed)
    ALPHA_NV = 5e-6     # s per step, assumed
    ALPHA_PC = 10e-6    # s per step, assumed

    # Llama-70B-like shape
    hidden, layers, bytes_per = 8192, 80, 2   # bf16
    N = 8
    print("== Per-layer TP all-reduce: 2 per transformer layer (after attention, after MLP) ==")
    for tokens, label in [(1, "decode, batch 1"), (64, "decode, batch 64"), (4096, "prefill 4096 tok")]:
        S = tokens * hidden * bytes_per
        for name, B, a in [("NVLink-class", B_NVLINK, ALPHA_NV), ("PCIe-class", B_PCIE, ALPHA_PC)]:
            t1 = ring_allreduce(S, N, B, a)
            total = 2 * layers * t1
            lat_part = 2 * layers * 2 * (N - 1) * a
            print(f"{label:18s} msg={S/1024:9.1f} KiB {name:12s} one={fmt_us(t1)}  "
                  f"x{2*layers} = {total*1e3:8.2f} ms/forward  (latency share {lat_part/total*100:4.0f}%)")
        print()

    print("== Ring vs simplified tree, NVLink-class, N=8 ==")
    for S in [16 << 10, 1 << 20, 64 << 20]:
        print(f"S={S/1024:9.0f} KiB ring={fmt_us(ring_allreduce(S,8,B_NVLINK,ALPHA_NV))} "
              f"tree={fmt_us(tree_allreduce(S,8,B_NVLINK,ALPHA_NV))}")

    print("\n== MoE all-to-all per layer (dispatch + combine), top_k=2, hidden=4096, bf16 ==")
    for tokens in [1, 64, 4096]:
        S = tokens * 2 * 4096 * 2          # each token sent to top_k=2 experts
        t = 2 * all_to_all(S, 8, B_NVLINK, ALPHA_NV)
        print(f"tokens/GPU={tokens:5d} bytes/GPU={S/1024:9.1f} KiB  dispatch+combine={fmt_us(t)}")
