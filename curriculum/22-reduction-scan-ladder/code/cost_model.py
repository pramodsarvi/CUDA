#!/usr/bin/env python3
# RUN_ARGS: --bw 256
"""cost_model.py -- back-of-envelope calculator for memory-bound kernels.
Pure Python, no GPU needed. Run:  python3 cost_model.py --bw 900 --n 16777216

You supply the bandwidth (GB/s) from YOUR GPU's spec sheet; nothing here is a
measurement. Prints the floor time for reduction / scan / softmax and the
'efficiency' a measured time would represent.
"""
import argparse


def floor_us(bytes_moved, bw_gbs):
    return bytes_moved / (bw_gbs * 1e9) * 1e6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bw", type=float, required=True, help="peak DRAM bandwidth GB/s (spec sheet)")
    ap.add_argument("--n", type=int, default=1 << 24, help="elements for reduce/scan")
    ap.add_argument("--rows", type=int, default=8192)
    ap.add_argument("--cols", type=int, default=1024)
    ap.add_argument("--bytes", type=int, default=4, help="bytes per element (4=fp32, 2=fp16/bf16)")
    ap.add_argument("--measured-us", type=float, default=None, help="optional measured time to score")
    a = ap.parse_args()

    b = a.bytes
    rows = [
        ("reduce (read N, ~write 1)", a.n * b),
        ("scan   (read N, write N)", 2 * a.n * b),
        ("softmax ideal (read+write R*C)", 2 * a.rows * a.cols * b),
        ("softmax 3-pass, no cache help (3 reads + 1 write)", 4 * a.rows * a.cols * b),
        ("softmax online, 2 reads + 1 write", 3 * a.rows * a.cols * b),
    ]
    print(f"{'kernel':52s} {'bytes':>14s} {'floor (us)':>12s}")
    for name, by in rows:
        print(f"{name:52s} {by:14,d} {floor_us(by, a.bw):12.1f}")
    if a.measured_us:
        by = a.n * b
        eff = floor_us(by, a.bw) / a.measured_us
        print(f"\nIf your reduce took {a.measured_us} us: {eff*100:.0f}% of the DRAM-bandwidth floor.")
    print("\nNote: floors assume every byte crosses DRAM exactly once. Real kernels reach a")
    print("fraction of spec bandwidth; typical well-tuned streaming kernels land well below 100%.")


if __name__ == "__main__":
    main()
