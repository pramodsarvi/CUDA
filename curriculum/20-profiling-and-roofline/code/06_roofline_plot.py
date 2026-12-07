#!/usr/bin/env python3
# RUN_SH: "$BIN/curriculum_20-profiling-and-roofline_code_02_roofline_kernels" > /tmp/roofline.csv && "$PY" 06_roofline_plot.py /tmp/roofline.csv --peak-gflops 20000 --peak-gbs 256 --out /tmp/roofline.png
"""06_roofline_plot.py -- plot a roofline from the CSV printed by 02_roofline_kernels.

Run:   python3 06_roofline_plot.py roofline.csv --peak-gflops 20000 --peak-gbs 800
       (the two peaks above are PLACEHOLDERS: look up your own GPU's spec-sheet values.)
Needs: pip install matplotlib   (UNTESTED here; see README.)

Roofline model:  attainable GFLOP/s = min(peak_gflops, AI * peak_gbs)
The knee ("machine balance") is at AI* = peak_gflops / peak_gbs  [flop/byte].
"""
import argparse
import csv

import matplotlib
matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--peak-gflops", type=float, required=True)
    ap.add_argument("--peak-gbs", type=float, required=True)
    ap.add_argument("--out", default="roofline.png")
    a = ap.parse_args()

    ai, gf = [], []
    with open(a.csv) as f:
        for row in csv.DictReader(f):
            ai.append(float(row["ai_flop_per_byte"]))
            gf.append(float(row["gflops"]))

    knee = a.peak_gflops / a.peak_gbs
    xs = [2 ** (k / 4) for k in range(-12, 44)]            # log-spaced AI values
    roof = [min(a.peak_gflops, x * a.peak_gbs) for x in xs]

    plt.figure(figsize=(7, 5))
    plt.loglog(xs, roof, "k-", label="roofline (spec peaks)")
    plt.loglog(ai, gf, "o--", label="measured (02_roofline_kernels)")
    plt.axvline(knee, color="gray", ls=":", label=f"machine balance = {knee:.1f} flop/B")
    plt.xlabel("Arithmetic intensity (FLOP / byte of DRAM traffic)")
    plt.ylabel("Performance (GFLOP/s)")
    plt.title("Roofline")
    plt.legend()
    plt.grid(True, which="both", alpha=0.3)
    plt.savefig(a.out, dpi=150, bbox_inches="tight")
    print(f"wrote {a.out}; knee at {knee:.2f} flop/byte")


if __name__ == "__main__":
    main()
