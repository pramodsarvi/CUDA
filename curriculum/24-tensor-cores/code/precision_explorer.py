#!/usr/bin/env python3
"""precision_explorer.py -- see what FP16 / BF16 / TF32 / FP8-E4M3 / FP8-E5M2 do to numbers.
Run:  python3 precision_explorer.py        (needs numpy only)
UNTESTED in authoring environment. Emulation only: real tensor cores may differ in rounding
details of accumulation, but input rounding formats are as described (round-to-nearest-even here).
"""
import numpy as np

def round_mantissa(x, mbits):
    """Round float32 x to `mbits` explicit mantissa bits (keeps FP32's 8 exponent bits).
    mbits=7 -> BF16 range/precision, mbits=10 -> TF32 precision (10-bit mantissa, 8-bit exponent)."""
    x = np.asarray(x, dtype=np.float32)
    u = x.view(np.uint32).astype(np.uint64)
    drop = 23 - mbits
    half = np.uint64(1) << np.uint64(drop - 1)
    lsb = (u >> np.uint64(drop)) & np.uint64(1)
    u = (u + half - np.uint64(1) + lsb) >> np.uint64(drop) << np.uint64(drop)  # round-nearest-even
    return (u & np.uint64(0xFFFFFFFF)).astype(np.uint32).view(np.float32)

def to_fp16(x): return np.asarray(x, np.float32).astype(np.float16).astype(np.float32)
def to_bf16(x): return round_mantissa(x, 7)
def to_tf32(x): return round_mantissa(x, 10)

def fp8_grid(ebits, mbits, bias, max_finite):
    """Enumerate all finite non-negative values of a tiny float format (no inf/nan handling beyond max)."""
    vals = set()
    for e in range(2**ebits):
        for m in range(2**mbits):
            v = (m / 2**mbits) * 2.0**(1 - bias) if e == 0 else (1 + m / 2**mbits) * 2.0**(e - bias)
            if v <= max_finite: vals.add(v)
    return np.array(sorted(vals), dtype=np.float32)

E4M3 = fp8_grid(4, 3, 7, 448.0)      # max finite 448
E5M2 = fp8_grid(5, 2, 15, 57344.0)   # max finite 57344
def to_grid(x, grid):
    x = np.asarray(x, np.float32); s = np.sign(x); a = np.minimum(np.abs(x), grid[-1])
    idx = np.abs(a[..., None] - grid).argmin(-1)   # nearest representable (ties: not exactly RNE)
    return s * grid[idx]

if __name__ == "__main__":
    print("%-12s %-12s %-12s %-12s %-12s %-12s" % ("value", "fp32", "fp16", "bf16", "tf32", "e4m3"))
    for v in [1/3, 3.14159265, 1000.1, 65519.0, 1e-5, 1e-8, 70000.0]:
        print("%-12.8g %-12.8g %-12.8g %-12.8g %-12.8g %-12.8g" %
              (v, np.float32(v), to_fp16(v), to_bf16(v), to_tf32(v), to_grid(v, E4M3)))
    print("\nNote: 70000 -> fp16 gives inf (max fp16 = 65504), bf16/tf32 keep range. 1e-8 underflows in fp16.")

    # Dot-product experiment: accumulate 4096 products in FP16 vs FP32.
    rng = np.random.default_rng(0)
    a = rng.standard_normal(4096).astype(np.float32); b = rng.standard_normal(4096).astype(np.float32)
    exact = float(np.dot(a.astype(np.float64), b.astype(np.float64)))
    for name, fn in [("fp16", to_fp16), ("bf16", to_bf16), ("tf32", to_tf32)]:
        ra, rb = fn(a), fn(b)
        acc32 = float(np.sum(ra.astype(np.float64) * rb))           # fp32-ish accumulation (tensor-core style)
        acc16 = np.float16(0)
        for x, y in zip(ra, rb): acc16 = np.float16(acc16 + np.float16(x * y))   # pure fp16 accumulation
        print("%s inputs: err with fp32 acc = %.3e   err with fp16 acc = %.3e" % (name, abs(acc32-exact), abs(float(acc16)-exact)))
    print("Lesson: low-precision INPUTS are usually fine; low-precision ACCUMULATION is where error explodes.")
