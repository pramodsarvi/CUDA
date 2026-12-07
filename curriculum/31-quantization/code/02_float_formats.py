#!/usr/bin/env python3
"""
02_float_formats.py -- enumerate FP8 (E4M3/E5M2) and FP4 (E2M1) values and
simulate block-scaled formats (MXFP4-style and NVFP4-style).

Run:   python3 02_float_formats.py      (numpy only)
UNTESTED in the authoring environment.

Facts used (verify against the OCP Microscaling spec / NVIDIA docs):
  * FP4 E2M1 magnitudes: {0, 0.5, 1, 1.5, 2, 3, 4, 6}; max 6.
  * FP8 E4M3 (the "fn" variant used by NVIDIA): max 448, no infinities.
  * FP8 E5M2: max 57344, has inf/nan like IEEE.
  * MXFP4: blocks of 32 elements share one E8M0 scale (a pure power of two).
  * NVFP4: blocks of 16 elements share one E4M3 scale, plus a per-tensor FP32 scale.
This is a *simulation* of the rounding behaviour, not a bit-exact implementation.
"""
import numpy as np

FP4_MAGS = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=np.float32)


def round_to_grid(x, grid_mags):
    """Round |x| to nearest representable magnitude, keep the sign."""
    sign = np.sign(x)
    a = np.abs(x)
    idx = np.abs(a[..., None] - grid_mags).argmin(axis=-1)
    return sign * grid_mags[idx]


def fp_values(exp_bits, man_bits, bias, max_exp_special=False):
    """Enumerate non-negative finite values of a small float (no inf/nan handling)."""
    vals = set()
    for e in range(2 ** exp_bits):
        for m in range(2 ** man_bits):
            if e == 0:   # subnormal
                v = (m / 2 ** man_bits) * 2.0 ** (1 - bias)
            else:
                v = (1 + m / 2 ** man_bits) * 2.0 ** (e - bias)
            vals.add(v)
    return np.array(sorted(vals), dtype=np.float32)


def e4m3_grid():
    g = fp_values(4, 3, 7)
    return g[g <= 448.0]  # E4M3fn: the all-ones pattern is NaN, so max finite is 448


def round_e4m3(x):
    """Round positive scale values to E4M3 (used for NVFP4 block scales)."""
    return round_to_grid(x, e4m3_grid())


def quant_mxfp4(x, block=32):
    x = x.reshape(-1, block)
    amax = np.abs(x).max(axis=1, keepdims=True) + 1e-30
    # E8M0 scale: power of two. Pick so amax/scale <= 6 (FP4 max).
    scale = 2.0 ** np.ceil(np.log2(amax / 6.0))
    q = round_to_grid(x / scale, FP4_MAGS)
    return (q * scale).reshape(-1)


def quant_nvfp4(x, block=16):
    x = x.reshape(-1, block)
    t_amax = np.abs(x).max()
    # Per-tensor FP32 scale maps the largest block scale into E4M3 range.
    s_tensor = t_amax / (6.0 * 448.0)
    amax = np.abs(x).max(axis=1, keepdims=True) + 1e-30
    s_block = round_e4m3(amax / 6.0 / s_tensor)           # stored as E4M3
    scale = s_block * s_tensor
    q = round_to_grid(x / scale, FP4_MAGS)
    return (q * scale).reshape(-1)


def rel_err(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(a))


def main():
    print("FP4 E2M1 magnitudes :", FP4_MAGS.tolist())
    g = e4m3_grid()
    print(f"E4M3 grid: {len(g)} non-negative values, max={g.max()}, min subnormal={g[1]}")
    print("E5M2 max = (1 + 3/4) * 2^15 =", 1.75 * 2 ** 15)

    rng = np.random.default_rng(1)
    x = rng.standard_normal(4096).astype(np.float32)
    x[::257] *= 8  # sprinkle outliers

    print("\nRelative error on Gaussian data with outliers:")
    print(f"  MXFP4  (block 32, E8M0 scale): {rel_err(x, quant_mxfp4(x)):.4f}")
    print(f"  NVFP4  (block 16, E4M3 scale): {rel_err(x, quant_nvfp4(x)):.4f}")
    # Expected: NVFP4 <= MXFP4 typically, because smaller blocks + finer scale grid.
    # Naive per-tensor FP4 for comparison:
    s = np.abs(x).max() / 6
    print(f"  per-tensor FP4               : {rel_err(x, round_to_grid(x / s, FP4_MAGS) * s):.4f}")

    # Effective bits per weight (storage cost):
    print("\nEffective bits/element:")
    print("  MXFP4 :", 4 + 8 / 32)
    print("  NVFP4 :", 4 + 8 / 16, "(+ negligible per-tensor FP32)")
    print("  INT4 g128 w/ FP16 scale:", 4 + 16 / 128)


if __name__ == "__main__":
    main()
