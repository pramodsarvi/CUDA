#!/usr/bin/env python3
"""
01_int8_basics.py -- symmetric / asymmetric INT8 quantization from scratch.

Run:   python3 01_int8_basics.py        (needs only numpy)
UNTESTED in the authoring environment; expected behaviour is described below.

What you will see (expected, not measured):
  * Per-tensor INT8 error is dominated by the largest |value| (outliers).
  * Per-channel / per-group scales shrink the error when rows differ in range.
  * Injecting one outlier makes per-tensor error jump a lot; per-group barely moves.
"""
import numpy as np

rng = np.random.default_rng(0)


def quant_sym(x, scale, qmax=127):
    """x_q = clip(round(x/scale), -qmax, qmax). Using -127..127 (not -128) keeps it symmetric."""
    return np.clip(np.rint(x / scale), -qmax, qmax).astype(np.int8)


def dequant(q, scale):
    return q.astype(np.float32) * scale


def quant_asym(x, qmin=-128, qmax=127):
    """Affine: x ~= scale * (q - zero_point). Good for skewed ranges (e.g. post-ReLU)."""
    lo, hi = float(x.min()), float(x.max())
    scale = (hi - lo) / (qmax - qmin)
    zp = int(np.rint(qmin - lo / scale))
    q = np.clip(np.rint(x / scale) + zp, qmin, qmax).astype(np.int16)
    return q, scale, zp


def rel_err(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(a))


def main():
    # A fake weight matrix whose rows have very different ranges.
    W = rng.standard_normal((64, 256)).astype(np.float32)
    W *= rng.uniform(0.05, 2.0, size=(64, 1)).astype(np.float32)

    # --- per-tensor
    s = np.abs(W).max() / 127
    err_t = rel_err(W, dequant(quant_sym(W, s), s))

    # --- per-output-channel (one scale per row)
    s_c = np.abs(W).max(axis=1, keepdims=True) / 127
    err_c = rel_err(W, dequant(quant_sym(W, s_c), s_c))

    # --- per-group of 64 along the input dim
    G = 64
    Wg = W.reshape(64, 256 // G, G)
    s_g = np.abs(Wg).max(axis=2, keepdims=True) / 127
    err_g = rel_err(Wg, dequant(quant_sym(Wg, s_g), s_g))

    print("== weights with heterogeneous rows ==")
    print(f"per-tensor  rel err: {err_t:.5f}")
    print(f"per-channel rel err: {err_c:.5f}")
    print(f"per-group64 rel err: {err_g:.5f}")

    # --- outlier experiment
    W2 = W.copy()
    W2[0, 0] = 60.0  # one huge outlier
    s = np.abs(W2).max() / 127
    err_t2 = rel_err(W2, dequant(quant_sym(W2, s), s))
    Wg2 = W2.reshape(64, 256 // G, G)
    s_g2 = np.abs(Wg2).max(axis=2, keepdims=True) / 127
    err_g2 = rel_err(Wg2, dequant(quant_sym(Wg2, s_g2), s_g2))
    print("\n== after injecting one outlier (60.0) ==")
    print(f"per-tensor  rel err: {err_t2:.5f}   <- blows up")
    print(f"per-group64 rel err: {err_g2:.5f}   <- outlier only hurts its own group")

    # --- INT8 GEMM: integer accumulate, then rescale once.
    X = rng.standard_normal((8, 256)).astype(np.float32)
    sx = np.abs(X).max(axis=1, keepdims=True) / 127          # per-token activation scale
    Xq = quant_sym(X, sx)
    Wq = quant_sym(W, s_c)                                   # per-channel weight scale
    acc = Xq.astype(np.int32) @ Wq.astype(np.int32).T        # INT32 accumulate (what tensor cores do)
    Y_q = acc.astype(np.float32) * sx * s_c.T                # one rescale: outer product of scales
    Y = X @ W.T
    print(f"\nINT8 GEMM output rel err vs FP32: {rel_err(Y, Y_q):.5f}")

    # --- asymmetric example on post-ReLU-like data
    A = np.maximum(rng.standard_normal(10000), 0).astype(np.float32)
    q, sc, zp = quant_asym(A)
    A_hat = sc * (q.astype(np.float32) - zp)
    print(f"\nasymmetric: scale={sc:.5f} zero_point={zp} rel err={rel_err(A, A_hat):.5f}")


if __name__ == "__main__":
    main()
