#!/usr/bin/env python3
"""
03_smoothquant_awq.py -- toy demos of SmoothQuant and AWQ-style scaling.

Run:   python3 03_smoothquant_awq.py   (numpy only)
UNTESTED in the authoring environment.

Setup: Y = X @ W.T. Activations X have a few "outlier channels" (huge columns),
as seen in real LLMs. Weights are well behaved.

SmoothQuant: pick per-input-channel s_j = max|X_j|^alpha / max|W_j|^(1-alpha);
  X' = X / s, W' = W * s  -> Y unchanged mathematically, but outliers move
  from X (hard to quantize) into W (easy).
AWQ-style: weight-only. Scale up salient input channels of W (found from
  activation magnitude) before group quantization, divide X by the same s.

Expected: W8A8 error with SmoothQuant << without; AWQ-style W4 error < plain W4
on the activation-weighted output metric.
"""
import numpy as np

rng = np.random.default_rng(0)


def qsym(x, axis, bits=8):
    qmax = 2 ** (bits - 1) - 1
    s = np.abs(x).max(axis=axis, keepdims=True) / qmax + 1e-12
    return np.clip(np.rint(x / s), -qmax, qmax) * s


def rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(a))


def make_data(n=256, d_in=512, d_out=256):
    X = rng.standard_normal((n, d_in)).astype(np.float32)
    out_ch = rng.choice(d_in, 6, replace=False)
    X[:, out_ch] *= 60.0                                 # outlier channels
    W = (rng.standard_normal((d_out, d_in)) * 0.05).astype(np.float32)
    return X, W


def w8a8(X, W):
    Xq = qsym(X, axis=1)          # per-token dynamic
    Wq = qsym(W, axis=1)          # per-output-channel
    return Xq @ Wq.T


def smoothquant(X, W, alpha=0.5):
    ax = np.abs(X).max(axis=0)
    aw = np.abs(W).max(axis=0)
    s = (ax ** alpha) / (aw ** (1 - alpha) + 1e-8)
    s = np.maximum(s, 1e-5)
    return w8a8(X / s, W * s)


def w4_group(W, g=64):
    d_out, d_in = W.shape
    Wg = W.reshape(d_out, d_in // g, g)
    return qsym(Wg, axis=2, bits=4).reshape(d_out, d_in)


def awq_like(X, W, alpha=0.5, g=64):
    act = np.abs(X).mean(axis=0) + 1e-8
    s = act ** alpha
    s = s / np.sqrt(s.max() * s.min())                   # normalise (keeps scales sane)
    Wq = w4_group(W * s) / s                             # fold 1/s back (kernel would fold into X or W)
    return X @ Wq.T


def main():
    X, W = make_data()
    Y = X @ W.T
    print("W8A8 without smoothing :", f"{rel(Y, w8a8(X, W)):.5f}")
    for a in (0.3, 0.5, 0.7):
        print(f"W8A8 SmoothQuant a={a}:", f"{rel(Y, smoothquant(X, W, a)):.5f}")

    print("\nW4 g64 plain           :", f"{rel(Y, X @ w4_group(W).T):.5f}")
    best = min(((rel(Y, awq_like(X, W, a)), a) for a in np.linspace(0, 1, 11)))
    print(f"W4 g64 AWQ-like best a={best[1]:.1f}:", f"{best[0]:.5f}")
    print("(alpha=0 reproduces plain W4; AWQ grid-searches alpha on calibration data.)")


if __name__ == "__main__":
    main()
