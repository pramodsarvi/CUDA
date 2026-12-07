#!/usr/bin/env python3
"""
04_gptq_toy.py -- a minimal GPTQ-style (OBS-based) layer quantizer vs round-to-nearest.

Run:   python3 04_gptq_toy.py     (numpy only)
UNTESTED in the authoring environment.

Idea: minimise ||X W^T - X Wq^T||^2 for one linear layer. The Hessian of that
objective w.r.t. a weight row is H = 2 X^T X (shared by all rows). Quantize one
input column at a time; the rounding error of column j is propagated onto the
not-yet-quantized columns using H^-1 so they compensate.

This is the simple (unblocked, no lazy-batch, no act-order) form. Real GPTQ uses
a Cholesky factor of H^-1 and processes columns in blocks for speed. Compare
with the paper "GPTQ: Accurate Post-Training Quantization for Generative
Pre-trained Transformers".
Expected: GPTQ output error < RTN output error at 3-4 bits on correlated inputs.
"""
import numpy as np

rng = np.random.default_rng(0)


def quant_col(w, scale, qmax):
    return np.clip(np.rint(w / scale), -qmax - 1, qmax) * scale


def rtn(W, bits=3, g=32):
    qmax = 2 ** (bits - 1) - 1
    Wq = np.empty_like(W)
    for j0 in range(0, W.shape[1], g):
        blk = W[:, j0:j0 + g]
        s = np.abs(blk).max(axis=1, keepdims=True) / qmax + 1e-12
        Wq[:, j0:j0 + g] = quant_col(blk, s, qmax)
    return Wq


def gptq(W, X, bits=3, g=32, damp=0.01, exact=True):
    d_out, d_in = W.shape
    qmax = 2 ** (bits - 1) - 1
    H = X.T @ X                                    # (d_in, d_in), factor 2 irrelevant
    H += damp * np.mean(np.diag(H)) * np.eye(d_in)  # dampening for invertibility
    Hinv = np.linalg.inv(H)
    # exact=True: upper Cholesky factor U of H^-1 (H^-1 = U^T U). Row j of U holds exactly the
    # sequentially-downdated inverse's row j, which is what real GPTQ uses.
    # exact=False: reuse the fixed full inverse (an approximation; can lose to RTN).
    U = np.linalg.cholesky(Hinv).T if exact else Hinv
    W = W.copy()
    Wq = np.zeros_like(W)
    scale = None
    for j in range(d_in):
        if j % g == 0:                             # group scale from *current* (updated) weights
            blk = W[:, j:j + g]
            scale = np.abs(blk).max(axis=1) / qmax + 1e-12
        q = quant_col(W[:, j], scale, qmax)
        Wq[:, j] = q
        err = (W[:, j] - q) / U[j, j]              # OBS update strength
        W[:, j + 1:] -= np.outer(err, U[j, j + 1:])
    return Wq


def main():
    d_in, d_out, n = 128, 64, 1024
    # correlated inputs make compensation useful
    A = rng.standard_normal((d_in, d_in)) * 0.3 + np.eye(d_in)
    X = (rng.standard_normal((n, d_in)) @ A).astype(np.float32)
    W = (rng.standard_normal((d_out, d_in)) * 0.1).astype(np.float32)
    Y = X @ W.T
    for bits in (4, 3, 2):
        e_f = np.linalg.norm(Y - X @ gptq(W, X, bits, exact=False).T) / np.linalg.norm(Y)
        e_r = np.linalg.norm(Y - X @ rtn(W, bits).T) / np.linalg.norm(Y)
        e_g = np.linalg.norm(Y - X @ gptq(W, X, bits).T) / np.linalg.norm(Y)
        print(f"{bits}-bit  RTN output err {e_r:.4f}   GPTQ output err {e_g:.4f}   fixed-Hinv approx {e_f:.4f}")
    print("Note: the fixed-Hinv approximation can lose to RTN; the Cholesky form is the real GPTQ update (Exercise 6).")


if __name__ == "__main__":
    main()
