#!/usr/bin/env python3
"""
05_kv_cache_quant.py -- KV-cache size calculator + INT8/INT4 attention error demo.

Run:   python3 05_kv_cache_quant.py    (numpy only)
UNTESTED in the authoring environment.

Part 1: exact arithmetic for KV memory (formula, not a benchmark).
Part 2: quantize K per-channel and V per-token (the layout several KV-quant
        papers recommend because K has outlier *channels* while V does not) and
        measure error in the attention output.
"""
import numpy as np

rng = np.random.default_rng(0)


def kv_bytes(layers, kv_heads, head_dim, seq, batch, bytes_per_elem):
    return 2 * layers * kv_heads * head_dim * seq * batch * bytes_per_elem  # 2 = K and V


def part1():
    # Llama-2-7B-like shape: 32 layers, 32 KV heads, head_dim 128 (MHA)
    # Llama-3-8B-like shape: 32 layers, 8 KV heads (GQA), head_dim 128
    for name, L, H in (("MHA 32 kv-heads", 32, 32), ("GQA  8 kv-heads", 32, 8)):
        for dt, b in (("FP16", 2), ("FP8/INT8", 1), ("INT4", 0.5)):
            gb = kv_bytes(L, H, 128, 4096, 1, b) / 2 ** 30
            print(f"{name:16s} {dt:9s} seq=4096 batch=1 -> {gb:6.3f} GiB (per sequence)")


def qsym(x, axis, bits):
    qmax = 2 ** (bits - 1) - 1
    s = np.abs(x).max(axis=axis, keepdims=True) / qmax + 1e-12
    return np.clip(np.rint(x / s), -qmax, qmax) * s


def softmax(x):
    x = x - x.max(-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(-1, keepdims=True)


def part2():
    T, d = 512, 128
    K = rng.standard_normal((T, d)).astype(np.float32)
    K[:, [3, 77]] *= 12                      # outlier channels in K
    V = rng.standard_normal((T, d)).astype(np.float32)
    q = rng.standard_normal((1, d)).astype(np.float32)

    def attn(Kx, Vx):
        return softmax(q @ Kx.T / np.sqrt(d)) @ Vx

    ref = attn(K, V)
    for bits in (8, 4):
        # per-token for K  (scale per row)  vs  per-channel for K (scale per column)
        e_tok = np.linalg.norm(ref - attn(qsym(K, 1, bits), qsym(V, 1, bits)))
        e_ch = np.linalg.norm(ref - attn(qsym(K, 0, bits), qsym(V, 1, bits)))
        n = np.linalg.norm(ref)
        print(f"INT{bits}: K per-token err {e_tok / n:.4f} | K per-channel err {e_ch / n:.4f}")
    print("Expected: per-channel K is better when K has outlier channels.")
    print("Caveat: per-channel K needs scales over many tokens, so streaming decode")
    print("must buffer a group of recent tokens in higher precision (see README).")


if __name__ == "__main__":
    part1()
    print()
    part2()
