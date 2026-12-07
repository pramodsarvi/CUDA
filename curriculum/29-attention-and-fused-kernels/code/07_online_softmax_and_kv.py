#!/usr/bin/env python3
"""07_online_softmax_and_kv.py -- pure NumPy: verify the maths before writing CUDA.
Run:  pip install numpy && python3 07_online_softmax_and_kv.py
STATUS: untested in the authoring environment. Expected: all 'OK' lines, tiny errors (<1e-10 in float64).
"""
import numpy as np

def softmax_ref(x):
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)

def online_softmax(x, block=7):
    """Stream x in blocks keeping (m, d); same merge rule used by the CUDA kernels."""
    m, d = -np.inf, 0.0
    for i in range(0, len(x), block):
        b = x[i:i+block]
        mb = b.max()
        nm = max(m, mb)
        d = d * (0.0 if m == -np.inf else np.exp(m - nm)) + np.exp(b - nm).sum()
        m = nm
    return np.exp(x - m) / d

def attention_ref(Q, K, V, causal=True):
    S = Q @ K.T / np.sqrt(Q.shape[1])
    if causal:
        S = np.where(np.tril(np.ones_like(S)) > 0, S, -np.inf)
    return softmax_ref(S) @ V

def flash_forward(Q, K, V, Bc=16, causal=True):
    """Flash forward for all rows at once (vectorised over rows, loop over K/V tiles)."""
    N, D = Q.shape
    m = np.full(N, -np.inf); l = np.zeros(N); O = np.zeros((N, D))
    for j0 in range(0, N, Bc):
        Kt, Vt = K[j0:j0+Bc], V[j0:j0+Bc]
        S = Q @ Kt.T / np.sqrt(D)
        if causal:
            cols = np.arange(j0, j0 + len(Kt))[None, :]
            S = np.where(cols <= np.arange(N)[:, None], S, -np.inf)
        mn = np.maximum(m, S.max(1))
        ok = np.isfinite(mn)
        corr = np.where(np.isfinite(m), np.exp(m - np.where(ok, mn, 0)), 0.0)
        P = np.where(ok[:, None], np.exp(S - np.where(ok, mn, 0)[:, None]), 0.0)
        l = l * corr + P.sum(1)
        O = O * corr[:, None] + P @ Vt
        m = np.where(ok, mn, m)
    return O / l[:, None]

def split_kv_decode(q, K, V, splits=5):
    """Flash-Decoding: partial (m,l,o) per KV chunk, then merge."""
    parts = []
    for idx in np.array_split(np.arange(len(K)), splits):
        s = K[idx] @ q / np.sqrt(len(q))
        m = s.max(); p = np.exp(s - m)
        parts.append((m, p.sum(), p @ V[idx]))
    M = max(p[0] for p in parts)
    L = sum(p[1] * np.exp(p[0] - M) for p in parts)
    o = sum(p[2] * np.exp(p[0] - M) for p in parts)
    return o / L

def kv_bytes_per_token(layers, kv_heads, head_dim, bytes_per=2):
    return 2 * layers * kv_heads * head_dim * bytes_per

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    x = rng.normal(size=100) * 5
    print("online softmax OK:", np.abs(online_softmax(x) - softmax_ref(x)).max() < 1e-12)
    N, D = 100, 16
    Q, K, V = (rng.normal(size=(N, D)) for _ in range(3))
    print("flash forward OK:", np.abs(flash_forward(Q, K, V) - attention_ref(Q, K, V)).max() < 1e-10)
    q = rng.normal(size=D)
    ref = softmax_ref(K @ q / np.sqrt(D)) @ V
    print("split-KV merge OK:", np.abs(split_kv_decode(q, K, V) - ref).max() < 1e-10)
    # KV-cache size calculator (formula, not a benchmark)
    for name, kvh in [("MHA 32 kv heads", 32), ("GQA 8 kv heads", 8), ("MQA 1 kv head", 1)]:
        b = kv_bytes_per_token(32, kvh, 128)
        print(f"{name:18s}: {b:>8d} B/token = {b*4096/2**30:.3f} GiB per 4096-token sequence")
    # MLA caches one latent vector per token per layer; width = kv_lora_rank + rope_dim (check the DeepSeek-V2 paper for exact values)
    print("MLA example width 512+64 =", 576, "elements/token/layer ->", 32 * 576 * 2, "B/token for 32 layers fp16")
