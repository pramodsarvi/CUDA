#!/usr/bin/env python3
"""tp_mlp_sim.py -- prove (numerically) that Megatron-style tensor parallelism is exact.

Run:  python3 tp_mlp_sim.py        (needs numpy)

STATUS: untested in the authoring environment.

MLP:  Y = GELU(X @ W1) @ W2
  W1 is split by COLUMNS across ranks  -> each rank computes its own slice of the
      hidden activation with NO communication (GELU is elementwise, so slices stay independent).
  W2 is split by ROWS across ranks     -> each rank produces a PARTIAL SUM of Y.
  One all-reduce(sum) of the partial Y gives the exact result.
We "simulate" ranks as list entries and the all-reduce as a Python sum.
Also simulates attention-head sharding bookkeeping (heads per rank, KV-head replication).
"""
import numpy as np

def gelu(x):  # tanh approximation
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x**3)))

rng = np.random.default_rng(0)
T, H, F, N = 5, 64, 256, 4            # tokens, hidden, ffn, tensor-parallel degree
X  = rng.standard_normal((T, H))
W1 = rng.standard_normal((H, F)) * 0.1
W2 = rng.standard_normal((F, H)) * 0.1

ref = gelu(X @ W1) @ W2

W1_shards = np.split(W1, N, axis=1)   # column split
W2_shards = np.split(W2, N, axis=0)   # row split
partials = [gelu(X @ w1) @ w2 for w1, w2 in zip(W1_shards, W2_shards)]
tp = sum(partials)                    # <- this line IS the all-reduce
print("max |TP - reference| =", np.abs(tp - ref).max())
assert np.allclose(tp, ref, atol=1e-10)

# Wrong way, for contrast: splitting W1 by ROWS would require summing BEFORE GELU
# (GELU(a)+GELU(b) != GELU(a+b)), i.e. an extra all-reduce in the middle.
a, b = X[:, :H//2] @ W1[:H//2], X[:, H//2:] @ W1[H//2:]
print("row-split W1 w/o sync is wrong by:", np.abs(gelu(a) + gelu(b) - gelu(a + b)).max())

# Communication volume per layer for this MLP: one all-reduce of T*H elements.
print("all-reduce elements per MLP:", T * H, "(independent of F and N)")

# Attention head bookkeeping
n_heads, n_kv, tp = 64, 8, 16
print(f"\nheads/rank = {n_heads//tp}; KV heads {n_kv} < TP {tp} -> each KV head replicated on {tp//n_kv} ranks "
      "(KV cache memory per GPU does not shrink below 1 KV head)")
