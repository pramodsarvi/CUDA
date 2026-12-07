#!/usr/bin/env python3
"""moe_router.py -- top-k MoE routing, expert-parallel dispatch plan, load imbalance.

Run:  python3 moe_router.py        (needs numpy)

STATUS: untested in the authoring environment.

Steps shown:
  1. gate logits = X @ Wg            (T tokens x E experts)
  2. top-k experts per token, softmax over the selected k logits -> combine weights
  3. expert-parallel placement: expert e lives on GPU e // (E / EP)
  4. all-to-all send matrix: tokens GPU i must ship to GPU j
  5. per-expert load, imbalance ratio (max/mean), and capacity-factor token dropping
Real systems implement step 2-4 with fused GPU kernels (sort tokens by expert,
permute, grouped GEMM); this is the logic, not the speed.
"""
import numpy as np

rng = np.random.default_rng(1)
T, H, E, K, EP = 4096, 128, 16, 2, 4        # tokens (global), hidden, experts, top-k, EP degree
X  = rng.standard_normal((T, H))
Wg = rng.standard_normal((H, E)) * 0.3
# Make routing skewed on purpose (popular experts), like real traffic
Wg[:, 0] += 0.15 * rng.standard_normal(H) + 0.1

logits = X @ Wg
topk_idx = np.argsort(-logits, axis=1)[:, :K]                       # (T,K)
topk_logit = np.take_along_axis(logits, topk_idx, axis=1)
w = np.exp(topk_logit - topk_logit.max(1, keepdims=True))
w /= w.sum(1, keepdims=True)                                        # combine weights, rows sum to 1

load = np.bincount(topk_idx.ravel(), minlength=E)
print("tokens per expert:", load.tolist())
print(f"imbalance (max/mean) = {load.max()/load.mean():.2f}   (1.00 = perfect)")

# Token ownership: tokens are split evenly across EP ranks (data-parallel attention).
owner = np.repeat(np.arange(EP), T // EP)
dest = topk_idx // (E // EP)                                         # destination GPU of each (token,k)
send = np.zeros((EP, EP), dtype=int)
for t in range(T):
    for k in range(K):
        send[owner[t], dest[t, k]] += 1
print("\nall-to-all send matrix (rows=src GPU, cols=dst GPU), token-copies:\n", send)
off_diag = send.sum() - np.trace(send)
print(f"fraction crossing GPUs: {off_diag/send.sum():.2f}  (uniform routing would give {(EP-1)/EP:.2f})")
bytes_per_copy = H * 2   # bf16 hidden vector
print(f"dispatch bytes total = {off_diag*bytes_per_copy/1e6:.2f} MB; combine is the same again")

# Capacity factor: each expert accepts at most cf * (T*K/E) tokens
for cf in [1.0, 1.25, 2.0]:
    cap = int(cf * T * K / E)
    dropped = np.maximum(load - cap, 0).sum()
    print(f"capacity factor {cf:4.2f}: cap/expert={cap}, dropped token-copies={dropped} ({dropped/(T*K)*100:.1f}%)")
print("\nInference engines usually avoid dropping (dropless / grouped GEMM) and instead pay in imbalance:")
print("step time is set by the SLOWEST GPU, i.e. the most loaded one.")
gpu_load = send.sum(0)
print("per-GPU received load:", gpu_load.tolist(), f"-> slowdown vs balanced ~ {gpu_load.max()/gpu_load.mean():.2f}x")
