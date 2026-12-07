#!/usr/bin/env python3
"""kv_transfer_cost.py -- KV-cache size and prefill->decode transfer cost (disaggregation).

Run:  python3 kv_transfer_cost.py     (pure Python)

STATUS: run with Python 3 during review; link speeds are ILLUSTRATIVE ASSUMPTIONS.

KV bytes per token = 2 (K and V) * layers * kv_heads * head_dim * bytes_per_elem
"""

def kv_bytes_per_token(layers, kv_heads, head_dim, bytes_per=2):
    return 2 * layers * kv_heads * head_dim * bytes_per

models = {
    # name: (layers, kv_heads, head_dim)  -- shapes written from memory of public configs; verify before relying
    "70B-class GQA (80L, 8 KV, 128d)": (80, 8, 128),
    "8B-class GQA  (32L, 8 KV, 128d)": (32, 8, 128),
    "70B-class if MHA (80L, 64 KV, 128d)": (80, 64, 128),
}
links = {                                   # bytes/s, assumed effective
    "PCIe-class 25 GB/s": 25e9,
    "400 Gb/s NIC (~50 GB/s)": 50e9,
    "NVLink-class 450 GB/s": 450e9,
}

for name, (L, kvh, hd) in models.items():
    per_tok = kv_bytes_per_token(L, kvh, hd)
    print(f"\n{name}: {per_tok/1024:.0f} KiB per token")
    for prompt in [1024, 8192, 32768]:
        total = per_tok * prompt
        row = f"  prompt={prompt:6d}: {total/2**30:7.2f} GiB | "
        row += " | ".join(f"{ln}: {total/bw*1e3:8.1f} ms" for ln, bw in links.items())
        print(row)

# Is it worth disaggregating? Compare transfer time with the prefill compute time it frees.
# Prefill FLOPs ~= 2 * params * prompt_tokens. Assume sustained 400 TFLOP/s (ASSUMPTION).
params, prompt, flops = 70e9, 8192, 400e12
t_prefill = 2 * params * prompt / flops
t_xfer = kv_bytes_per_token(80, 8, 128) * prompt / 50e9
print(f"\n70B, 8192-token prompt: prefill compute ~{t_prefill*1e3:.0f} ms (at assumed 400 TFLOP/s, whole model on one 'virtual' device),")
print(f"KV transfer over ~50 GB/s: ~{t_xfer*1e3:.0f} ms -> overlap layer-by-layer to hide it.")
