#!/usr/bin/env python3
"""KV-cache sizing and decode roofline calculator (pure Python, no deps).
Run:  python3 kv_cache_math.py
Edit the MODELS dict to match a model's config.json (num_hidden_layers,
num_key_value_heads, head_dim). Formulas are exact; bandwidth is an INPUT you set.
"""
MODELS = {
    # name: (layers, kv_heads, head_dim, params_billions)  -- check config.json yourself
    "llama3-8B-like":  (32, 8, 128, 8.0),
    "llama3-70B-like": (80, 8, 128, 70.0),
}

def kv_bytes_per_token(layers, kv_heads, head_dim, dtype_bytes=2):
    # 2 = one K and one V tensor per layer
    return 2 * layers * kv_heads * head_dim * dtype_bytes

def main():
    hbm_gb, bw_gbs = 80.0, 2000.0   # ILLUSTRATIVE GPU: capacity GB, bandwidth GB/s. Set yours.
    for name, (L, H, D, P) in MODELS.items():
        for wbytes, wname in ((2, "fp16"), (1, "fp8/int8")):
            w_gb = P * wbytes
            kv_tok = kv_bytes_per_token(L, H, D, 2)
            free_gb = max(0.0, hbm_gb * 0.9 - w_gb)       # 0.9 ~ gpu_memory_utilization
            max_tokens = int(free_gb * 1e9 / kv_tok)
            print(f"{name} weights={wname}: weights={w_gb:.0f}GB kv/token={kv_tok/1024:.0f}KiB "
                  f"free={free_gb:.0f}GB -> {max_tokens:,} cached tokens "
                  f"(= {max_tokens//4096} seqs of 4k)")
            # Decode lower bound at batch 1: must stream all weights once per token.
            t_ms = w_gb / bw_gbs * 1e3
            print(f"   batch-1 decode floor ~ {t_ms:.1f} ms/token (weights only, ignores KV)")
            # Batch B: weights read once, KV read per sequence.
            for B, ctx in ((1, 4096), (32, 4096), (128, 4096)):
                kv_read_gb = B * ctx * kv_tok / 1e9
                t = (w_gb + kv_read_gb) / bw_gbs * 1e3
                print(f"   B={B:<4} ctx={ctx}: step >= {t:.1f} ms -> {B/(t/1e3):,.0f} tok/s aggregate (upper bound)")
if __name__ == "__main__":
    main()
