#!/usr/bin/env python3
"""
kv_cache_calculator.py -- KV-cache and weight memory math for decoder-only LLMs.

Run:   python3 kv_cache_calculator.py
       python3 kv_cache_calculator.py --model llama3-8b --ctx 8192 --batch 32 --kv-dtype fp8
Needs: Python 3.8+, standard library only. (UNTESTED in the authoring environment;
       the arithmetic is simple enough to verify by hand -- see README lesson 4.)

KEY FORMULA (per token, whole model):
    kv_bytes_per_token = 2 (K and V) * n_layers * n_kv_heads * head_dim * bytes_per_elem

Architecture numbers below are the publicly documented configs of these
model families (layers, KV heads, head_dim, approx params). Double-check
against the model's config.json before relying on them for real planning.
"""
import argparse

# name: (n_layers, n_q_heads, n_kv_heads, head_dim, approx_params_in_billions)
MODELS = {
    "llama2-7b":  (32, 32, 32, 128, 6.74),   # MHA: kv heads == q heads
    "llama3-8b":  (32, 32,  8, 128, 8.03),   # GQA: 8 KV heads shared by 32 Q heads
    "llama3-70b": (80, 64,  8, 128, 70.6),   # GQA
}
BYTES = {"fp32": 4.0, "fp16": 2.0, "bf16": 2.0, "fp8": 1.0, "int8": 1.0, "int4": 0.5}


def kv_bytes_per_token(layers, kv_heads, head_dim, kv_dtype):
    return 2 * layers * kv_heads * head_dim * BYTES[kv_dtype]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, choices=list(MODELS))
    ap.add_argument("--ctx", type=int, default=4096, help="tokens per sequence (prompt+output)")
    ap.add_argument("--batch", type=int, default=16, help="concurrent sequences")
    ap.add_argument("--w-dtype", default="fp16", choices=list(BYTES))
    ap.add_argument("--kv-dtype", default="fp16", choices=list(BYTES))
    ap.add_argument("--gpu-gb", type=float, default=80.0, help="GPU memory in GB (decimal)")
    ap.add_argument("--util", type=float, default=0.90, help="fraction of GPU memory you allow yourself to use")
    a = ap.parse_args()

    names = [a.model] if a.model else list(MODELS)
    for name in names:
        L, hq, hkv, d, params_b = MODELS[name]
        per_tok = kv_bytes_per_token(L, hkv, d, a.kv_dtype)
        weights = params_b * 1e9 * BYTES[a.w_dtype]
        per_seq = per_tok * a.ctx
        total_kv = per_seq * a.batch
        budget = a.gpu_gb * 1e9 * a.util
        free_for_kv = budget - weights          # ignores activations/workspace: subtract ~1-3 GB in practice
        max_tokens = max(0.0, free_for_kv / per_tok)
        print(f"== {name}  (layers={L}, q_heads={hq}, kv_heads={hkv}, head_dim={d})")
        print(f"  KV per token         : {per_tok/1024:9.1f} KiB  ({kv_bytes_per_token(L,hkv,d,a.kv_dtype):,.0f} B)")
        print(f"  KV per sequence      : {per_seq/1e9:9.3f} GB   at ctx={a.ctx}")
        print(f"  KV for batch={a.batch:<4}    : {total_kv/1e9:9.3f} GB")
        print(f"  weights ({a.w_dtype})       : {weights/1e9:9.2f} GB")
        print(f"  free for KV on {a.gpu_gb:.0f}GB : {free_for_kv/1e9:9.2f} GB  (util={a.util})")
        if free_for_kv <= 0:
            print("  -> weights do not fit on ONE GPU: need tensor parallelism or quantization")
        else:
            print(f"  max cached tokens    : {max_tokens:12,.0f}  -> ~{max_tokens/a.ctx:,.0f} sequences of {a.ctx} tokens")
        print()


if __name__ == "__main__":
    main()
