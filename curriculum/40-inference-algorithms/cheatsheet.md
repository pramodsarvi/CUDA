# Module 40 cheatsheet

| Algorithm | One-line design | Key formula / structure | Don't use when |
|---|---|---|---|
| Online softmax | one pass, fix old sum when max grows | `d = d*e^(m_old-m_new) + e^(x-m_new)`; merge `(ma,da)+(mb,db)` associative | row fits in registers (3-pass fine) |
| FlashAttention | stream K/V tiles, never store NxN | per tile: `m'=max(m,max s); a=e^(m-m'); l=a*l+sum p; o=a*o+p.V`; out=o/l | N tiny |
| PagedAttention | OS-style paging for KV | block table: logical block -> physical; `blk=pos/bs, off=pos%bs`; ref counts + copy-on-write | single request, known max length |
| Radix prefix cache | longest-prefix match on token trie | edges hold token runs; split edge on partial match | no shared prefixes; multi-tenant timing-leak concern |
| Continuous batching | schedule per iteration, refill slots | retire finished -> admit waiting (if KV fits) -> one forward | uniform-length offline jobs |
| Speculative decoding | draft gamma, verify in one pass | accept `min(1,p/q)`; residual `max(0,p-q)/Z`; tokens/pass `(1-a^(g+1))/(1-a)` | big batches, low acceptance |
| Sampling | top-K + normaliser, not full sort | temp: `l/T`; top-p keep smallest prefix with cum>=p; renormalise; invert CDF | T=0 (use argmax) |
| Beam search | W best partial sequences | score = sum log p; top-W over WxV (two-stage); fork KV | open-ended chat (bland output) |
| KV eviction | LRU for cached blocks; window+sinks for live tokens | evict leaves first, only ref==0 | tasks needing exact long-range recall (token eviction is lossy) |
| MoE routing | softmax, top-k, renormalise | `L_aux = E*sum f_e P_e` (=1 balanced, ~E collapsed); cap = cf*T*k/E | small model/cluster |

## Numbers to remember (all hand-verified)
- x=[1,3,2]: m=3, d=1.5032, softmax [0.0900, 0.6652, 0.2447].
- Flash trace scores [1,3,2,0], v=[10,20,30,40] -> 22.14.
- Paged: bs=4, len 10 -> table [0,1,2]; pos 9 -> (block 2, offset 1).
- Spec: p=[.5,.5], q=[.8,.2]: accept token0 w.p. 0.625; output exactly p; alpha=0.7; gamma=4 -> 2.77 tokens/pass (idealised).
- Scheduler lengths [2,8,3,1], B=2: static 11 steps, continuous 8.
- Per-token KV = 2 x layers x kv_heads x head_dim x bytes (example 32/8/128/fp16 = 128 KiB).

## Commands
```
python3 code/inference_algos.py
nvcc -O2 -std=c++14 -o X code/X.cu && ./X     # X = online_softmax | flash_attention | sampling | moe_gating
```
Remember: the .cu files were not compiled by the author.
