# 020 — Coalesced Matrix Multiply

C = A·B for 1024×1024 row-major floats, three ways:

| Variant | Mapping | A sectors / warp / k | B sectors / warp / k | C store sectors / warp |
|---|---|---|---|---|
| bad | `threadIdx.x → row` | 32 (a column: one sector per row) | 1 (broadcast) | 32 |
| coalesced | `threadIdx.x → column` | 1 (broadcast) | 4 (128 B contiguous) | 4 |
| tiled, TILE = 32 | `threadIdx.x → column`, shared `As/Bs` | 4 per 32 k-steps | 4 per 32 k-steps | 4 |

A sector is 32 B; four sectors make a 128 B cache line. A warp's 32 loads are combined into as few sectors as possible, so the thread-to-data mapping decides how many bytes move per useful byte.

## How data moves
- bad / coalesced: HBM → L2 → L1 → registers, no shared memory; only the access pattern differs.
- tiled: HBM → shared (`As[32][32]`, `Bs[32][32]` = 8 KB per block, coalesced row loads) → registers (`As[ty][k]` broadcast, `Bs[k][tx]` conflict-free) → `acc` → C in HBM.

## Build / run
```
nvcc -O2 -std=c++17 -arch=native -o matmul matmul.cu
./matmul
```

## Expected output (RTX 4070 Laptop, CUDA 13.0)
```
N = 1024, 2.15 GFLOP per multiply
sectors (32 B) touched per warp per k-step:  bad A=32 B=1 | coalesced A=1 B=4 | C store: bad 32, coalesced 4
bad map (x->row)           19.501 ms     110.1 GFLOP/s
PASS bad map (x->row)         (max abs err 1.91e-05)
coalesced (x->col)          2.346 ms     915.5 GFLOP/s
PASS coalesced (x->col)       (max abs err 1.91e-05)
smem tiled TILE=32          1.869 ms    1148.7 GFLOP/s
PASS smem tiled TILE=32       (max abs err 1.91e-05)
ALL PASS
```
