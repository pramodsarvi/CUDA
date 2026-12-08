# 023 – Kernel fusion: GEMM + bias + GELU + residual + LayerNorm

`out = LayerNorm( GELU(X·W + b) + R )` — the tail of a transformer MLP block. X is 16384×128,
W is 128×256, so every intermediate tensor is 16384×256 floats = 16.8 MB.

## Variants
| Variant | Kernels | Intermediates in HBM | Ideal HBM bytes |
|---|---|---|---|
| V1 unfused | gemm → T1, bias → T2, GELU → T3, +R → T4, LayerNorm → out | T1, T2, T3, T4 | X+W + 10·Y = 176 MB |
| V2 fused epilogue | gemm+bias+GELU+R → Y, LayerNorm → out | Y | X+W + 4·Y = 76 MB |
| V3 fully fused | gemm+bias+GELU+R+LayerNorm → out | none | X+W + 2·Y = 42 MB |

(Y = 16.8 MB; 10·Y in V1 = T1 write, T1 read + T2 write, T2 read + T3 write, T3 + R read + T4 write, T4 read + out write.)

## How data moves
All three share one GEMM main loop (`gemm_rows<EPI>`): a block of 256 threads owns BM=16 rows ×
all 256 columns. The X tile (16×32) is staged HBM → shared memory; each thread streams its column
of W (coalesced, L2-resident, 128 KB) and keeps **16 accumulators in registers**.
- `EPI_NONE` stores the raw accumulators (T1) and four more kernels each re-read and re-write the tensor.
- `EPI_BGR` applies `+b[t]`, GELU (`0.5·v·(1+erf(v/√2))`) and `+R` to the registers before the only store.
- `EPI_FULL` additionally computes LayerNorm: because the block holds every column of its rows, the row
  `sum`/`sumsq` are reduced with warp shuffles + an 16×8 `float2` shared array, and the normalised value
  is the only thing written.

The general rule: an elementwise op after a GEMM costs ~0 FLOP-time but a full HBM round trip if it is
its own kernel. Fusing a row reduction (LayerNorm, softmax) is possible when one block owns whole rows.

## Build / run
```
nvcc -O2 -std=c++17 -arch=native -o fusion fusion.cu && ./fusion
```

## Expected output (RTX 4070 Laptop, CUDA 13.0)
```
out = LayerNorm(GELU(X[16384 x 128] * W[128 x 256] + b) + R)   intermediate tensor = 16.8 MB
V1 unfused chain           5 kernel(s)  HBM  176.3 MB    0.687 ms  1563.3 GFLOP/s   256.7 GB/s  PASS (max abs err 2.6e-06)
V2 fused epilogue + LN     2 kernel(s)  HBM   75.6 MB    0.401 ms  2676.0 GFLOP/s   188.5 GB/s  PASS (max abs err 3.1e-06)
V3 fully fused (+LN)       1 kernel(s)  HBM   42.1 MB    0.327 ms  3284.1 GFLOP/s   128.7 GB/s  PASS (max abs err 3.1e-06)
ALL PASS
```
V1 → V3 is 2.1× faster. The 16.8 MB intermediates partly stay in the 32 MB L2, which is why V1's
"effective" GB/s exceeds DRAM bandwidth; on bigger tensors the gap widens.
