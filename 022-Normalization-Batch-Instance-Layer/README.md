# 022 – BatchNorm, InstanceNorm, LayerNorm (+ GroupNorm, RMSNorm)

All of them compute `y = (x - mean) / sqrt(var + eps) * gamma + beta`. They differ **only in which
elements share one mean/variance**. For an NCHW tensor (here N=8, C=32, H=W=16):

| Norm | statistics over | one CUDA block per | elements/block | memory pattern of the block |
|---|---|---|---|---|
| BatchNorm | N, H, W | channel c (32 blocks) | 2048 | N=8 **strided** segments of 256 floats, stride C·H·W |
| InstanceNorm | H, W | (n, c) (256 blocks) | 256 | 1 contiguous plane |
| LayerNorm | C, H, W | sample n (8 blocks) | 8192 | 1 contiguous chunk |
| GroupNorm (G=8) | C/G, H, W | (n, g) (64 blocks) | 1024 | 1 contiguous chunk |
| RMSNorm | C, H, W | sample n | 8192 | like LayerNorm, no mean subtraction: `x / sqrt(mean(x²)+eps)` |

Address of `x[n][c][h][w]` = `((n·C + c)·H + h)·W + w`. Channel `c` of a sample is a contiguous 1 KB
plane, so InstanceNorm/LayerNorm/GroupNorm read contiguous memory while BatchNorm jumps by
`C·H·W` floats (32 KB) between its N segments.

## Kernel (one kernel for all five)
1. Each thread walks the block's elements (`i += blockDim.x`, coalesced inside each segment) and
   accumulates `sum` and `sumsq` in registers (HBM → registers).
2. `block_sum2`: warp shuffle butterfly (`__shfl_xor_sync`) → one `float2` per warp in shared
   memory → warp 0 reduces the 8 partials → broadcast through shared memory.
3. `mean = sum/n`, `var = sumsq/n − mean²`, `inv = rsqrt(var + eps)`.
4. Second sweep: `y = (x − mean)·inv·gamma[c] + beta[c]` (the re-read mostly hits L1/L2).

For simplicity every norm uses a per-channel affine (`gamma[c]`, `beta[c]`); PyTorch's LayerNorm
over (C,H,W) would use an elementwise affine of shape C×H×W, which changes nothing about the reduction.
Production kernels use Welford's algorithm (or a two-pass mean/var) to avoid cancellation in
`sumsq/n − mean²`; with these well-scaled inputs sum/sumsq passes the 2e-3 check.

## Build / run
```
nvcc -O2 -std=c++17 -arch=native -o norms norms.cu && ./norms
```

## Expected output (RTX 4070 Laptop, CUDA 13.0)
```
NCHW tensor N=8 C=32 H=16 W=16 (65536 floats, 256 KB)
BatchNorm    (per c over N,H,W)    blocks= 32 elems/block= 2048   0.0056 ms   139.3 GB/s  PASS (max abs err 4.3e-05)
InstanceNorm (per n,c over H,W)    blocks=256 elems/block=  256   0.0051 ms   153.9 GB/s  PASS (max abs err 7.4e-05)
LayerNorm    (per n over C,H,W)    blocks=  8 elems/block= 8192   0.0155 ms    50.9 GB/s  PASS (max abs err 2.1e-06)
GroupNorm G=8 (per n,g)            blocks= 64 elems/block= 1024   0.0046 ms   172.2 GB/s  PASS (max abs err 5.5e-05)
RMSNorm      (per n over C,H,W)    blocks=  8 elems/block= 8192   0.0154 ms    51.0 GB/s  PASS (max abs err 2.9e-07)
ALL PASS
```
GB/s counts 3 × 256 KB (read, re-read, write); the whole tensor fits in L2, so this is really a
launch/parallelism test. LayerNorm/RMSNorm launch only N=8 blocks for 36 SMs, so they are ~3× slower:
with small batches a LayerNorm kernel should split a sample across several blocks or use one warp per row.
