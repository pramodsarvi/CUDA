# 026 - Convolution as GEMM: im2col vs implicit GEMM vs direct

conv2d in NCHW layout, 3x3 filters, stride 1, zero padding 1.
Sizes: N = 4, C = 64, 56x56 input, K = 128 filters.

```
y[n][k][oh][ow] = sum_{c,kh,kw} w[k][c][kh][kw] * x[n][c][oh+kh-1][ow+kw-1]
```

## Variants
- **direct** (`conv_direct`): one thread per output, looping over the 576 (c, kh, kw) taps, reading global memory directly (L1 catches the reuse).
- **im2col + GEMM**:
  - `im2col` writes `cols[C*KH*KW][N*OH*OW]` = [576 x 12544] floats = **28.9 MB**, which is **9.0x the 3.2 MB input**. Each input pixel appears in up to KH*KW = 9 columns.
  - `gemm_conv<false>` is a 16x16 shared-memory tiled GEMM computing `W[128 x 576] * cols[576 x 12544]`. Its result is stored straight into NCHW `y`.
- **implicit GEMM** (`gemm_conv<true>`): the same GEMM, but the B-tile loader computes `(c,kh,kw)` from the row r and `(n,oh,ow)` from the column p, then reads `x` directly. No matrix is materialised.

## Data movement
- im2col: x (HBM) -> register -> cols (HBM). This kernel uses no shared memory.
- GEMM: W tile and cols tile (HBM) -> `As`/`Bs` in shared memory -> registers (`acc`) -> y (HBM).
- implicit: W tile and x pixels (HBM, through L1) -> `As`/`Bs` -> registers -> y.

## Build / run
```
nvcc -O2 -std=c++17 -arch=native -o im2col_conv im2col_conv.cu
./im2col_conv
```

## Expected output (RTX 4070 Laptop, CUDA 13.0)
```
conv2d N=4 C=64 56x56 -> K=128, 3x3, pad 1.  GEMM: [128 x 576] x [576 x 12544]
input 3.21 MB, im2col matrix 28.90 MB (9.0x blow-up)
PASS direct    max|gpu-cpu| = 4.05e-06
  direct      2.315 ms    798.9 GFLOP/s  ~   9.9 MB compulsory HBM     4.3 GB/s
  im2col kernel alone   0.132 ms  (218.6 GB/s writing 28.9 MB)
PASS im2col+GEMM max|gpu-cpu| = 4.05e-06
  im2col+GEMM   2.428 ms    761.7 GFLOP/s  ~  67.7 MB compulsory HBM    27.9 GB/s
PASS implicit  max|gpu-cpu| = 4.05e-06
  implicit    2.217 ms    834.3 GFLOP/s  ~   9.9 MB compulsory HBM     4.5 GB/s
ALL PASS
```
All three variants are held back by the simple one-output-per-thread 16x16 GEMM inner loop, so they run at similar speeds.
Implicit GEMM is fastest: it does the same arithmetic as im2col+GEMM without the 58 MB detour through HBM.
