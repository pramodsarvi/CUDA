# 024 - FlashAttention 1, 2 (and 3, explained)

Attention for one head: `O = softmax(Q K^T / sqrt(d)) V`, with Q, K, V, O each `N x d`.
This example runs 8 heads, N = 1024, d = 64, in fp32, and checks every variant against a double-precision CPU reference.

## Variants
| variant | loop order | what lives in HBM | kernels |
|---|---|---|---|
| naive | three separate passes | Q,K,V,O **plus S and P (N x N, 4 MB/head)** | `qk_naive` (16x16 tiled), `softmax_rows`, `pv_naive` |
| FA1 style | outer: K/V blocks (host loop, 32 launches), inner: Q blocks | Q,K,V,O plus running `m`, `l`. O, m and l are **read and written back every outer step** | `fa1_step` |
| FA2 style | outer: Q blocks (one thread block each, in parallel), inner: K/V tiles | Q,K,V,O only. O, m and l stay in **registers**, and O is written once | `fa2` |

FA2 uses `Br = 64` query rows per block (one thread per row) and `Bc = 32` keys per tile.
Per tile it computes an S row `s[32]` in registers, updates the running max `m`, rescales `o` once by `exp(m_old - m_new)`, and accumulates `p * V`.
It divides by `l` only at the end. That deferred normalisation is FA2's change to FA1's per-step division.

## Data movement
- **HBM -> shared**: `Ks[32][64]` and `Vs[32][64]` (16 KB per block), loaded cooperatively and coalesced, then synced with `__syncthreads()`.
- **shared -> registers**: every thread reads the same `Ks[j][c]` at the same time, so shared memory serves it as a broadcast with no bank conflicts.
- **registers**: `q[64]`, `o[64]`, `s[32]`, `m`, `l`. ptxas reports 128 registers and no spills.
- **registers -> HBM**: O, written once (FA2), or every outer step (FA1).

## FlashAttention-3
FA3 needs Hopper (sm_90). It uses TMA async copies, WGMMA warpgroup MMAs, warp specialisation (a producer warp issues TMA loads and consumer warpgroups do the GEMMs), ping-pong scheduling between two consumer warpgroups, intra-warpgroup overlap of softmax with the next GEMM, and FP8 with incoherent processing (a random Hadamard rotation of Q and K).
The RTX 4070 Laptop is sm_89 (Ada), which has neither TMA nor `wgmma`, so this example **does not run FA3**. `index.html` explains it with a timeline diagram.

## Build / run
```
nvcc -O2 -std=c++17 -arch=native -o flash_attention flash_attention.cu
./flash_attention
```

## Expected output (RTX 4070 Laptop, CUDA 13.0)
```
Attention: BH=8 heads, N=1024, d=64, fp32. Br=64, Bc=32
PASS naive  max|gpu-cpu| = 1.15e-07
  naive     2.937 ms    731.1 GFLOP/s  ~  243.3 MB HBM traffic    82.8 GB/s
PASS FA1    max|gpu-cpu| = 3.35e-08
  FA1       3.015 ms    712.2 GFLOP/s  ~  272.6 MB HBM traffic    90.4 GB/s
PASS FA2    max|gpu-cpu| = 1.86e-07
  FA2       0.528 ms   4064.0 GFLOP/s  ~   71.3 MB HBM traffic   134.9 GB/s
FlashAttention-3 needs sm_90 (TMA + WGMMA + FP8); this GPU is not Hopper, so it is explained, not run.
ALL PASS
```
The HBM traffic column comes from a model of compulsory traffic, not a measurement.
FA2 is about 5.6x faster than naive. FA1 is no faster than naive at this size: its 32 launches and its O round trips cost about as much as materialising S.
