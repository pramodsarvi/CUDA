# 021 – Online softmax: 3-pass vs 2-pass vs 1-pass

`softmax(x)_j = exp(x_j - m) / Σ_k exp(x_k - m)` with `m = max(x)` (subtracting the max keeps `exp` from overflowing).

## The three variants
| Variant | Kernels | HBM traffic per element | Idea |
|---|---|---|---|
| A 3-pass safe softmax | `k_rowmax`, `k_rowsum`, `k_normalise` | 3 reads + 1 write | max pass, sum pass, normalise pass |
| B 2-pass online softmax | `k_online_stats`, `k_normalise` | 2 reads + 1 write | running max `m` and running sum `d` in one sweep |
| C 1-pass block per row | `k_fused` | 1 read + 1 write | row held in registers, `(m,d)` merged with warp shuffles |

### The online update
Reading `x` one element at a time:
```
m_new = max(m_old, x)
d     = d * exp(m_old - m_new) + exp(x - m_new)     // rescale the old sum to the new max
```
Two partial results `(m_a,d_a)` and `(m_b,d_b)` merge the same way:
```
m = max(m_a, m_b);   d = d_a*exp(m_a-m) + d_b*exp(m_b-m)
```
The merge is associative, so lanes can each process a slice and combine with `__shfl_xor_sync`
(5 butterfly steps for 32 lanes), then warps combine through shared memory. This is the same
trick FlashAttention uses (example 024).

## How data moves
- A/B: one warp per row; each pass streams the row HBM → registers (4 KB row, coalesced 128 B per warp load).
  The row max / sum are written to tiny `mx[]`/`den[]` arrays between kernels.
- C: one block of 256 threads per 1024-wide row; each thread loads one `float4` (HBM → registers),
  partial `(m,d)` → warp shuffle → `__shared__ MD part[8]` → warp 0 merges → broadcast, then writes `y`.
  The data is read once.

The tensor is 16384 × 1024 floats = 67 MB, larger than the 32 MB L2 on the test GPU, so every
pass really goes back to DRAM.

## Build / run
```
nvcc -O2 -std=c++17 -arch=native -o online_softmax online_softmax.cu && ./online_softmax
```

## Expected output (RTX 4070 Laptop, CUDA 13.0)
```
softmax over 16384 rows x 1024 cols (67 MB of logits)
A 3-pass safe softmax        3 HBM read pass(es) + 1 write    1.288 ms    208.5 GB/s effective
PASS A 3-pass safe softmax        max rel err 9.19e-07
B 2-pass online softmax      2 HBM read pass(es) + 1 write    0.978 ms    205.8 GB/s effective
PASS B 2-pass online softmax      max rel err 9.42e-07
C 1-pass block/row shuffle   1 HBM read pass(es) + 1 write    0.670 ms    200.4 GB/s effective
PASS C 1-pass block/row shuffle   max rel err 9.81e-07
ALL PASS
```
All three run near the ~200 GB/s this laptop GPU sustains, so time scales with the number of passes:
4 : 3 : 2 → 1.29 : 0.98 : 0.67 ms.
