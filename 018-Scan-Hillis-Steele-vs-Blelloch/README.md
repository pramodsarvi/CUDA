# 018 — Scan: Hillis-Steele vs Blelloch

A prefix sum (scan) turns `x` into running totals. Two classic block-level algorithms:

| Variant | Result | Work | Depth | Shared memory / block |
|---|---|---|---|---|
| Hillis-Steele | inclusive | ~n·log n adds | log n | `buf[2][1024]` (double-buffered, 8 KB) |
| Blelloch (up-sweep / down-sweep) | exclusive | 2(n−1) adds | 2·log n | `t[1024 + 32]` (4,224 B with padding) |
| Blelloch + `CONFLICT_FREE_OFFSET` | exclusive | 2(n−1) adds | 2·log n | same, index `i` stored at `i + (i >> 5)` |

**Double buffering** (Hillis-Steele): each level reads the old buffer and writes the new one, so a thread never reads a slot another thread has already overwritten.
**Padding** (Blelloch): at tree offsets ≥ 32 the lanes of a warp hit indices that are all ≡ 31 mod 32, so they hit the same bank; one pad word every 32 entries moves them onto different banks.

**Multi-block** (any n): (1) each block scans its tile and writes its total to `sums[block]`; (2) `sums[]` is scanned with the same kernel, recursively; (3) `addOffsets` adds `scanned_sums[block]` to every element of the block. Hillis-Steele scans its tiles inclusively and uses the padded Blelloch scan for the block sums.

## How data moves
HBM `in[]` → shared tile (one coalesced load per element) → registers (`t[a]`, `t[b]`, `x`) for each tree level, with `__syncthreads()` between levels → HBM `out[]`. Block totals go to a small `sums[]` array in HBM.

## Build / run
```
nvcc -O2 -std=c++17 -arch=native -o scan scan.cu
./scan
```

## Expected output (RTX 4070 Laptop, CUDA 13.0)
```
in        :  3  1  7  0  4  1  6  3  2  5  1  4  0  2  3  1
inclusive :  3  4 11 11 15 16 22 25 27 32 33 37 37 39 42 43   (Hillis-Steele)
exclusive :  0  3  4 11 11 15 16 22 25 27 32 33 37 37 39 42   (Blelloch)

N = 16777216 ints (64 MB)
Hillis-Steele (inclusive)         1.758 ms     76.4 GB/s effective
PASS Hillis-Steele (inclusive)    (16777216 elements)
Blelloch no padding (excl)        1.540 ms     87.1 GB/s effective
PASS Blelloch no padding (excl)   (16777216 elements)
Blelloch + CONFLICT_FREE pad      1.381 ms     97.2 GB/s effective
PASS Blelloch + CONFLICT_FREE pad (16777216 elements)
ALL PASS
```
"Effective" GB/s counts the ideal 2·n·4 bytes; the multi-block passes move about twice that.
