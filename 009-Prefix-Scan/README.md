# 009 – Prefix scan (running total)

Input `[3 1 4 1 5]` → inclusive scan `[3 4 8 9 14]`. Looks sequential, but can be parallel.

## Inside one block (Hillis-Steele)
```
start   : 1  2  3  4  5  6  7  8
offset 1: 1  3  5  7  9 11 13 15     each adds the value 1 to its left
offset 2: 1  3  6 10 14 18 22 26     adds the value 2 to its left
offset 4: 1  3  6 10 15 21 28 36     adds the value 4 to its left   <- done
```
log2(N) steps instead of N. Each step needs a read phase and a write phase
separated by `__syncthreads()`, otherwise a thread may read a value that was already updated.

## Many blocks: three steps
```
blocks:    [ B0 ][ B1 ][ B2 ][ B3 ]
1. scan each block, record totals:       t0   t1   t2   t3
2. scan the totals (CPU, tiny):          t0  t0+t1  t0+t1+t2 ...
3. add previous total to each block:      +0  +T0   +T1    +T2
```

Scan is a building block for stream compaction, sorting, and allocation.

Run: `nvcc scan.cu -o scan && ./scan`
