# 012 – Warp shuffles: a faster reduction

Threads run in groups of **32 called warps**, executing in lock-step.
Threads in a warp can swap register values directly, with **no shared memory and no `__syncthreads()`**.

## `__shfl_down_sync(mask, v, offset)`
Each lane receives the value `v` of the lane `offset` places above it.

```
lane:     0  1  2  3  ... 16 17 ... 31
start:    a0 a1 a2 a3     a16 ...
offset16: a0+a16  a1+a17  ... (lanes 0-15 now hold pair sums)
offset 8:  4 values per lane 0-7 ...
offset 4, 2, 1  ->  lane 0 holds the sum of all 32
```
5 steps (log2 32), all inside registers.

## Block-level plan
```
256 threads = 8 warps
1) each warp reduces itself        (shuffles)
2) lane 0 of each warp -> shared warpSums[8]
3) __syncthreads()
4) warp 0 reduces the 8 values     (shuffles)
5) thread 0 atomicAdd to global
```
Compared with 004, this uses 32 floats of shared memory instead of 256 and far fewer barriers.

`0xffffffff` is the mask of participating lanes (all 32). Every lane named in the mask must reach the call.

Run: `nvcc shuffle.cu -o shuffle && ./shuffle`
