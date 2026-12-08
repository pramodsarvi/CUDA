# 019 — 1D Convolution: Naive vs Tiled

`out[i] = Σ_{k=-R..R} M[k+R] · in[i+k]` (zero padding), here with R = 8 (17 taps), n = 16 M floats, 256 threads per block.

| Variant | Inputs come from | Mask from | Global load instructions / output |
|---|---|---|---|
| naive | global, 2R+1 per thread | global | 17 |
| naive + `__constant__` | global, 2R+1 per thread | constant cache (broadcast) | 17 |
| tiled + halo | shared `tile[B+2R]`, loaded once incl. left/right halo, `__syncthreads()` | constant | (B+2R)/B = 1.06 |
| tiled, halo via L1/L2 | shared `tile[B]` for the interior; halo read from global (cache hits) | constant | ~1.3 |

## How data moves
- naive: HBM → L2 → L1 → registers, 17 loads per thread; neighbouring threads re-request the same lines and the caches catch them.
- tiled: HBM → shared (each element once, plus R halo elements on each side) → registers (17 shared reads per thread).
- L1-halo: HBM → shared for the interior only; the 2R edge threads read the halo straight from global, which another block has usually just pulled into L2.

## Build / run
```
nvcc -O2 -std=c++17 -arch=native -o conv1d conv1d.cu
./conv1d
```

## Expected output (RTX 4070 Laptop, CUDA 13.0)
```
N = 16777216 floats, R = 8 (17 taps), block = 256, grid = 65536
naive (global mask)      0.673 ms    199.5 GB/s    847.9 GFLOP/s
PASS naive (global mask)    (max abs err 1.91e-06)
naive + __constant__     0.661 ms    203.1 GB/s    863.1 GFLOP/s
PASS naive + __constant__   (max abs err 1.91e-06)
tiled + smem halo        0.659 ms    203.6 GB/s    865.3 GFLOP/s
PASS tiled + smem halo      (max abs err 1.91e-06)
tiled, halo via L1/L2    0.645 ms    207.9 GB/s    883.7 GFLOP/s
PASS tiled, halo via L1/L2  (max abs err 1.91e-06)
global loads issued per output: naive 17, tiled 1.062
ALL PASS
```
All four run at DRAM bandwidth: at R = 8 the kernel is memory-bound and the L1/L2 caches already capture the naive version's reuse. Tiling matters more for large R or 2D/3D stencils.
