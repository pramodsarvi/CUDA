# CUDA Learning Roadmap

Each step adds exactly ONE new idea to the previous one.

| # | Folder | New concept | Status |
|---|--------|-------------|--------|
| 001 | 001-Vector-Addition | threads, blocks, `cudaMalloc`/`cudaMemcpy` | done |
| 002 | 002-Matrix-Addition | 2D indexing | done |
| 003 | 003-Matrix-Vector-Multiplication | one thread = one row | done |
| 004 | 004-Reduction-Sum | `__shared__` memory, `__syncthreads()`, `atomicAdd` | **new** |
| 005 | 005-Tiled-Matrix-Multiply | shared-memory tiles for data reuse | **new** |
| 006 | 006-Timing-With-Events | `cudaEvent` timing, GFLOP/s, naive vs tiled | **new** |
| 007 | 007-Streams | pinned memory, `cudaMemcpyAsync`, copy/compute overlap | **new** |
| 008 | 008-Histogram | atomics, contention, shared-memory privatization | **new** |
| 009 | 009-Prefix-Scan | parallel scan, multi-block pattern | **new** |
| 010 | 010-Convolution-1D | `__constant__` memory, halo cells | **new** |
| 011 | 011-Unified-Memory | `cudaMallocManaged`, implicit migration | **new** |
| 012 | 012-Warp-Shuffle | warps, `__shfl_down_sync` | **new** |
| 013 | 013-Blur-2D | 2D tile + halo | **new** |
| 014 | 014-Matrix-Transpose | coalescing, shared-memory bank conflicts | **new** |
| 015 | 015-Bitonic-Sort | sorting networks | **new** |
| 016 | 016-Stream-Compaction | flag → scan → scatter | **new** |
| 017 | 017-Game-of-Life | 2D stencil, double buffering | **new** |

Every example: CPU reference, GPU result, and a check that they match.

## Next: curriculum/

The zero-to-hero course for kernel optimisation, NVIDIA libraries/GEMM and inference engineering continues in [curriculum/](curriculum/README.md) (modules 20-40).
