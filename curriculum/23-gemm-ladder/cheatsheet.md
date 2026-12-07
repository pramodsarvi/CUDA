# Cheatsheet — GEMM Ladder

**GEMM:** C = αAB + βC, A M×K, B K×N, C M×N. FLOPs = 2MNK. Min bytes = s·(MK+KN+MN), s = bytes/element. All kernels here: row-major.

**Roofline:** attainable = min(peak FLOP/s, AI × BW); ridge = peak/BW. Block-tile AI (FP32) = BM·BN / (2(BM+BN)) → T/4 for square T. Naive AI = 0.25. LLM decode (GEMV) AI ≈ 1 (FP16) → memory-bound; prefill → GEMM, compute-bound.

| Step | Idea | Fixes | Key number |
|---|---|---|---|
| 1 naive | 1 thread = 1 C elem | – | AI 0.25, uncoalesced |
| 2 coalesce | lanes ↔ consecutive columns | wasted sectors | same math |
| 3 smem tile | stage tiles in shared mem | global traffic /32 | smem 2 loads/FMA |
| 4 1D reg block | thread owns 8 outputs | smem traffic | 1.125 loads/FMA |
| 5 2D reg block | 8×8 outer product | smem traffic | 0.25 loads/FMA |
| 6 vectorise | float4, transposed As | instruction count | 16B alignment |
| 7 double buffer | cp.async, 2 buffers | latency | sm_80+, 2 syncs |
| 8 warp tile | block→warp→thread tiles | bank conflicts, MMA mapping | 64×32 per warp |

**Hardware facts:** warp = 32 lanes lockstep. Coalesced warp load = 128 B line. Shared mem: 32 banks × 4 B; same bank/different address = conflict, same address = broadcast. `__syncthreads()` = block barrier. Registers spill to local memory if >255/thread or limited by `__launch_bounds__`.

**cuBLAS row-major trick:** `cublasSgemm(h,N,N, N_,M_,K_, &a, B,N_, A,K_, &b, C,N_)`. Typed GEMMs: `cublasGemmEx` with `CUBLAS_COMPUTE_32F[_FAST_TF32]` (verify in docs).

**cp.async (CUDA C++):** `__pipeline_memcpy_async(dst,src,bytes)`, `__pipeline_commit()`, `__pipeline_wait_prior(n)`; header `cuda_pipeline.h`.

**Tools:** `nvcc -O3 -arch=sm_XX -lineinfo -Xptxas -v`; `ncu --set full -o prof ./a.out`; `compute-sanitizer ./a.out`.

**Benchmark rules:** warm up; many iters; CUDA events; check correctness vs cuBLAS (rel. err ~1e-5 typical in FP32); multiple sizes; beware clock throttling.

**Mindset:** every step = more reuse per byte loaded. Measure after every change; profile to see which wall (DRAM, smem, issue, latency) you hit.
