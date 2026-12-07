# Exercises — Module 23 (GEMM Ladder)

All code is UNTESTED as shipped; expect to debug. "Expected outcome" describes what reasoning predicts, not a measured number.

## Warm-up

**E1. FLOPs and bytes by hand.** For M=N=K=2048 and FP32, compute FLOPs, minimum bytes, AI. Then for M=1, N=K=4096 (a GEMV, like LLM decode) in FP16.
*Expected:* 2·2048³ = 17.2 GFLOP; 12·2048² = 50.3 MB; AI ≈ 341. GEMV: 2·4096² = 33.6 MFLOP over ≈ 2·4096² = 33.6 MB → AI ≈ 1.
*Hint:* the weight matrix dominates GEMV bytes.

**E2. Row-major vs column-major.** Show on paper (2×3 times 3×2 example) that `cublasSgemm(N,N, n,m,k, B,ldb=n, A,lda=k, C,ldc=n)` produces row-major A·B. Then predict what happens if you forget to swap A and B.
*Expected:* swapped call yields C row-major; unswapped gives garbage / wrong shape.
*Hint:* a row-major M×K buffer is a column-major K×M matrix (the transpose).

**E3. Build and run the ladder.** Build `code/gemm_bench.cu`, run sizes 512, 1024, 2048, 4096. Record the table.
*Expected:* error column ~1e-6..1e-4; throughput roughly increasing down the table; cuBLAS highest. Gaps shrink or grow with size — explain why small sizes look worse (launch overhead, too few blocks to fill the GPU).
*Hint:* if step 7 fails to compile, use `-DNO_STEP7` and your real `-arch`.

## Core

**E4. Break coalescing.** In `sgemm_coalesced`, change the mapping so threadIdx.x indexes rows (i.e. recreate the naive kernel by editing the index lines yourself), and confirm Step 1 vs 2 gap. Use `ncu` to compare "sectors per request" (find the exact metric name in the Nsight Compute docs).
*Expected:* same results, much lower throughput for the strided version.

**E5. Roofline plot.** Run `python3 code/roofline.py` with your GPU's real FP32 peak and bandwidth. Then plot your measured GFLOP/s for each step against the AI of its scheme. Which steps sit under the memory slope and which under the compute roof?
*Expected:* steps 1–2 under the memory slope; later steps approach the flat roof, never exceeding it. If any point is above the roof, your peak/bandwidth numbers or FLOP count are wrong.

**E6. Alignment bug.** In Step 6, offset B's base pointer by 1 float (`dB+1`) and run. Predict, then observe.
*Expected:* a misaligned-address error from CUDA (reported by `cudaGetLastError` or compute-sanitizer: run `compute-sanitizer ./gemm_bench`). Explain why float4 needs 16-byte alignment.

**E7. Edge handling.** Make Step 3 work when M, N, K are not multiples of 32 (bounds checks and zero-fill when loading tiles). Test with 1000×1000×1000 against cuBLAS.
*Expected:* error stays ~1e-5; speed slightly lower.
*Hint:* load `0.f` for out-of-range elements; guard only the final store.

## Stretch

**E8. Tune the tile.** Make BM, BN, BK, TM, TN command-line-selectable via templates and a small sweep (e.g. TM,TN ∈ {4,8}, BK ∈ {8,16}). Report the best on your GPU and check `-Xptxas -v` register counts and spills for each.
*Expected:* an interior optimum; large tiles raise AI but cost registers/occupancy; spills hurt.

**E9. Fix Step 7's A reads.** Step 7 keeps A untransposed. Add a transposed layout (e.g. stage via registers for A only, or use a padded As to avoid conflicts) and measure. Also try 3 stages instead of 2.
*Expected:* possibly small gain; the lesson is that measurement decides. Count bank conflicts with Nsight Compute.

**E10. Tensor Core GEMM.** Starting from `wmma_gemm.cu`: have a block of 4 warps compute a 32×32 tile with the A/B tiles staged in shared memory (Step 3 structure), then compare with `cublas_gemm.cu`'s FP16 result.
*Expected:* big speed-up over `wmma_naive`; still well below cuBLAS. Note which parts of the ladder you needed to re-apply.

## Self-check quiz

1. How many FLOPs is a 1000×2000 by 2000×500 GEMM?
2. Why does swapping `threadIdx.x` from rows to columns speed up Step 1?
3. In Step 3, why are there two `__syncthreads()` per slab?
4. For T×T block tiles, what is the AI of global traffic?
5. How many shared loads per FMA for an 8×8 thread tile?
6. Why is low occupancy acceptable in Step 5?
7. What does `__pipeline_wait_prior(1)` mean?
8. Why is LLM decode usually memory-bound?
9. Why does cuBLAS expect the swapped-operand trick for row-major data?
10. Name two reasons a hand-written kernel may be slower than cuBLAS at an odd size.

## Answers

1. 2·1000·500·2000 = 2×10⁹ FLOPs (2 GFLOP).
2. Consecutive lanes then access consecutive addresses (B and C), so a warp load coalesces into ~1 line instead of up to 32; A becomes a broadcast.
3. First: make all loads visible before any reads. Second: ensure all reads finish before the next slab overwrites the tile.
4. T/4 FLOP/B (for BM=BN=T, FP32): 2/(4·(2/T)).
5. (8+8)/64 = 0.25.
6. GEMM performance comes from ILP and register reuse: many independent FMAs per thread hide latency without needing many warps; the register cost of big tiles reduces occupancy.
7. Wait until at most 1 most-recently committed cp.async group is still pending, i.e. all older groups have completed.
8. Each weight is used once per token at batch 1: ~1 FLOP/B, far below the ridge point, so bandwidth sets speed.
9. cuBLAS is column-major; a row-major matrix is the transpose, and (AB)ᵀ = BᵀAᵀ, so passing B then A gives row-major C.
10. Any two of: no edge/tail handling or poor tile choice for the shape; fewer blocks than SMs (wave quantisation); cuBLAS heuristics pick shape-specific kernels (split-K, different tiles); no Tensor Cores.
