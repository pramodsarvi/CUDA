# Exercises - Module 25 (cuBLAS / cuBLASLt)

All code is untested in the authoring environment; "expected outcome" is reasoning, not measurement. Use `code/common.h` helpers.

## Warm-up

**E1. Spot the transpose (code/01).** Remove the operand swap in `cublasSgemm` (call it with A first, m=M, n=N). Predict, then observe, what goes wrong.
*Expected:* wrong values or `INVALID_VALUE`, because lda/ldb no longer describe the column-major reading of your buffers. *Hint:* write what each buffer looks like read column-major.

**E2. TFLOP/s calculator.** Given a GEMM M=8192, N=4096, K=1024 that takes 1.2 ms, compute TFLOP/s by hand, then check with `tflops()`.
*Expected:* 2*8192*4096*1024 = 6.87e10 FLOP; /1.2e-3 s = 57.3 TFLOP/s. *Hint:* don't forget the factor 2.

**E3. Leading dimension.** A 100x50 column-major matrix sits inside a 128-row allocation. What are rows, cols, ld? Write the index of element (i,j).
*Expected:* rows=100, cols=50, ld=128, index i + j*128 (the 28 padding rows per column are never touched).

## Core

**E4. Precision shoot-out (code/02).** Add INT8 (`CUDA_R_8I` inputs, `CUBLAS_COMPUTE_32I`, int32 output) or add error stats for FP16/BF16 against FP32. Report TFLOP/s and mean relative error in a table.
*Expected:* time ordering FP32 > TF32 > FP16/BF16 (slowest to fastest) on a tensor-core GPU; BF16 error > FP16 error. *Hint:* INT8 has alignment/layout requirements and needs int alpha/beta - read the GemmEx docs; skip if it fights you.

**E5. Batched vs loop crossover (code/03).** Sweep matrix size T from 16 to 1024 with total FLOPs held roughly constant (adjust BH). Plot speedup of batched over loop.
*Expected:* big speedup for tiny matrices, converging to ~1x for large ones. *Hint:* print both times per config; use a CSV.

**E6. Fusion savings (code/04).** Vary K in {64, 256, 1024, 4096} with M=N=4096. Record fused vs unfused time.
*Expected:* fusion speedup larger for small K (GEMM cheap, epilogue traffic constant). Predict the traffic saved first: 2*M*N*2 bytes.

**E7. Heuristic vs autotune (code/06).** Extend to time top-8 candidates for 5 odd shapes (e.g. n=1000 requires you to adapt padding; or use Lt only with rectangular shapes). Count how often candidate #0 is not the fastest, and by how much.
*Expected:* usually #0 is near the best; occasionally another wins by a few percent. *Hint:* cache winners in a `std::map<tuple<m,n,k>, algo>`.

## Stretch

**E8. Beat the gap (open-ended).** Improve your tiled kernel in code/06 (register tiling 4x4 per thread, `float4` loads). Report % of cuBLAS FP32 before and after. Don't expect to match it.
*Expected:* a meaningful gain over the 32x32 shared-memory kernel; cuBLAS still ahead. Keep your correctness check.

**E9. FP8 error study (code/05; needs sm_89+).** Sweep the scale `sq` over {1, 16, 224, 1000} and plot error vs scale.
*Expected:* FP8 is floating point, so relative error is roughly flat across a wide middle range of scales (do not expect a sharp optimum). Very small scales push many values into E4M3 subnormals/underflow (error rises); since |x|<=1, any scale above 448 saturates (clamps) and error spikes (sq=1000 here). Pick the scale so max|x|*s is just under 448. If heuristic returns 0, find which rule you broke.

**E10. Decode roofline (paper exercise + code).** For a 4096x4096 weight, batch sizes 1,2,4,...,256: compute the memory-bound time and the compute-bound time with *your own GPU's datasheet* bandwidth/peak, predict the crossover batch, then measure with `cublasGemmEx` BF16 and compare.
*Expected:* flat time at small batch (memory-bound) rising linearly past the crossover. The measured crossover may differ from prediction (efficiency <100%); explain why.

---

## Self-check quiz (answers at the bottom)

1. Is cuBLAS row-major or column-major by default?
2. For row-major C = A*B, which operand do you pass first to cublasSgemm, and what do m and n become?
3. What does `ld` mean and what is its minimum value for an un-transposed matrix?
4. FLOPs of an MxK by KxN GEMM?
5. Why accumulate FP16/BF16 products in FP32?
6. When is a strided-batched GEMM better than a loop of GEMMs?
7. What does stride mean in `cublasSgemmStridedBatched` - bytes or elements?
8. Name two things cuBLASLt exposes that `cublasGemmEx` does not.
9. What does it mean if `cublasLtMatmulAlgoGetHeuristic` returns 0 results?
10. Why does fusing a bias/ReLU epilogue help?
11. What does the workspace do and who allocates it?
12. Why do FP8 matmuls need scale factors?
13. Why is decode (batch 1) GEMM usually memory-bound?
14. What is wave quantisation?
15. Name two benchmarking mistakes that make a kernel look faster than it is.

## Answers

1. Column-major.
2. B first, then A; m=N (columns of C), n=M (rows of C), k=K.
3. Elements between the starts of consecutive columns; at least the number of rows (as stored).
4. 2*M*N*K.
5. Rounding error accumulates over K terms; low-precision accumulators lose accuracy or overflow (FP16 max 65504).
6. Many small/medium matrices: one launch, better SM fill; for few huge matrices they are about equal.
7. Elements.
8. Any two of: fused epilogues, FP8 with scale pointers, explicit algorithm/heuristic lists, workspace control, layout orders.
9. No supported algorithm for that combination of types/layout/epilogue/alignment/workspace limit on this GPU.
10. Avoids writing and re-reading the output through HBM and a kernel launch.
11. Scratch device memory for algorithms (e.g. split-K partials); the caller allocates and passes pointer + size.
12. FP8 has a tiny dynamic range (E4M3 max ~448), so tensors are scaled into range and the result rescaled.
13. Few FLOPs per byte of weights read; time is bounded by bandwidth reading the weight matrix.
14. Tile count slightly exceeding a whole number of waves leaves a final wave mostly empty, wasting capacity.
15. E.g. no warm-up; no synchronisation before stopping the timer; comparing different precisions; not verifying correctness.
