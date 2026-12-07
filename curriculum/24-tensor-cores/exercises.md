# Module 24 exercises
All code UNTESTED by the author; expected outcomes are reasoned, not measured.

## Warm-up
**E1 - Count FMAs.** For m16n8k16 compute FMAs and FLOPs per instruction. Then how many instructions are needed for M=N=K=256 (assume 16x8x16 tiles, no waste)?
*Expected:* 2048 FMAs, 4096 FLOPs; (256/16)*(256/8)*(256/16)=16*32*16=8192 instructions. *Hint:* tile counts along each dimension multiply.

**E2 - Run the format explorer.** Run `code/precision_explorer.py`. Which values become inf/0 in FP16 but not BF16? Add 65520 and 65504 to the list and explain the difference.
*Expected:* 70000 -> inf, 1e-8 -> 0 in FP16. 65504 is FP16 max; 65520 rounds up to inf. *Hint:* FP16 max = 65504.

**E3 - Query your GPU.** Build `query_tensorcore.cu`; which lessons' code can your GPU run? 

## Core
**E4 - WMMA correctness.** Run `wmma_basic.cu`. Then change inputs to random values in [-1,1] (FP16) and replace error check with relative tolerance. What tolerance is reasonable and why?
*Expected:* products of FP16 inputs are exact in FP32; error is only FP32 summation order, ~1e-6 relative for K=16. *Hint:* compute reference from the *rounded* FP16 inputs, not the original floats.

**E5 - Baseline GEMM sweep.** Run `wmma_gemm.cu` for sizes 256, 512, 1024, 2048, 4096. Plot TFLOP/s vs size. Compare with your GPU's datasheet peak.
*Expected:* rises then plateaus far below peak (baseline has no data reuse). *Hint:* use `cudaEvent` timing already included; run each size twice to discard warm-up.

**E6 - Verify the fragment layout.** Modify `mma_ptx.cu` to print, from lane 5, the (row,col) of each A element it holds, via the formulas. Then use distinctive values (A[i]=i) and check the packed registers on the host.
*Expected:* lane 5 -> g=1,t=1: A elements (1,2),(1,3),(9,2),(9,3),(1,10),(1,11),(9,10),(9,11). *Hint:* print `__half2float` of each packed half with `printf` from the kernel.

**E7 - Bank-conflict analysis on paper.** For a shared tile of 16 rows x 16 halves, determine which lanes' 16-byte `ldmatrix` rows conflict, then with row padding of 8 halves. Predict conflict-free or not.
*Expected:* unpadded (32 B stride): rows i and i+4 share banks -> 2-way conflict. Padded to 48 B stride: row start banks 0,12,24,4,16,28,8,20, each spanning 4 banks, all disjoint -> conflict-free. *Hint:* bank = (byte_addr/4)%32; a 16B access spans 4 banks; each ldmatrix 8x8 phase reads 8 rows x 16B = 128B = ideally all 32 banks once.

## Stretch
**E8 - Shared-memory WMMA GEMM.** Extend `wmma_gemm.cu`: block of 4 warps computes a 32x32 tile (each warp one 16x16 sub-tile), staging 32x16 of A and 16x32 of B in `__shared__` per K-step with `__syncthreads()`. Verify against the baseline, then measure.
*Expected:* correct results; typically faster than baseline (fewer global loads) - measure, don't assume. *Hint:* pad shared rows (e.g. +8 halves) and keep `ldm` a multiple of 8.

**E9 - Use ldmatrix in a real mma loop.** Combine `ldmatrix_demo.cu` and `mma_ptx.cu`: stage A 16x16 and B in shared memory, use `ldmatrix.x4` for A and `ldmatrix.x2.trans` for B (check the PTX ISA for exact `.trans` semantics), call mma, verify.
*Expected:* identical result to `mma_ptx.cu`. *Hint:* If B is [k][n] row-major in smem, `.trans` delivers it in the fragment order that `.col` expects; test on paper with small matrices first.

**E10 - Precision study.** Extend `precision_explorer.py`: compute C=A*B (256x256 Gaussian) with inputs rounded to FP16/BF16/TF32/E4M3, FP32 accumulate; report relative Frobenius error vs FP64. Rank the formats.
*Expected ordering (by input precision):* TF32 ~ FP16 < BF16 < E4M3 in error. *Hint:* `np.linalg.norm(C-ref)/np.linalg.norm(ref)`.

---
## Self-check quiz
1. How many FMAs does one m16n8k16 MMA perform? 
2. Why accumulate in FP32 when inputs are FP16?
3. What does BF16 trade vs FP16?
4. In WMMA, can you tell which thread holds element (3,4) of a fragment?
5. Which instruction moves 8x8 b16 matrices from shared memory into MMA-layout registers?
6. Who issues a wgmma, and where does it read B from?
7. Where do Blackwell tcgen05 accumulators live?
8. What flag/arch is needed to compile wgmma?
9. Why can headline TFLOP/s be misleading for dense GEMM?
10. What problem do block scale factors solve for FP4/INT8?

### Answers
1. 16*8*16 = 2048.
2. FP16 accumulation loses small addends once the sum is large; FP32 accumulation keeps error near input-rounding level.
3. BF16 keeps FP32's exponent range (8 bits) but only 7 mantissa bits (less precision); FP16 has 5 exponent bits, 10 mantissa.
4. No - fragments are opaque in WMMA; use mma.sync PTX if you need the mapping.
5. `ldmatrix` (e.g. `.m8n8.x4.shared.b16`).
6. A warp group (4 warps); B comes from shared memory (A from registers or shared memory).
7. In Tensor Memory (TMEM), not the register file.
8. `sm_90a` (Hopper architecture-specific target).
9. Headline numbers may include 2:4 structured sparsity (2x) or lower precision; dense BF16/FP16 is lower, and real kernels reach only a fraction.
10. They preserve dynamic range: each small block of values gets its own scale so few bits suffice.
