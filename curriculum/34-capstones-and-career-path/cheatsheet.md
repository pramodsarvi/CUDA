# Cheatsheet - Capstones and Career Path (one page)

(Everything here is formulas or rules of thumb; no measured benchmarks. Code in this module is untested in the authoring environment.)

## Roofline
- time >= max(FLOPs / peak_FLOPs, bytes / peak_BW). Ridge = peak_FLOPs / peak_BW.
- AI < ridge -> memory-bound; > ridge -> compute-bound.
- Vector add AI = 1/12 (fp32). GEMM AI grows with size. Decode GEMV AI ~ 1 per fp16 weight.

## GEMM
- FLOPs = 2MNK. GFLOP/s = FLOPs / time / 1e9. % of cuBLAS = t_cublas / t_mine * 100.
- Reuse of a BMxBN tile = BM*BN/(BM+BN) FMAs per loaded value.
- Ladder: naive -> smem tiling -> register blocking -> float4 -> double buffer/cp.async -> warp tiles -> tensor cores.
- Row-major via column-major cuBLAS: swap A,B and (m,n): sgemm(N,N, n,m,k, B,n, A,k, C,n).
- Fair comparison: same shape/dtype/math mode (TF32!), warm-up, many iterations, report GPU.
- Tail effect: partial last wave of blocks idles SMs.

## Attention
- out = softmax(QK^T/sqrt(d))V. Fusion removes T x T HBM traffic.
- Online softmax: m_new=max(m,s); corr=exp(m-m_new); l=l*corr+exp(s-m_new); acc=acc*corr+exp(s-m_new)*v; out=acc/l.
- Merge partials with the same rule (works across warps/blocks).
- Decode: parallelise over heads AND key ranges; GQA = reuse K/V across query heads.

## Inference engine
- Prefill = compute-bound GEMM; decode = memory-bound GEMV-ish.
- KV bytes/token = 2 * layers * kv_heads * head_dim * bytes.
- Paged KV: fixed blocks + block table + free list; waste <= 1 block per request.
- Continuous batching: batch membership changes every step.
- CUDA graphs cut launch overhead; need static shapes.
- Speculative decoding: draft proposes, target verifies in parallel.

## Quantization
- Bytes/weight: fp16 2.0, int8 1.0, int4 ~0.516 (128-group fp16 scales). Upper-bound speedup ~3.9x if bandwidth-bound (the provided kernel uses fp32 scales: 0.531 B/weight, ~3.8x).
- Symmetric: scale = max|w|/7 (int4), q=round(w/scale) in [-8,7].
- Weight-only helps decode; W8A8/fp8 also helps compute-bound cases.

## Hardware facts
- Warp = 32 threads. Shared memory 32 banks x 4 B. Column access of 32-wide float tile = 32-way conflict (pad to 33).
- Occupancy is a means, not a goal. Amdahl: profile the whole app first.

## Profiling workflow
Nsight Systems (where is time?) -> Nsight Compute (why is this kernel slow?) -> change one thing -> re-measure.

## Rubric weights
Correctness 25, performance 25, profiling 20, engineering 15, write-up 15. >=70% solid intermediate (own heuristic).

## Schedule skeleton
Profile/roofline -> GEMM ladder -> cuBLAS/CUTLASS/tensor cores -> attention -> quantization -> engine -> portfolio + mock interviews.
