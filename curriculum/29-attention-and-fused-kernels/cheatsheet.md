# Cheatsheet — Attention and Fused Kernels

(Code in this module is untested by the author; numbers are formulas, not benchmarks.)

## Memory-bound rule
time ≈ bytes / bandwidth. Fuse to avoid HBM round trips. Aim 70-90% of peak bandwidth. Accumulate in fp32.

## Softmax
- safe: exp(x - max). Online: keep (m, d); merge: m=max; d = d_A·e^(m_A-m) + d_B·e^(m_B-m) (associative).
- Guard -inf - -inf = NaN (fully masked rows/tiles).
- Passes: naive 3 reads+1 write; online 2R+1W; row in registers 1R+1W.

## Norms
- LN: (x-μ)/√(σ²+ε)·w+b. RMSNorm: x/√(mean(x²)+ε)·w. Two-pass variance or Welford. Fuse residual add. Vectorise (float4).

## RoPE
- θ_i = pos·base^(-2i/D); rotate pairs. Layouts: rotate-half (i, i+D/2) vs interleaved (2i, 2i+1) — must match the model. Applied to Q,K only. Angle in fp32. Preserves norm.

## MLP
- SwiGLU: silu(gate)·up; silu(g)=g·σ(g). One GEMM for gate|up, fuse activation in the epilogue. GEMM FLOPs = 2·M·N·K.

## Attention costs (per head, forward)
- FLOPs 4N²d (causal ≈ half). Naive S memory N² elements (4096² fp16 = 33.6 MB). Flash memory O(N).
- Flash HBM accesses O(N²d²/M) vs O(Nd+N²).
- Per-row state: m, l, o. Update: m'=max(m,tilemax); c=e^(m-m'); l=l·c+Σe^(s-m'); o=o·c+P·V. Out = o/l. Save lse = m+log l.

## FA2 vs FA3
- FA2: fewer non-matmul FLOPs (defer normalise), parallelise over sequence, Q split across warps, outer loop over Q.
- FA3 (Hopper): TMA + warp specialisation, async wgmma, ping-pong GEMM/softmax overlap, FP8.

## Decode
- 1 query: intensity ≈ 1 FLOP/B (fp16); with GQA group g ≈ g FLOP/B. Time ≈ KV bytes/BW.
- Split-KV: partial (m,l,o) per chunk; merge with global M: L=Σl·e^(m-M); o=Σo·e^(m-M).
- Pick splits so blocks ≈ several waves of SMs.

## KV cache bytes/token = 2 · layers · Hkv · d · bytes
- 32 layers, d=128, fp16: MHA-32: 512 KiB; GQA-8: 128 KiB; MQA: 16 KiB.
- MLA: ~ layers · (latent + rope dim) · bytes (check paper for widths).
- Paged KV: block table indirection; same merge maths.

## Debug checklist
CPU double reference; compute-sanitizer; --resource-usage (spills); ncu for bandwidth/occupancy; test N not multiple of tile; test fully-masked tiles; L at chunk boundaries.
