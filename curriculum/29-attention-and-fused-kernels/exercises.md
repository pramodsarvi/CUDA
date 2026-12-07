# Exercises — Module 29

All exercises assume you build the matching file in `code/` first. Code is untested by the author; fixing compile errors is part of the work. Do not trust any speed claims — measure with `cudaEvent` timing and `ncu`/`nsys`.

## Warm-up

**E1. Prove the merge rule (paper + pencil, then NumPy).**
Show that merging `(m_A,d_A)` and `(m_B,d_B)` as in Lesson 2 equals computing `(m,d)` on the concatenated data. Then in `07_*.py` add a test that splits a vector into 3 random-length chunks, merges left-to-right and in a different order, and checks both equal `softmax`'s denominator.
*Expected:* identical to ~1e-12. *Hint:* write `d_A = sum exp(x - m_A)` and factor `exp(m_A - m)`.

**E2. Measure softmax traffic.**
In `01_softmax.cu`, compute effective bandwidth = `(bytes_ideal)/time` for both kernels at cols = 128, 1000, 8192, 65536. Plot/tabulate.
*Expected:* warp-per-row is competitive for small cols, the block-per-row kernel catches up/wins for very long rows. *Hint:* bytes_ideal = `2*rows*cols*4`. Use `rows` large enough to fill the GPU.

**E3. Vectorise RMSNorm.**
Rewrite `rmsnorm` using `float4` loads/stores (require `cols % 4 == 0`; check alignment).
*Expected:* same error; equal or better bandwidth, most visible at large `cols`. *Hint:* cast pointers `reinterpret_cast<const float4*>`; each thread handles `cols/4/blockDim` float4s.

## Core

**E4. Fuse residual-add into RMSNorm.**
Implement `y = RMSNorm(x + r) * w` and also write `x + r` to a second output (the new residual stream). Compare traffic vs two kernels.
*Expected:* saves one round trip of the hidden tensor (unfused: add reads 2 tensors and writes 1, then norm reads 1 and writes 1 = 5 tensor-sizes; fused: reads 2, writes 2 = 4 tensor-sizes; verify and state your numbers). *Hint:* keep `x+r` in registers or recompute from smem when doing the second pass.

**E5. RoPE variants.**
Add the interleaved layout (pairs `(2i, 2i+1)`) and a precomputed cos/sin table version. Verify the norm-preservation test, and write a test showing that applying the *wrong* layout to the right model weights gives a different result.
*Expected:* both layouts preserve norm; outputs differ from each other. *Hint:* interleaved: `a=p[2i], b=p[2i+1]`.

**E6. Inspect the flash kernel's resource usage.**
Compile `05_flash_attention_fwd.cu` with `nvcc -O3 --resource-usage` (or `-Xptxas -v`). Report registers/thread and any spill. Then try `BC=16` and `BC=64` and record how registers/spills change and whether correctness holds.
*Expected:* `q[64]+o[64]+s[BC]` implies >128 registers, likely spills at larger BC. *Hint:* "spill stores/loads" appear in the ptxas output; spills mean local memory = HBM-backed traffic.

**E7. Coalesce the decode kernel.**
In `06_flash_decode.cu`, phase 1 reads K with stride `D` between neighbouring threads. Rewrite so one *warp* computes one key's score (lanes stride over `d`, warp-shuffle reduce) or have K stored `[Hkv][D][L]`. Compare timings at L = 32768, 131072.
*Expected:* same error, noticeably better bandwidth utilisation. *Hint:* `ncu` metric for global load efficiency (check names in Nsight Compute docs).

## Stretch

**E8. True GQA reuse.**
Change `06_flash_decode.cu` so a block handles all `g = Hq/Hkv` query heads of one KV head, loading each K/V chunk once into smem and computing `g` scores/outputs. Verify against the CPU reference and compare time with the original for `g = 4`.
*Expected:* up to ~g x less K/V traffic from HBM (L2 may have hidden some of this in the original). *Hint:* partial buffers gain a head dimension within the group.

**E9. Tensor-core attention (research task).**
Pick ONE: (a) rewrite `05_flash_attention_fwd.cu` using the `nvcuda::wmma` API (check docs for supported tile shapes/types) for both matmuls with fp16 inputs, fp32 accumulation; or (b) write a Triton flash-attention forward following the Triton tutorial of that name; or (c) benchmark `torch.nn.functional.scaled_dot_product_attention` against your naive and flash kernels and explain differences.
*Expected:* (a)/(b) match reference within fp16 tolerance (~1e-2 absolute for unit-scale data); (c) a table plus a paragraph connecting results to the traffic model.

**E10. Backward-pass thought experiment.**
FlashAttention forward saves only `logsumexp = m + log(l)` per row. Explain how the backward pass can recompute `P = exp(S - lse)` tile by tile instead of reading a stored `N x N` matrix, and compute the extra FLOPs versus the memory saved at N=8192, d=128, fp16 (give the formula and numbers).
*Expected:* recomputation costs one extra `QK^T` (`2N^2 d` FLOPs/head), saves `N^2` element storage (134 MB at N=8192 fp16 per head: `8192^2*2`). *Hint:* `dS = P * (dP - rowsum(dO*O))`.

---

## Self-check quiz (answers at the bottom)

1. Why does safe softmax subtract the row max?
2. What is the arithmetic intensity of decode attention in fp16, per query head with no GQA?
3. FlashAttention does fewer FLOPs than naive attention. True or false?
4. What must be rescaled when a new tile raises the running max, and by what factor?
5. What does FlashAttention-2 change relative to FA1 in how work is split across warps?
6. Why does decode with batch 1 underuse the GPU, and what fixes it?
7. KV bytes per token for 40 layers, 8 KV heads, d=128, bf16?
8. Name the hardware features FA3 uses on Hopper that FA2 does not.
9. Why is `E[x^2]-E[x]^2` a poor variance formula in fp32/fp16?
10. Why can RMSNorm be memory-bound even though `rsqrt` and `exp`-like ops exist?

---
### Answers
1. Prevents `exp` overflow; mathematically identical because the factor `exp(-m)` cancels in numerator and denominator.
2. About 1 FLOP/byte (4Ld FLOPs over 2·L·d·2 B).
3. False. FLOPs are the same (`4N²d`); FA reduces HBM *traffic* and memory footprint (exact result, plus negligible extra rescale FLOPs).
4. Running denominator `l` and the unnormalised output `o`, both multiplied by `exp(m_old - m_new)`.
5. Splits query rows across warps (each warp owns its rows' softmax) rather than splitting K across warps; also parallelises over sequence length and defers normalisation.
6. Only batch*heads blocks (e.g. 32) for ~100+ SMs; split the KV length (Flash-Decoding) and merge partial `(m,l,o)`.
7. `2*40*8*128*2 = 163,840 B` (160 KiB).
8. TMA async copies, `wgmma` async warpgroup MMA, warp specialisation (producer/consumer), ping-pong scheduling, FP8 support.
9. Catastrophic cancellation: the two terms are large and nearly equal, so the result can lose all precision or go negative; use two-pass or Welford.
10. FLOPs per byte moved is a few; special-function throughput is irrelevant compared with HBM time, so runtime ≈ bytes/bandwidth.
