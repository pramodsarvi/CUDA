# Module 31 Exercises

The .cu files were never compiled; the Python files were run once on CPU; if a provided file misbehaves, treat that as Exercise 0 and fix it. Python exercises need only numpy (`pip install numpy`).

## Warm-up

### E1. Hand quantization (Lessons 2-3)
(a) Quantize x = [0.3, -1.0, 2.0, 0.04] to symmetric INT8 per-tensor. Give scale, q, dequantized values and per-element relative error.
(b) Quantize the same vector as one FP4 E2M1 block with a scale chosen so amax maps to 6.
**Expected:** (a) scale = 2/127 = 0.015748; q = [19, -64, 127, 3]; the 0.04 element dequantizes to 0.0472 (about 18% error). (b) scale = 1/3; x/scale = [0.9, -3, 6, 0.12] -> grid [1, -3, 6, 0] -> dequantized [0.333, -1.0, 2.0, 0]: the small value is flushed to zero.
**Hint:** FP4 magnitudes are 0, .5, 1, 1.5, 2, 3, 4, 6.

### E2. Storage budget (Lessons 1, 4, 6)
Compute effective bits/weight and total size of a 13B-parameter model in: FP16, FP8, INT4 g128 (FP16 scale), MXFP4, NVFP4.
**Expected:** 16, 8, 4.125, 4.25, 4.5 bits -> 26 GB, 13 GB, 6.7 GB, 6.9 GB, 7.3 GB (approx., ignoring per-tensor scales and unquantized layers).

## Core

### E3. Run and read the numerics (code 01, 02, 03, 05)
Run each Python file. For each, write two sentences: what the result says and whether it matches the "expected" note in the header. If not, find out why (seed? data?).
**Expected:** per-tensor error jumps with an outlier; NVFP4 <= MXFP4 error in most seeds; SmoothQuant cuts W8A8 error; per-channel K beats per-token K when K has outlier channels.
**Hint:** change the seed and rerun 5 times; report a range, not one number.

### E4. Tile the INT8 GEMM (code 07)
Add shared-memory tiling (16x16 output tile; load A and B tiles as int8, accumulate with `__dp4a`). Verify against the CPU reference; keep `max abs err` at float-rounding level.
**Expected:** same result as before; faster on real sizes (try M=N=K=1024 with a timing harness using CUDA events). Do not quote speed-ups you did not measure.
**Hint:** tile the K dimension in chunks of 64 bytes; each thread loads 4 int8 as one int.

### E5. Vectorize the W4 GEMV (code 08)
Make each lane load 16 bytes (a `uint4`) = 32 weights per load. Use the achieved bandwidth (bytes read / kernel time) vs your GPU's peak DRAM bandwidth to judge success.
**Expected:** a clear speed-up from fewer, wider loads; ideal is a large fraction of peak bandwidth for large N, K.
**Hint:** require `K % 256 == 0`; keep group-scale lookup per 64 weights; consider reading scales as a vector too. Check Nsight Compute's memory throughput metric.

### E6. Investigate GPTQ vs RTN vs the fixed-Hinv approximation (code 04)
Run with 10 seeds and 2/3/4 bits (code 04 now prints three columns: RTN, GPTQ with the Cholesky factor of H^-1, and the fixed-Hinv approximation). Then implement the explicit sequential form: after quantizing column j, downdate `Hinv -= outer(Hinv[:,j], Hinv[j,:]) / Hinv[j,j]` and use row j of the current Hinv; confirm it matches the Cholesky version to float tolerance.
**Expected:** Cholesky/sequential GPTQ beats RTN in the large majority of seeds at 3-4 bits (in one local run with seed 0: 4-bit 0.067 vs 0.095); the fixed-Hinv approximation can lose to RTN. Report win-rate over seeds; do not assume.
**Hint:** operate on the not-yet-quantized columns only.

## Stretch

### E7. Clipping search (Lesson 9)
For Gaussian data with 0.1% large outliers, quantize to INT8 per-tensor using clip = p * amax for p in [0.05, 1]. Plot or tabulate MSE vs p. Repeat for INT4.
**Expected:** a U-shaped curve; the best p is well below 1, and lower for INT4 than INT8.
**Hint:** compute MSE over all elements, including clipped ones.

### E8. Build an evaluation report (code 06)
With a small Hugging Face model you can download, extend the harness: real held-out text (not the placeholder), per-layer fake-quant sensitivity (quantize one layer at a time to 4-bit, measure KL), rank layers.
**Expected:** a ranked list; typically a handful of layers account for most damage. Keep the top few at higher precision and show the improvement.
**Hint:** keep `lm_head` and embeddings out of the sweep; cache the baseline logits.

### E9. Block-size study (Lesson 4)
Using `02_float_formats.py`, sweep block size 8, 16, 32, 64, 128 for FP4 with (i) E8M0 scales and (ii) E4M3 scales on data with outliers. Plot error vs effective bits/element.
**Expected:** error falls with smaller blocks; E4M3 scales beat E8M0 at the same block size; find the knee.

### E10. Design memo (Lesson 10)
Given a GPU (pick one, look up its supported types), a 70B model, a target of 30 concurrent users at 8k context, write a one-page plan: formats for weights, activations, KV cache, expected memory totals (use the formulas), evaluation plan, and rollback criteria.
**Expected:** a memory table that adds up and cites formulas; no invented benchmark numbers.

---

## Self-check quiz

1. Why is decode usually memory-bound, and how does that make 4-bit weights faster?
2. What is the arithmetic intensity (FLOP/byte) of a batch-1 GEMV with FP16 weights?
3. Why do per-token activation scales and per-channel weight scales fit into an INT8 GEMM cheaply?
4. Max finite value of E4M3? of E5M2? List the FP4 E2M1 magnitudes.
5. MXFP4 vs NVFP4: block size, scale format, bits/element?
6. What does SmoothQuant change, and why does it not change the model's output (in exact arithmetic)?
7. How do AWQ and GPTQ differ in what they modify?
8. Compute the KV-cache bytes per token for 32 layers, 8 KV heads, head_dim 128, FP16.
9. Why is per-channel scaling attractive for K but per-token for V?
10. Name two reasons perplexity alone is not enough.

## Answers

1. Each weight is read once per token but used for ~2 FLOPs per batch element, so time ~ bytes/bandwidth; 4-bit weights are 4x fewer bytes (about 3.9x with scales).
2. 2 FLOPs per 2 bytes = 1 FLOP/byte.
3. They scale whole rows/columns of the output, so they sit outside the k-sum; the integer INT32 accumulation is untouched and one rescale applies at the end.
4. 448; 57344; 0, 0.5, 1, 1.5, 2, 3, 4, 6.
5. MXFP4: 32 elements, E8M0 (power-of-two) scale, 4.25 bits. NVFP4: 16 elements, E4M3 scale plus FP32 per-tensor scale, ~4.5 bits.
6. It divides activation channels by s and multiplies the matching weight columns by s; the product X W^T is identical, but outlier magnitude moves from X into W, making X quantizable.
7. AWQ only rescales (salient) channels before rounding, weights stay plain group-INT4; GPTQ adjusts the not-yet-quantized weights to compensate for rounding error using Hessian information.
8. 2 * 32 * 8 * 128 * 2 B = 131,072 B (128 KiB).
9. K has a few outlier channels (so a per-channel scale isolates them); V is more uniform across channels and each token is produced independently, so per-token scales are convenient for streaming.
10. It can stay flat while long-context, reasoning, formatting or safety behaviour degrades; it averages over tokens and hides rare big errors; it is insensitive to generation-compounding effects.
