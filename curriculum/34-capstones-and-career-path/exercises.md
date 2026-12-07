# Exercises - Module 34 (Capstones)

All code is untested in the authoring environment; if a provided file fails, debug it as part of the exercise. Grades: W = warm-up, C = core, S = stretch.

## Exercise 1 (W) - Run the engine and predict the log
Run `code/capstone_a_mini_engine.py`. Before running, predict at which step each of the 5 requests (max_new = 3,5,7,9,11) leaves, given max_batch=3.
**Expected:** the cached/recompute lists are identical; short requests leave first and request 3/4 are admitted mid-flight.
**Hint:** a request leaves the step after it has produced max_new tokens; the prefill token counts as the first.

## Exercise 2 (W) - KV cache arithmetic
Compute KV bytes/token for 24 layers, 4 KV heads, head_dim 64, fp16. Then how many 2048-token requests fit in 8 GiB of KV memory?
**Expected:** 2*24*4*64*2 = 24,576 B/token; per request 2048*24,576 = 48 MiB; 8 GiB / 48 MiB = 170 requests (170.67, round down).
**Hint:** keep units straight (B vs MiB vs GiB).

## Exercise 3 (C) - GEMM edge handling
Extend `sgemm_v1` in `capstone_b_gemm_vs_cublas.cu` to any M,N,K (bounds checks when loading tiles and storing C). Test N=1000, 1023, 2050.
**Expected:** max abs diff vs cuBLAS stays small; performance may drop slightly for non-multiples.
**Hint:** out-of-range loads should write 0 into shared memory so they do not affect the sum.

## Exercise 4 (C) - Climb the ladder
Implement v2 (float4 global loads) and v3 (double buffered shared memory) of the GEMM. Fill a table: version, ms, GFLOP/s, % of cuBLAS, one Nsight Compute metric each.
**Expected:** each step helps or you can explain why not. Do NOT assume a number; report yours.
**Hint:** float4 needs aligned addresses and K, N multiples of 4; for double buffering allocate `As[2][BK][BM]` and toggle an index.

## Exercise 5 (C) - Fix the idle-SM problem in decode attention
In `capstone_c_fused_attention.cu`, only H=8 blocks run. Add a grid dimension that splits T into S chunks; each block writes partial (m, l, acc) to global memory; a second small kernel merges using the rule in README Lesson 4.
**Expected:** same PASS error level; with long T, faster than the single-block version on GPUs with more SMs than 8 (verify by timing).
**Hint:** partial buffers sized H*S*(D+2) floats; merge kernel is one block per head.

## Exercise 6 (C) - Numerical stress test for online softmax
Feed scores with huge magnitude (scale q by about 1000 so scores reach the hundreds; at scale 100 the scores are only ~10 and nothing overflows) to the kernel and the CPU reference. Compare with a naive `exp(s)` sum.
**Expected:** online version stays finite; naive exp overflows to inf (in fp32 exp(89) already overflows) producing NaN.
**Hint:** inf/inf = NaN.

## Exercise 7 (S) - Paged attention through the block table
Replace the contiguous K/V in Capstone C with a block pool and a per-head block table (block = 16 tokens). Kernel loads `K[block_table[t/16]][t%16]`.
**Expected:** identical output to the contiguous version.
**Hint:** keep the table in global memory (int array); each warp reads the entry once per 16 tokens, not per token.

## Exercise 8 (S) - Quantized GEMV: bandwidth and accuracy
(a) Time `gemv_int4` with `cudaEvent`, compute achieved GB/s = (N*K/2 + scales + x bytes)/time, divide by your GPU's peak bandwidth (from spec sheet). (b) Write an fp16 GEMV for comparison. (c) Report relative error of quantized vs original fp32 W.
**Expected:** int4 moves ~3.8x fewer bytes than fp16 with the provided fp32 scales (~3.9x with fp16 scales); the speedup you measure is at most that and likely lower. Explain the gap.
**Hint:** cache `x` in shared memory; make each block handle several rows.

## Exercise 9 (S) - Preemption policy for the engine
When the KV pool is exhausted, `serve()` currently raises. Implement recompute-preemption: evict the youngest running request, release its blocks, push it back to the waiting queue (re-prefilling prompt + generated tokens later). Compare tokens/s for pool sizes 8, 12, 24.
**Expected:** no exception; smaller pools cause more re-prefill work and lower throughput.
**Hint:** the request's `tokens` already contain the generated text, so re-prefill uses all of them; reset `blocks` and `n_cached`.

## Exercise 10 (S) - Mock interview and rubric
Pick 5 questions from README Lesson 7, answer each aloud in under 2 minutes with at least one number. Score one capstone with `rubric_scorer.py` and write what you would improve first.

---

## Self-check quiz (answers at the bottom)

1. Formula for FLOPs of an MxK by KxN matrix multiply?
2. Arithmetic intensity of vector add (fp32)?
3. What does the KV cache store?
4. Why is decode usually memory-bound?
5. In online softmax, what is multiplied by `exp(m_old - m_new)`?
6. Max theoretical byte reduction of int4 (with 128-group fp16 scales) vs fp16?
7. How do you call row-major C=A*B using column-major cuBLAS?
8. What is continuous batching?
9. Two benchmark hygiene steps?
10. If you speed up 5% of runtime by 10x, max total speedup (approx)?

### Answers
1. 2*M*N*K.
2. 1 FLOP / 12 bytes = 0.083.
3. Keys and values of previous tokens, per layer (per KV head).
4. Little reuse of each weight per token at small batch -> low arithmetic intensity; time set by bytes/bandwidth.
5. The running sum l and the running output accumulator acc.
6. 2.0 / ~0.516 = ~3.9x.
7. Swap operands: compute C^T = B^T * A^T, i.e. pass B first then A, with dimensions (n, m, k) and leading dims n, k, n.
8. Scheduling per token-step: finished requests leave and new ones join immediately.
9. Warm-up runs; many timed iterations (also verify correctness; same shapes/dtype/math mode; check errors).
10. 1/(0.95 + 0.005) = ~1.047x.
