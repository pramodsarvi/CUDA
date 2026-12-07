# Module 21 Exercises

All exercises are done on your own GPU; the code in `code/` is untested, so fixing a compile error counts as part of the work. Always establish your **copy ceiling** (GB/s from `02_vectorized.cu`) first and report results as a % of it.

## Warm-up

**E1. Establish the ceiling.** Run `02_vectorized.cu`; record GB/s for float/float2/float4. Compute the spec-sheet peak from `cudaGetDeviceProperties` (or look up your card) and report the ratio.
*Expected:* copy reaches roughly 80-92% of spec peak (illustrative). *Hint:* use large N (>= 2^26) so L2 does not flatter you.

**E2. Predict then measure coalescing.** Before running `01_coalescing.cu`, fill a table of predicted sectors/warp and efficiency for strides 1,2,4,8,32 (Lesson 2). Then run and compare. *Expected:* trend matches; real slowdowns are usually less severe than the worst case because of caching. *Hint:* the file's `(i*stride)%n` mapping is not a permutation for even strides; as a sub-task, rewrite it so thread i reads `in[i * stride]` from a buffer of n*stride floats and writes `out[i]`, so lanes really are `stride` apart and no element is read twice.

**E3. Padding by hand.** For `float tile[32][W]`, compute for W = 32, 33, 34, 40 the number of distinct banks hit by lanes reading `tile[lane][0]`. *Expected:* 1, 32, 16, 4 distinct banks... verify yourself (bank = (lane*W) % 32); then state the conflict degree for each. *Hint:* the degree is 32 / (distinct banks) when evenly spread.

## Core

**E4. Transpose to the ceiling.** Build `03_transpose_bank_conflicts.cu`. Report GB/s of naive, smem, smem+pad as % of copy ceiling. Then implement the XOR-swizzle version (`tile[32][32]`, index `tile[r][c ^ r]`) and compare with padding. *Expected:* naive worst; pad and swizzle similar and nearest the ceiling. *Hint:* the same swizzled index must be used for both write and read of the tile.

**E5. Make cp.async matter.** In `04_cp_async.cu`, add a compute loop to `block_sum_tile` (e.g. 64 `fmaf` per element). Sweep the count and plot classic vs async time. *Expected:* with trivial compute no gain; as compute approaches load time, async approaches `max(load, compute)` and the speedup peaks (up to ~2x in theory), then both become compute-bound and converge. *Hint:* verify the sum with the original compute count first. Extend to 3 stages with `__pipeline_wait_prior(2)`.

**E6. Cache-size staircase.** Write a kernel that repeatedly reads the first S bytes of an array (each block loops over it many times). Sweep S = 64 KB ... 1 GB (powers of two); plot GB/s. *Expected:* high plateau while S fits in L1 (per-SM working set), middle plateau while it fits in L2, then falling to DRAM rate. Report the apparent L2 size and compare with the spec. *Hint:* make every block read the same range so each SM's L1 and the shared L2 both see reuse; prevent the compiler from deleting loads by accumulating into an output.

**E7. Register budget.** Using `05_registers_spills.cu`, build with `-Xptxas -v` and `-maxrregcount` = 255, 64, 32, 24. Record regs, spill bytes, and occupancy from the API. Then time the kernel for each. *Expected:* no spills until the cap is lower than the live set; at low caps spills appear and the kernel can get slower even though occupancy rose. *Hint:* add a timing harness with `cudaEvent`s around the launch; use `n` large.

## Stretch

**E8. Constant vs everything.** Extend `06_constant_readonly.cu` with a third variant: the table copied into shared memory per block. Test table sizes 64, 1024, 16384 floats (the last exceeds `__constant__` budget? 64 KB = 16384 floats: just fits) with uniform and per-lane indices. Produce a decision table: when is each best? *Hint:* shared copies cost a load phase; amortise by reading many times.

**E9. Reduction to 90%.** Take `07_reduction_ladder.cu` v4. Tune `T`, grid size (`sms*k`), and elements per thread (unroll 2-4 float4 loads) until you reach >=90% of your copy ceiling. Then replace `atomicAdd` per block with a two-pass scheme (partial sums array + second tiny kernel) and compare. *Expected:* diminishing returns beyond ~90%; atomics rarely matter at ~100s of blocks. *Hint:* more independent loads per thread raises bytes in flight.

**E10. Fusion savings model.** For `y = gelu(x * w + b)` over a tensor of N floats (w,b per-feature vectors, ignore their size), count bytes moved for (a) three separate kernels, (b) one fused kernel. Then implement both and compare measured vs predicted ratio. *Expected:* predicted ratio 6N-words : 2N-words = 3x. Measured is near 3x when everything is memory-bound.

## Self-check quiz (answers at the bottom)

1. How many bytes are in a DRAM sector, and in an L1/L2 cache line?
2. A warp reads floats with stride 4 (elements). What fraction of fetched bytes is useful?
3. How many banks does shared memory have, and how wide is each?
4. Why does `float tile[32][33]` remove the column-read conflict?
5. What does a bank-conflict-free broadcast look like?
6. Name two requirements for using `float4` loads.
7. What does `__pipeline_wait_prior(1)` mean?
8. Why do you still need `__syncthreads()` after waiting on `cp.async`?
9. What is local memory and when do you get it?
10. A kernel uses 64 regs/thread, 256 threads/block, 65,536 regs/SM. How many blocks fit by registers?
11. When is `__constant__` memory a bad choice?
12. What does TMA replace and which architecture introduced it?
13. Decode-time LLM inference is bound by what resource, and what is the approximate tokens/s upper bound at batch 1?
14. What is the stopping rule for memory-bound optimisation?

## Answers

1. 32 B sector; 128 B line (four sectors).
2. 25% (16 sectors = 512 B fetched for 128 B used).
3. 32 banks, 4 bytes each (word w in bank w mod 32).
4. Row r starts at word 33r, so bank = (33r + c) mod 32 = (r + c) mod 32: lane r hits a different bank for each r.
5. All lanes read the same word: served in one cycle (broadcast), not a conflict.
6. Pointer aligned to 16 B; element count divisible by 4 (or handle a scalar tail). Also threads must still access contiguous vectors for coalescing.
7. Block until at most one most-recently committed group is still in flight; all older groups have completed.
8. The wait only guarantees the calling thread's own copies finished; other threads' copies need a block barrier to be visible.
9. Per-thread memory that physically lives in cache/DRAM: used for register spills and runtime-indexed per-thread arrays.
10. 65536 / (64 x 256) = 4 blocks (ignoring allocation granularity and other limits).
11. When lanes of a warp read different addresses (serialised), or the data exceeds 64 KB.
12. Per-thread address generation and register-staged tile copies; replaced by one-thread tensor-tile bulk copies. Hopper (sm_90).
13. Memory bandwidth (reading all weights each token); tokens/s ≲ bandwidth / model bytes.
14. Stop when you reach ~90% of the measured copy ceiling, or when only bytes-needed remain; then consider fusion.
