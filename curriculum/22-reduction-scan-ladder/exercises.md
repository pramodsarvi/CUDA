# Exercises -- Module 22 (reduction / scan / softmax)

All code is untested; expect to fix small compile errors. "Expected outcome" is reasoning,
not data -- record your own numbers.

## Warm-up

**1. Floor calculator.** Look up your GPU's memory bandwidth. Run
`python3 code/cost_model.py --bw <GBps> --n 16777216`. Then build and run `reduce_ladder`.
*Expected:* printed effective GB/s for the best rung is a large fraction of your spec number but
below it. *Hint:* also time a `cudaMemcpy` D2D of the same size for the achievable ceiling.

**2. Count the warp-steps.** By hand, redo the v0 vs v2 warp-step count for a 512-thread block (16 warps).
*Expected:* v0 = 95, v2 = 20 (see the check at the bottom). Show your table. *Hint:* active threads at stride s in v0 are multiples of 2s.

**3. Bank-conflict table.** For v1 with 32 banks, fill in conflict degree for s = 1..16, then
say what changes on a hypothetical 16-bank device. *Expected:* assuming all 32 lanes are active, 2,4,8,16,32-way for s=1,2,4,8,16. Then redo it for a 256-thread block, where only 256/(2s) threads are active: 2,4,8,8,8-way.

## Core

**4. Remove one rung.** Edit `reduce_ladder.cu` so v3 loads *four* elements per thread instead of two.
Does it beat v3? Beat v5? *Expected:* modest gain at most; once memory is saturated more
loads per thread stop helping. *Hint:* write a `reduce_v3x4` kernel (copy v3, add two more loads at `i + 2*blockDim.x`, `i + 3*blockDim.x`, each bounds-checked) and pass `4*BLOCK` as `elemsPerBlock` to `run_tree`.

**5. Tune the grid.** Make the grid-stride multiplier (`g_sms * 8`) a command-line argument
and sweep 1,2,4,8,16,32. Plot GB/s. *Expected:* rises then plateaus; too few blocks cannot
saturate memory. Explain the knee in terms of bytes in flight.

**6. Half precision.** Port v6 to `__half` input (use `__half2` loads and accumulate in float).
Compare GB/s and result error against the fp32 version. *Expected:* about 2x element rate at
equal bandwidth; accumulating in float keeps error low. *Hint:* include `<cuda_fp16.h>`;
`__half22float2` converts a pair. Check the docs for exact intrinsics.

## Stretch

**7. Register-cached softmax.** Modify `softmax_warp_row` so each lane keeps its `C/32` values
in a register array (template on `C/32`, e.g. 32 for C=1024) so the second pass does not re-read global
memory. *Expected:* approaches the 2C-traffic floor; compare against online version. *Hint:*
`template<int PER_LANE>` and a fully unrolled loop.

**8. Conflict-free Blelloch.** Add padding to `scan_blelloch` (index `i + (i >> 5)` for 32 banks)
and then profile bank conflicts with Nsight Compute before/after. *Expected:* conflict counter
drops sharply. *Hint:* shared array size must grow to `n2 + n2/32`.

**9. Deterministic single-launch reduction.** Implement the "last block done" pattern: each
block writes a partial, `__threadfence()`, then `atomicAdd` on a counter; the block that observes
`gridDim.x - 1` sums all partials in fixed order. *Expected:* bitwise-identical results across
runs, one launch. *Hint:* read the threadfence reduction discussion in the CUDA samples/docs; the
last block must read partials after the fence (use `volatile` or `__ldcg`).

**10. CUB head-to-head.** Time `cub::DeviceReduce::Sum` and `DeviceScan::InclusiveSum` on the same
sizes as your kernels. *Expected:* CUB is at or near your best rung for reduce; your 3-phase scan
is slower than CUB's. Explain with traffic arithmetic (4N vs 2N).

## Self-check quiz

1. Why is sum reduction memory-bound? 2. What is warp divergence? 3. Why is `s[2*st*tid]` slow? 4. What does
`__shfl_down_sync(0xffffffff, v, 8)` do to lane 3? 5. Why can't blocks synchronise inside a kernel?
6. Why does `atomicAdd` on floats make results non-reproducible? 7. Why subtract the row max in softmax?
8. State the online-softmax merge rule. 9. Traffic per row for 3-pass vs online+register-cached softmax?
10. What does CUB's two-call pattern do?

### Answers

1. Intensity ~0.25 FLOP/byte; time set by DRAM streaming. 2. Lanes of one warp take different branch
paths, so the warp executes both serially with masks. 3. Lanes hit the same bank (up to 32-way with a full active warp) so accesses serialise.
4. Lane 3 receives lane 11's value of v (lane 3+8). 5. Blocks run in arbitrary order/concurrency; only intra-block
barriers exist; cross-block needs a new launch, atomics or look-back flags. 6. Rounding makes addition
order-dependent and atomics' order varies. 7. Prevent exp overflow; result identical mathematically.
8. m=max(m1,m2); d=d1*exp(m1-m)+d2*exp(m2-m). 9. 4C vs 2C elements. 10. First call returns required
temp bytes (null temp pointer); second call executes with allocated storage.

*(Exercise 2 answer check: v0 on 512 threads has 9 steps, strides 1..256; strides 1..16 keep all 16 warps busy (80), then 32->8, 64->4, 128->2, 256->1 gives 80+15 = 95. v2: strides 256,128,64,32 -> 8,4,2,1, then 16,8,4,2,1 -> 5 more = 20.)*
