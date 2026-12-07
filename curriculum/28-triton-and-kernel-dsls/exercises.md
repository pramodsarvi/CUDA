# Exercises - Module 28 (Triton and Kernel DSLs)

All code in this module is untested by the author; if something fails, check your Triton/PyTorch version docs. Report achieved GB/s or TFLOP/s and compare against your GPU's spec sheet rather than quoting absolute times.

## Warm-up

### E1. Port a CUDA kernel to Triton (lesson 3)
Write a Triton kernel for SAXPY: `out = a*x + y`, with `a` a scalar argument.
* Expected: `torch.allclose(out, a*x+y)` is True for n = 1000 (not a multiple of the block size) and n = 2^24.
* Hint: scalars are passed as normal arguments; the mask handles ragged ends. Bytes moved = 3*4*n.

### E2. Break it on purpose
Remove the `mask` from `01_vector_add_triton.py`, use n = 1000 and BLOCK_SIZE = 1024. Then set BLOCK_SIZE = 1000.
* Expected: first variant reads/writes out of bounds (may silently corrupt or error depending on allocator padding; run `compute-sanitizer` if available); second variant fails because `tl.arange` needs a power-of-two size.
* Hint: write down which lanes are out of range before you run.

### E3. Bandwidth honesty
Compute achieved GB/s for vector add and compare with the spec-sheet bandwidth. What fraction is it?
* Expected: a large fraction but below 100% (typical for streaming kernels; exact value is GPU specific).
* Hint: bytes = 3*n*4; time from `do_bench` (ms) -> GB/s = bytes/(ms*1e-3)/1e9.

## Core

### E4. Fused row operation (lesson 4)
Write a fused `RMSNorm` Triton kernel: `y = x / sqrt(mean(x^2) + eps) * weight`, one program per row.
* Expected: matches a PyTorch reference to ~1e-5 in fp32; one HBM read and write of the matrix per call.
* Hint: `tl.sum(x*x, axis=0) / n_cols`, use `tl.rsqrt` (or `1/tl.sqrt`; check which your Triton version exposes); mask padding with `other=0.0` (here zeros are the right neutral element). Compute the unfused traffic estimate and compare timing with an eager 4-op version.

### E5. Online softmax for long rows (lesson 4)
Extend softmax to rows longer than one tile: loop over chunks keeping a running max `m` and running sum `s`; when `m` changes rescale `s *= exp(m_old - m_new)`. Then a second pass writes outputs.
* Expected: matches `torch.softmax` for rows of 50,000 elements.
* Hint: process chunk with `tl.max`, update `m_new = max(m, chunk_max)`, `s = s*exp(m - m_new) + sum(exp(chunk - m_new))`. This is the core idea of FlashAttention.

### E6. Matmul tile study (lessons 5-6)
Using `03_matmul_triton.py`, add configs (BM,BN,BK) in {64,128} x {64,128,256} x {32,64}, with a few `num_warps`/`num_stages`. First compute for each: shared-memory per stage = (BM*BK+BK*BN)*2 B and arithmetic intensity 2*BM*BN*BK / ((BM*BK+BK*BN)*2).
* Expected: you can predict which configs are invalid (shared-memory overflow) before running; the winner is likely a larger tile with 3-4 stages on big squares, but measure.
* Hint: print `matmul_kernel.best_config` after a run (attribute exists on autotuned kernels in typical versions; check docs).

### E7. Read what Inductor wrote (lesson 8)
Run `TORCH_LOGS=output_code python 06_torch_compile.py`. Find the generated Triton kernel. Identify: the grid, `tl.program_id`, the offset computation, the mask, the fused math.
* Expected: a single fused pointwise kernel for the whole GELU chain; you should be able to rewrite it by hand.
* Hint: also try a function with a `sum` and see the reduction kernel form.

## Stretch

### E8. Fused dequant + GEMV (inference flavour)
Weights stored as int8 with a per-row fp16 scale; write a Triton kernel computing `y = (W_int8 * scale) @ x` for a vector `x` (decode-style, M=1). Compare with a PyTorch version that dequantises first.
* Expected: fused version moves ~1 byte/weight instead of 1 (read int8) + 2 (write fp16) + 2 (read fp16) = 5 bytes/weight, so up to ~5x less traffic for the dequantise-first path (an estimate; real gains smaller).
* Hint: load int8 tile, `.to(tl.float32)`, multiply by scale, `tl.sum(w * x[None,:], axis=1)`. One program per block of rows; loop over columns.

### E9. Three-way shootout (lessons 3, 7, 8)
Implement GELU in (a) Triton, (b) Numba CUDA, (c) CuPy RawKernel, and (d) `torch.compile`. Benchmark on 2^26 elements; add your handwritten CUDA C++ version from example 001-style code.
* Expected: all are memory-bound and land close to each other; differences come from launch config and vectorisation (CUDA C++ with `float4` loads may edge ahead).
* Hint: use the same bandwidth formula; sync before timing; exclude first-call compile.

## Self-check quiz

1. In Triton, what does one "program" correspond to in CUDA?
2. Why must `tl.arange` sizes be powers of two and `constexpr`?
3. What does `mask` replace from CUDA C++ code?
4. Why subtract the row maximum in softmax?
5. Why does a fused softmax beat a 5-kernel softmax? Quantify the idea in one sentence.
6. In a tiled matmul why is the accumulator fp32 even with fp16 inputs?
7. Name two effects of increasing `num_stages`.
8. What triggers re-autotuning, and why is that a serving concern?
9. Which of Numba CUDA and Triton works at thread level, and which at tile level?
10. What does `torch.compile`'s Inductor emit for GPU code?
11. Why is timing GPU code with `time.time()` and no synchronisation wrong?
12. Name one case where CUDA C++ is preferable to Triton.

### Answers

1. A thread block (CTA); its threads are chosen by `num_warps`.
2. The compiler lays tiles out over threads/registers with power-of-two shapes; `constexpr` makes the size known at compile time so a specialised kernel is generated.
3. The `if (i < n)` bounds guard (applied per-lane to loads and stores).
4. Numerical stability: avoids `exp` overflow; mathematically identical result.
5. Each separate kernel round-trips the whole tensor through HBM; fused does one read + one write, so memory traffic (and for memory-bound ops, time) drops by roughly the traffic ratio.
6. To avoid precision loss and overflow accumulating many products; tensor cores support fp16 inputs with fp32 accumulate.
7. More memory/compute overlap (hides load latency) and more shared memory used per program (may reduce occupancy or fail to launch).
8. A change in any `key` argument value (e.g. new M,N,K) triggers a new search; in serving with variable shapes this causes latency spikes unless sizes are bucketed or tuned at warm-up.
9. Numba CUDA is thread-level; Triton is tile (block) level.
10. Triton kernels (Python source compiled by Triton); CPU gets C++/OpenMP.
11. Kernel launches are asynchronous; you would measure launch time, not execution; use `torch.cuda.synchronize()` or `do_bench`/CUDA events.
12. Irregular/divergent code, warp-level shuffles/atomics-heavy algorithms, or needing newest hardware features not yet exposed (e.g. fine control of TMA/warp specialisation) - examples; also anything needing exact scheduling control.
