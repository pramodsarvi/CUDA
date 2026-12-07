# Exercises - Module 27 (all code untested by the author; verify on your GPU)

## Warm-up

**1. Build everything.** Compile each file in `code/` using the command in its header. Record which fail and why
(missing library, version mismatch, typo in my code).
*Expected:* most build; fix any errors; note them. *Hint:* `nvcc --version` and the library docs tell you what
your toolkit supports; link flags are in the README table.

**2. Thrust vs your kernel.** Sum 2^24 floats with (a) your reduction from the earlier examples, (b)
`thrust::reduce`, (c) `cub::DeviceReduce::Sum`. Time with CUDA events, after a warm-up call.
*Expected:* CUB and Thrust equal or beat a naive kernel; all agree within float rounding (not bitwise).
*Hint:* never time the first call (context creation, plan building).

**3. Mock the two-call pattern.** Write your own tiny function `my_op(void* tmp, size_t& bytes, ...)` that
follows the CUB convention. *Expected:* with tmp==nullptr it only sets bytes.

## Core

**4. cuRAND convergence.** Run the pi estimator for N = 2^10 ... 2^28 (x4 steps), print |error|.
*Expected:* error falls roughly like 1/sqrt(N); a log-log plot has slope about -0.5 with scatter.
*Hint:* run several seeds and average |error| to smooth noise.

**5. FFT convolution.** Convolve a length-1M signal with a length-101 box filter using cuFFT (pad to
a power of two >= N+M-1, forward both, multiply pointwise, inverse, divide by N). Compare to a direct
convolution kernel for a few outputs.
*Expected:* match within ~1e-4 relative. *Hint:* remember cuFFT does not normalize; pointwise complex multiply is
(a+bi)(c+di) = (ac-bd) + (ad+bc)i.

**6. SpMV bandwidth.** Build a random CSR matrix (1M rows, 10 nnz/row) on the host, run cusparseSpMV many times,
compute effective GB/s = (bytes of values+indices+x+y)/time, compare with your GPU's peak bandwidth.
*Expected:* a fraction of peak (memory bound, irregular gathers); report the ratio you measure.
*Hint:* bytes ~ nnz*8 + rows*4 + cols*4 + rows*4 (a lower bound on traffic).

**7. Layout bug hunt.** In `cusolver_lu.cu`, store A row-major on purpose and solve. Predict, then confirm, what x
you get. *Expected:* the solution of A^T x = b. *Hint:* for this symmetric A the answer is unchanged, so first
change A to a non-symmetric matrix.

## Stretch

**8. NCCL cost model check.** On 2+ GPUs, time ncclAllReduce for sizes 1 MB ... 1 GB. Plot time vs size and
fit a line (latency + size/bandwidth). Compare the implied bandwidth with 2(p-1)/p scaling.
*Expected:* small sizes latency-bound, large sizes bandwidth-bound. If you only have one GPU, do the arithmetic
for a hypothetical 8-GPU box instead.

**9. cuDF vs pandas break-even.** For row counts 1e4 ... 1e8, time groupby-sum in pandas, cuDF with transfer
included, and cuDF with data already on GPU. Find the crossover.
*Expected:* GPU loses at small sizes and wins at large; transfer-included crossover is later.

**10. Fused vs unfused.** Using Thrust, compare `transform`+`reduce` with `transform_reduce` and with a
`transform_iterator` fed to `reduce`. Predict ratio from memory-traffic counting, then measure.

---

## Self-check quiz (answers at the bottom)

1. Why does CUB take a `nullptr` temp storage argument first?
2. cuFFT forward then inverse on N points returns what?
3. Is SpMV compute-bound or memory-bound, and what's the rough arithmetic intensity?
4. In what order does cuSOLVER expect matrix elements?
5. AllReduce can be expressed as which two collectives?
6. What does `torch.backends.cudnn.benchmark = True` do, and when does it hurt?
7. Why seed each cuRAND device state with a different subsequence?
8. What does the `Sfs` suffix mean in an NPP function name?
9. Why is `device_vector[i]` in a host loop a performance bug?
10. Name one case where a hand-written kernel still beats the libraries.

## Answers

1. A size query: it reports the scratch bytes needed so you allocate (CUB never allocates itself).
2. N times the original (unnormalized); divide by N.
3. Memory-bound; about 2 flops per ~8 bytes = 0.25 flop/byte.
4. Column-major (Fortran order).
5. ReduceScatter followed by AllGather.
6. Times several cuDNN algorithms per input shape and caches the fastest; hurts when shapes vary a lot (re-tuning).
7. So threads draw independent streams; same state means identical numbers.
8. Output is scaled by 2^-scaleFactor with saturation.
9. Each access triggers a tiny synchronous device-to-host copy.
10. Fusing several custom steps into one kernel to avoid memory round trips (e.g. a fused custom epilogue or attention variant), or ops no library provides.
