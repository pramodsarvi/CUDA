# Module 27 - Tour of the NVIDIA Library Ecosystem

> **Honesty note.** Nothing in this module was compiled or run (the authoring environment has no GPU or `nvcc`).
> Every code file is marked UNTESTED and carries "expected behaviour" reasoning in its header so you can check
> your own run against it. Performance statements are formulas or typical *ranges*, never measured results.
> Where I am not certain of an API signature I say so; check the official docs for your CUDA version.
> I give no URLs; search the exact titles named (for example "CUDA C++ Programming Guide", "cuSPARSE Library
> documentation", "NCCL User Guide", "RAPIDS cuDF documentation").

## Goal

After 001-017 you can write kernels. This module teaches you **when not to**. Professional GPU work is mostly
choosing the right library, calling it correctly, and only writing a kernel for the gap that remains. You will
learn what each major NVIDIA library does, its mental model, its calling convention, its main trap, and you will
run a minimal example of each.

## Prerequisites (repo examples)

| Need | Where |
|---|---|
| `cudaMalloc`, `cudaMemcpy`, kernel launches, error checks | 001-003 |
| Reductions, shared memory, atomics | 004-Reduction-Sum, 008-Histogram |
| Prefix scan / stream compaction ideas | 009-Prefix-Scan, 016-Stream-Compaction |
| Matrix transpose, tiling | 014-Matrix-Transpose, 005-Tiled-Matrix-Multiply |
| Sort networks | 015-Bitonic-Sort |
| Timing with events, streams | 006-Timing-With-Events, 007-Streams |

**Time estimate:** about 12-16 hours: ~45 min reading + ~30 min hands-on per library lesson (lessons 2-13),
then 2-3 hours for exercises.

## Lesson list

1. The library map: layers, and how to choose
2. Thrust: the STL for the GPU
3. CUB: the fast building blocks under Thrust
4. libcu++: standard C++ inside kernels
5. cuRAND: random numbers in parallel
6. cuFFT: Fourier transforms
7. cuSPARSE: sparse linear algebra
8. cuSOLVER: factorizations and solvers
9. cuDNN (+ frontend): deep-learning primitives
10. NCCL: multi-GPU communication
11. Data pipelines: nvJPEG, DALI, NPP, nvCOMP
12. cuTENSOR: tensor contractions
13. RAPIDS / cuDF: dataframes on GPU
14. Decision guide, linking, versions and pitfalls

(cuBLAS / cuBLASLt / CUTLASS are covered in the GEMM modules of this curriculum; they appear here only in the map.)

---

## Lesson 1 - The library map

**Intuition.** A library is somebody else's tuned kernel. NVIDIA engineers know the hardware's secrets
(tensor core layouts, cache behaviour, instruction scheduling) for each GPU generation. Their code will beat your
first-draft kernel by a wide margin for standard operations, and will keep improving when new GPUs arrive
without you changing anything.

**Diagram: the stack, from "write least code" to "write most code".**

```
 Python / frameworks     PyTorch, JAX, CuPy, RAPIDS(cuDF), DALI
 -------------------------------------------------------------
 Domain libraries        cuDNN, cuFFT, cuSPARSE, cuSOLVER, cuTENSOR,
                         cuRAND, NPP, nvJPEG, nvCOMP, NCCL, cuBLAS
 -------------------------------------------------------------
 Parallel algorithms     Thrust  (STL-like, host-callable)
                         CUB     (device-wide / block-wide / warp-wide)
                         libcu++ (std:: types usable in kernels)
 -------------------------------------------------------------
 Your kernels            __global__ code, CUDA runtime API
 -------------------------------------------------------------
 Driver + hardware       SMs, tensor cores, HBM, NVLink
```

**Choosing: the quick table.**

| You need to ... | Reach for | Why not hand-write |
|---|---|---|
| sort / reduce / scan arrays | Thrust or CUB | radix sort and decoupled-lookback scan are subtle |
| random numbers | cuRAND | good statistical quality, parallel streams |
| FFT / convolution via FFT | cuFFT | mixed-radix plans, huge tuning surface |
| sparse matrix ops | cuSPARSE | irregular memory access is hard to get right |
| solve Ax=b, eigenvalues, SVD | cuSOLVER | numerically delicate |
| conv / norm / attention for DL | cuDNN (or via framework) | many algorithms per shape |
| all-reduce across GPUs | NCCL | topology-aware rings/trees over NVLink/PCIe/network |
| decode JPEG on GPU | nvJPEG / DALI | entropy decoding is awkward |
| image resize/filter basics | NPP | wide function coverage |
| compress data on GPU | nvCOMP | chunked parallel codecs |
| einsum-style tensor ops | cuTENSOR | permutation + GEMM fusion |
| pandas-like analytics | cuDF | hundreds of operators |
| atomics/barriers with proper C++ semantics | libcu++ | memory-model correctness |
| dense GEMM | cuBLAS / cuBLASLt / CUTLASS | see GEMM modules |

**Cost model: when does calling a library lose?** Every library call has overhead (launch ~ a few microseconds,
plus possible internal allocation). For N elements, kernel time ~ N * bytes / bandwidth. Illustrative arithmetic:
a 4 MB array on a GPU with 1 TB/s bandwidth takes ~4 microseconds to stream once, which is the same order as the
launch overhead, so tiny problems are overhead-bound whichever route you choose. The fix is batching, fusion or
CUDA graphs, not a different library.

**What the hardware does.** Library calls are asynchronous enqueues onto a stream (a FIFO of GPU work). Most return
before the GPU finishes. Time them only after `cudaDeviceSynchronize()` or with CUDA events.

---

## Lesson 2 - Thrust

**Intuition.** If you know `std::vector`, `std::sort`, `std::reduce`, you already know Thrust. You write the
algorithm on the CPU side; Thrust launches the kernels.

**Diagram.**

```
 host code:   thrust::sort(d.begin(), d.end())
                  |  (iterators say "this range lives in GPU memory")
                  v
 dispatch ---> picks CUDA backend ---> calls CUB radix sort ---> kernels on GPU
```

Key vocabulary (defined on first use):
- **Container** `thrust::device_vector<T>`: owns GPU memory, like `std::vector`.
- **Iterator**: a pointer-like handle to an element; the *type* of the iterator tells Thrust which device to use.
- **Functor**: a small object with `operator()` run per element, e.g. `thrust::plus<int>()`.
- **Fancy iterator**: iterators that compute values lazily (e.g. `thrust::counting_iterator`,
  `thrust::transform_iterator`, `thrust::zip_iterator`), which let you fuse steps without temporary arrays.

**Before / after (fusion).**

| Version | Passes over memory (N floats) | Temporary arrays |
|---|---|---|
| `transform` then `reduce` | read N, write N, then read N = 3N element transfers | 1 |
| `transform_reduce` | read N = 1N | 0 |

So the fused version moves about one third of the data; for a bandwidth-bound op expect roughly up to 3x less
time (an upper bound from counting traffic, not a measurement).

**Worked cost numbers.** Sum of N = 2^20 floats = 4 MiB. Memory traffic is 4 MiB. At 500 GB/s that is
4*1.05e6 / 5e11 ~ 8.4 microseconds of pure streaming; the real call will be dominated by launch and
final-reduction steps, which is why Thrust is "fast enough" and rarely perfect on small inputs.

**Traps.** Using `thrust::host_vector` by accident (runs on CPU); lambdas in device code need
`nvcc --extended-lambda` for `__device__` lambdas; `device_vector` element access `d[i]` from host does a
hidden synchronous cudaMemcpy per access, so never loop over it.

**Code:** `code/thrust_cub_demo.cu` (Thrust part).

---

## Lesson 3 - CUB

**Intuition.** CUB is what Thrust calls internally. It exposes three *levels* so you can reuse tuned
algorithms inside your own kernels.

```
 Level          Scope                       Example
 -------------  --------------------------  ---------------------------------
 Warp-wide      32 threads                  cub::WarpReduce<int>
 Block-wide     one thread block (shared)   cub::BlockReduce<int,128>, BlockScan, BlockRadixSort
 Device-wide    whole grid (host-callable)  cub::DeviceReduce::Sum, DeviceScan::ExclusiveSum,
                                            DeviceRadixSort::SortKeys, DeviceSelect::Flagged
```

**The two-call pattern** (the most important CUB idiom). CUB never calls `cudaMalloc` behind your back:

```
 call 1:  Func(nullptr, temp_bytes, ...)   -> only writes how many scratch bytes it needs
 you   :  cudaMalloc(&temp, temp_bytes)
 call 2:  Func(temp,    temp_bytes, ...)   -> does the work
```

Benefit: no hidden allocations, so you can reuse scratch space and capture it in CUDA graphs.

**Connection to your earlier work.** Example 016 (stream compaction) is exactly `cub::DeviceSelect::Flagged`
(exclusive scan of flags, then scatter). Example 015 (bitonic sort) is a teaching algorithm; CUB's
`DeviceRadixSort` is typically the practical choice for integer/float keys, because radix sort does
O(N * key_bits / bits_per_pass) work instead of O(N log^2 N) compare-exchanges.

**Worked numbers (work counting).** 32-bit keys, 8 bits per pass => 4 passes (implementation chooses its own
digit size; treat as illustration). Bitonic sort for N = 2^20: stages = log2N*(log2N+1)/2 = 20*21/2 = 210
compare-exchange sweeps over N elements; radix = ~4 sweeps x a few memory passes each. This is why radix wins at
scale.

**Code:** `code/thrust_cub_demo.cu` (CUB part: DeviceReduce, DeviceScan).

---

## Lesson 4 - libcu++

**Intuition.** `<cuda/std/...>` headers give you C++ standard library types/functions marked usable on both host
and device: `cuda::std::array`, `cuda::std::min/max`, `cuda::std::span`, type traits, plus **`cuda::atomic`** and
**`cuda::atomic_ref`** with a *thread scope* and *memory order*.

| Scope | Who can see the atomic operation's ordering |
|---|---|
| `cuda::thread_scope_block` | threads in the same block (cheapest) |
| `cuda::thread_scope_device` | whole GPU |
| `cuda::thread_scope_system` | GPU + CPU (with managed/pinned memory) |

Why it matters: legacy `atomicAdd` has no explicit ordering story. Writing lock-free queues, flags, or
producer/consumer code needs acquire/release semantics, and libcu++ lets you say it in standard terms.
Beginners: for a simple counter, `atomicAdd` is fine; learn libcu++ before your first lock-free structure.

**Code:** `code/libcudacxx_demo.cu`. Caveat: I am not sure `fetch_max` exists on `atomic_ref` in every libcu++
version; the file says so. If the build fails there, replace with `atomicMax`.

---

## Lesson 5 - cuRAND

**Intuition.** Parallel random numbers need every thread to draw from a *different, statistically independent*
stream. Seeding every thread with the same seed gives 1,000,000 copies of the same numbers.

Two APIs:

```
 Host API   curandGenerateUniform(gen, d_buf, n)   fills a global buffer (simple, extra memory pass)
 Device API curand_init(seed, subsequence, offset, &state);   in-kernel
            x = curand_uniform(&state);                        (no buffer, fused with your math)
```

**Math: why Monte Carlo is "embarrassingly parallel but slow to converge".** To estimate pi we sample (x,y) in
the unit square and count hits where x^2+y^2 <= 1: pi ~ 4*hits/N. Standard error ~ 1/sqrt(N) scale
(precisely 4*sqrt(p(1-p)/N) with p = pi/4 ~ 0.785, which gives ~1.64/sqrt(N)). For N = 2^24 = 16.8M, error ~
1.64/4096 ~ 4.0e-4. To gain one more decimal digit you need 100x the samples.

**Before / after.** Host API: write 2N floats (8N bytes for N points), read them back = ~16N bytes traffic. Device
API: ~0 global traffic for randoms. When the consuming math is small, the device API is faster for that reason.

**Generators:** XORWOW (default), Philox (counter-based; good for reproducibility across different thread
counts), MRG32k3a, Sobol (quasi-random, converges faster for integration). Check the docs for the enum names
before using anything other than the default.

**Code:** `code/curand_pi.cu`.

---

## Lesson 6 - cuFFT

**Intuition.** The Discrete Fourier Transform turns N samples in time into N frequency amplitudes:
X[k] = sum_n x[n] e^{-2 pi i k n / N}. Naively O(N^2); the FFT does O(N log N). Convolution of two signals
becomes elementwise multiply in frequency space.

**Diagram.**

```
 time:  sin wave, 50 cycles in N=1024 samples
 FFT -> |X[k]|

 |X|
 512 |            *                          *
     |            *                          *
   0 +------------|--------...--------------|--> k
                 k=50                      k=974 (mirror, N-50)
```

**Worked numbers.** N = 1024: naive 1024^2 ~ 1.05M complex multiply-adds; FFT ~ N*log2(N) = 10,240 butterfly-ish
operations (constants ignored), about 100x fewer. A unit-amplitude sine gives magnitude N/2 = 512 at its bin.

**Workflow:** create a **plan** (`cufftPlan1d`, `cufftPlan2d`, `cufftPlanMany` for batches), execute
(`cufftExecC2C`, `cufftExecR2C`, ...), destroy. Plans are expensive to make, cheap to reuse; make them once.
Real-to-complex (R2C) output has N/2+1 complex values because of symmetry. cuFFT is **unnormalized**: forward
then inverse yields N times the input.

Traps: sizes with big prime factors are slower than powers of 2/3/5/7; precision is single unless you choose
the Z (double) variants.

**Code:** `code/cufft_demo.cu`.

---

## Lesson 7 - cuSPARSE

**Intuition.** A sparse matrix mostly zeros. Store only nonzeros. A 100,000 x 100,000 float matrix dense =
4e10 bytes = 40 GB; with 10 nonzeros per row = 1e6 nonzeros, CSR storage ~ 1e6*(4+4) + 1e5*4 ~ 8.4 MB.

**CSR (Compressed Sparse Row) format**, for the matrix in the example:

```
 A = [1 0 2 0]      values  = [1 2 | 3 | 4 5 | 6 7]
     [0 3 0 0]      col_idx = [0 2 | 1 | 2 3 | 0 3]
     [0 0 4 5]      row_ptr = [0, 2, 3, 5, 7]   (row i occupies values[row_ptr[i] .. row_ptr[i+1]) )
     [6 0 0 7]
```

**Cost model.** SpMV does 2 flops per nonzero but moves ~ (4 value + 4 index) = 8 bytes plus gathers on x.
Arithmetic intensity ~ 2/8 = 0.25 flop/byte, deep inside the **memory-bound** region, so achieved speed is a
fraction of bandwidth, not of peak FLOPs. Format choice (CSR, COO, ELL, blocked) and the matrix structure drive
performance.

**API shape (generic API):** descriptors for matrix and vectors, a `bufferSize` query, then the compute call;
same two-step idea as CUB. Use `cusparseSpMM` for sparse x dense-matrix (common in GNNs and pruned models);
sparse-sparse and 2:4 structured sparsity for tensor cores exist as separate features (cuSPARSELt library for
the latter; check docs).

**Code:** `code/cusparse_spmv.cu` (expected y = [7, 6, 32, 34]).

---

## Lesson 8 - cuSOLVER

**Intuition.** Solving Ax = b without computing A^-1: factor A = P L U (permutation, lower, upper triangular),
then do two cheap triangular solves.

```
 A x = b  ->  P L U x = b  ->  solve L y = P^T b  ->  solve U x = y
 getrf (factor, O(2/3 n^3))      getrs (solve, O(n^2) per right-hand side)
```

**Worked numbers.** n = 4096: LU costs ~ (2/3)*4096^3 ~ 4.6e10 flops; each additional right-hand side ~ 2*n^2 =
3.4e7 flops. So factor once, solve many.

Families: `cusolverDn` (dense: LU, QR, Cholesky, SVD, eigen), `cusolverSp` (sparse), `cusolverRf`
(refactorization). Newer 64-bit-index generic routines (`cusolverDnXgetrf`) exist; check docs.

**Trap: column-major.** cuBLAS/cuSOLVER follow Fortran order. Pass your row-major matrix and you silently solve
with the transpose. Always check `devInfo`: 0 = success, >0 = singular at that pivot, <0 = bad argument.

**Code:** `code/cusolver_lu.cu` (expected x = [1,1,1]).

---

## Lesson 9 - cuDNN and the frontend

**Intuition.** cuDNN supplies tuned forward/backward kernels for convolution, pooling, normalization, softmax,
RNN-ish ops, and (in recent versions) fused attention. Most people use it through PyTorch/TensorFlow/JAX and
never call it directly.

**Why convolution is a GEMM.** `im2col` unrolls each receptive field into a column so conv = matrix multiply.
For input (C=16, 64x64), kernel 3x3, 32 output channels: GEMM shape M = 32 (output channels), K = C*9 = 144, N = H*W = 4096.
FLOPs = 2*32*144*4096 ~ 3.8e7 per image. "Implicit GEMM" does this without materializing the unrolled matrix.

```
  input patches (144 x 4096)
  weights (32 x 144)  x  patches  =  output (32 x 4096)
```

**Many algorithms, one answer.** Direct, implicit GEMM, FFT-based, Winograd: different speed/memory trade-offs per
shape. `torch.backends.cudnn.benchmark = True` makes PyTorch time candidates once per shape and cache the winner;
good for fixed shapes, bad when shapes keep changing.

**Legacy vs graph API.** The old API exposes one function per op (`cudnnConvolutionForward`). The modern "graph"
API builds an *operation graph* (conv + bias + activation, attention...) and lets cuDNN choose and fuse engines;
the **cuDNN frontend** is the C++ (and Python) wrapper that makes that graph API usable. Check the cuDNN frontend
documentation for the current API; I do not give signatures here.

**Code:** `code/cudnn_via_pytorch.py` (checks conv against an im2col GEMM and shows benchmark mode).

---

## Lesson 10 - NCCL

**Intuition.** NCCL (say "nickel") provides collectives across GPUs: all-reduce, all-gather, reduce-scatter,
broadcast, reduce, plus send/recv. It discovers the topology (NVLink, NVSwitch, PCIe, InfiniBand) and picks ring
or tree algorithms.

**Collectives, 4 GPUs, each starting with a value.**

```
 AllReduce(sum)        GPU0:a  GPU1:b  GPU2:c  GPU3:d   ->  every GPU: a+b+c+d
 Broadcast(root=0)     GPU0:a  others:-                 ->  every GPU: a
 AllGather             a | b | c | d (one each)         ->  every GPU: [a b c d]
 ReduceScatter(sum)    each has [a_i b_i c_i d_i]       ->  GPU j has sum_i of chunk j
 Fact: AllReduce = ReduceScatter + AllGather
```

**Cost model (ring all-reduce).** With p GPUs and message size S bytes, each GPU sends and receives about
2*(p-1)/p * S bytes. Time ~ 2*(p-1)/p * S / B where B is per-link bandwidth (plus latency terms). Worked:
S = 1 GB of gradients, p = 8, B = 100 GB/s (illustrative): 2*(7/8)*1 GB = 1.75 GB / 100 GB/s = 17.5 ms.
Note the factor approaches 2 and is nearly independent of p, which is why data-parallel training scales.
Tensor-parallel inference all-reduces activations every layer, so link speed directly bounds token latency.

**Code:** `code/nccl_allreduce.cu`. Multi-process jobs use `ncclGetUniqueId` + `ncclCommInitRank`; the unique
id is shared via MPI or a framework. You normally reach NCCL through PyTorch `torch.distributed` with backend
"nccl".

---

## Lesson 11 - Data pipelines: nvJPEG, DALI, NPP, nvCOMP

**The problem.** A fast GPU starves if the CPU decodes JPEGs one at a time.

```
 CPU-only :  disk -> CPU decode -> CPU resize/augment -> H2D copy -> GPU train
 DALI     :  disk -> (CPU Huffman) -> GPU IDCT/resize/augment (stay on GPU) -> train
```

- **nvJPEG**: JPEG decode (C API). Some GPUs (e.g. A100/H100) also have a hardware JPEG engine; check the docs.
- **DALI**: pipeline framework (Python/C++) that wires decode, resize, crop, normalize and framework
  hand-off, with prefetching so loading overlaps compute. Uses nvJPEG inside.
- **NPP**: big C library of image/signal primitives (add, resize, filter, color convert). Names encode type,
  channels, and options: `nppiAddC_8u_C1RSfs` = add constant, 8-bit unsigned, 1 channel, ROI, scaled output.
  Pitched memory (`step` bytes per row) is the norm in image libraries; use `nppiMalloc_*` and `cudaMemcpy2D`.
- **nvCOMP**: batched GPU compression/decompression (LZ4, Snappy, Zstd, etc.). Win condition: data is *already
  on GPU* or storage is fast, so decompress at GPU bandwidth beats moving raw bytes over PCIe.

**Worked example (when compression pays).** PCIe link 25 GB/s (illustrative). Data compresses 2:1. Moving raw
10 GB = 0.4 s. Moving 5 GB compressed = 0.2 s + decompress on GPU (say at 100 GB/s output: 0.1 s) = 0.3 s,
a win only if decompression is faster than roughly the link rate. Plug in your own numbers.

**Code:** `code/npp_add_const.cu` (runnable skeleton), `code/dali_nvjpeg_nvcomp_sketches.md` (call sequences
only, because signatures are long and version-dependent).

---

## Lesson 12 - cuTENSOR

**Intuition.** An **Einstein-summation (einsum)** is a generalized matrix product: `C[i,j] = sum_k A[i,k] B[k,j]`.
Tensor contractions like `D[a,b,c] = sum_{d,e} A[a,d,e] B[d,e,b,c]` appear in physics, quantum chemistry and
some ML. cuTENSOR implements contraction, reduction and elementwise ops with arbitrary mode orders, avoiding you
writing permute + GEMM + permute.

```
 einsum "ade,debc->abc"
   permute A -> [a | d e]      (M x K)
   permute B -> [d e | b c]    (K x N)
   GEMM (M x K)(K x N)
   permute result -> [a b c]
 cuTENSOR picks/fuses these steps and tunes them
```

Worked: a=64, d=e=16, b=c=32: M=64, K=256, N=1024. FLOPs = 2*M*K*N = 2*64*256*1024 ~ 3.4e7.

Practical entry points: CuPy `einsum` and PyTorch `einsum` (which may use it depending on build/config; check
docs). Direct C use: see `code/dali_nvjpeg_nvcomp_sketches.md` for the call order; I did not write a full file
because the 2.x API has many descriptor/plan objects whose exact signatures I would not guess.

---

## Lesson 13 - RAPIDS and cuDF

**Intuition.** cuDF is a pandas-like DataFrame stored in GPU memory in Apache Arrow-style columnar layout
(each column a contiguous array plus a validity bitmask). Operations (filter, join, groupby, sort) run as GPU
kernels built on Thrust/CUB-like primitives.

```
 pandas:  rows scanned by CPU cores (tens)     cuDF: columns scanned by thousands of GPU threads
 Zero-change mode:  python -m cudf.pandas script.py   (falls back to pandas for unsupported ops)
```

Benefits show with large data (millions of rows+) and many operations that stay on GPU. Traps: host-device
transfer cost (`from_pandas`, `to_pandas`) can erase the gain; GPU memory is smaller than host RAM (unified
memory/spilling options exist, check docs); string-heavy and row-wise Python `apply` are slow paths.

Rule of thumb for transfer: moving 1 GB over a 25 GB/s link ~ 40 ms, so you want >> 40 ms of CPU work saved per
GB transferred.

Related RAPIDS libs: cuML (ML algorithms), cuGraph (graph analytics), cuSpatial, RMM (memory pool allocator).

**Code:** `code/rapids_cudf_demo.py`.

---

## Lesson 14 - Decision guide, linking, pitfalls

**Decision flow.**

```
 Is it dense GEMM / attention / conv?   -> cuBLAS/cuBLASLt/cuDNN/CUTLASS (or the framework)
 Is it sort/scan/reduce/select?         -> CUB (fast, explicit) or Thrust (quick to write)
 Mostly zeros?                          -> cuSPARSE
 Linear system / decomposition?         -> cuSOLVER
 Tabular data?                          -> cuDF
 Several GPUs need to exchange data?    -> NCCL
 Image/video decode?                    -> nvJPEG/DALI (NVDEC for video)
 None fit, or fusing several steps?     -> your own kernel (maybe with CUB block-level pieces)
```

**Linking cheat table.**

| Library | nvcc link flag |
|---|---|
| Thrust, CUB, libcu++ | none (header-only, ship with Toolkit) |
| cuRAND | `-lcurand` |
| cuFFT | `-lcufft` |
| cuSPARSE | `-lcusparse` |
| cuSOLVER | `-lcusolver` (+ `-lcublas`, `-lcusparse` for some paths) |
| cuBLAS | `-lcublas` |
| NPP | `-lnppc -lnppial ...` (split libs) |
| NCCL | `-lnccl` (separate install) |
| cuDNN, cuTENSOR, nvCOMP, DALI | separate downloads/packages; check install guides |

**Version and API pitfalls.**
- Match library versions to the CUDA Toolkit; mixing causes missing symbols at load time.
- Handles (`cublasHandle_t`, `cusparseHandle_t`, ...) are created once and reused; they are not free.
- Always bind a stream (`cublasSetStream`, `cufftSetStream`, ...) if you want overlap; default stream serializes.
- Check every status code. Libraries return error enums, not `cudaError_t` (hence separate `CKR/CS/NK` macros).
- Layouts: column-major (BLAS family) vs row-major (C/NumPy); pitched images (NPP).
- Workspace queries (CUB, cuSPARSE, cuSOLVER, cuFFT work areas) before the call.
- Determinism: atomics-based and some library algorithms are not bitwise reproducible between runs or GPUs.

**Honest scope.** This tour gives you a minimal example per library. Mastery of GEMM, attention, and inference
engines lives in other modules of this curriculum.

## Files in this module

| File | Covers |
|---|---|
| `code/thrust_cub_demo.cu` | Thrust, CUB |
| `code/libcudacxx_demo.cu` | libcu++ |
| `code/curand_pi.cu` | cuRAND host + device API |
| `code/cufft_demo.cu` | cuFFT |
| `code/cusparse_spmv.cu` | cuSPARSE |
| `code/cusolver_lu.cu` | cuSOLVER |
| `code/cudnn_via_pytorch.py` | cuDNN through PyTorch |
| `code/nccl_allreduce.cu` | NCCL |
| `code/npp_add_const.cu` | NPP |
| `code/rapids_cudf_demo.py` | cuDF, CuPy |
| `code/dali_nvjpeg_nvcomp_sketches.md` | DALI, nvJPEG, cuTENSOR, nvCOMP outlines |
| `exercises.md`, `cheatsheet.md` | practice and one-page recall |
