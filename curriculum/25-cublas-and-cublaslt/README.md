# Module 25 - cuBLAS and cuBLASLt: using NVIDIA's GEMM libraries (and beating nobody)

> **HONESTY NOTICE.** Nothing in this module was compiled or run in the environment where it was written (no GPU, no CUDA toolchain). All code in `code/` is **untested**. Each lesson gives the *expected behaviour and the reasoning* so you can check your results against it. Every number below is either a formula, a worked example from stated assumptions, or a clearly labelled **illustrative / typical range** - never a measured benchmark. API names are ones I am confident exist; where I am less sure (FP8 attributes, grouped GEMM) I say so and you must check the cuBLAS documentation for your CUDA version. When code and docs disagree, the docs win.

## Goal

By the end you can: call cuBLAS correctly from C/C++ without falling into the column-major trap; choose precisions and compute types; batch many small matmuls; use cuBLASLt for fused epilogues (bias, ReLU, GELU) and FP8; read heuristics and workspace; and measure your own kernels honestly against the library so you know how far from "good" they are.

## Prerequisites (repo examples)

| Need | Where |
|---|---|
| Kernels, grids, memory copies | 001 Vector Addition, 002 Matrix Addition |
| Tiled matmul, shared memory | 005 Tiled Matrix Multiply (your baseline in lesson 9) |
| Timing with events | 006 Timing With Events |
| Streams | 007 Streams (workspace + stream lessons) |
| Unified memory (optional) | 011 |

Also needed: an NVIDIA GPU, CUDA Toolkit (cuBLAS and cuBLASLt ship with it), `nvcc`. FP8 needs Ada (sm_89) or Hopper (sm_90) or newer.

**Time estimate:** 10-14 hours (about 1 hour reading + 1 hour hands-on per lesson, plus exercises).

## Lesson list

1. Why use a library: the "GEMM is the whole game" picture
2. Handles, status codes, and the column-major trap
3. `cublasSgemm` step by step (with the row-major trick)
4. `cublasGemmEx`: data types, compute types, tensor cores
5. Batched GEMM: strided, pointer-array, and grouped
6. cuBLASLt: the descriptor model
7. Epilogues and fusion
8. Heuristics, algorithms and workspace
9. FP8 matmul with scaling
10. Benchmarking honestly against your own kernels
11. Streams, graphs, determinism and pitfalls

Files: `code/01..07`, `exercises.md`, `cheatsheet.md`.

---

## Lesson 1 - Why a library? GEMM is the whole game

**Intuition.** GEMM (GEneral Matrix-Matrix multiply) computes `C = alpha * op(A) * op(B) + beta * C`. Neural-network layers, attention projections, MLPs: in a transformer, most of the arithmetic is GEMM. NVIDIA engineers have spent years tuning GEMM per GPU generation (tile shapes, software pipelining, tensor-core instructions, split-K, etc.). You, with example 005, wrote the first rung of that ladder.

```
 Your 005 kernel                                  cuBLAS / cuBLASLt
 -------------------                              ----------------------------------------
 global -> shared tile -> FMA                     global -> shared (async copy, multi-stage)
 CUDA cores only                                  -> registers -> TENSOR CORES (mma)
 one fixed tile size                              many tile shapes, picked per problem
 no epilogue fusion                               fused bias/activation/scaling
```

**What the hardware does.** An SM has CUDA cores (scalar FP32 FMA) and tensor cores (small matrix-multiply-accumulate units, e.g. 16x8x16 fragments for half precision). Tensor cores have far higher peak throughput than CUDA cores for FP16/BF16/TF32/FP8, which is why library GEMMs on those types dwarf a FP32 hand-written kernel.

**Cost model.** A GEMM of sizes M x K times K x N does `2*M*N*K` floating-point operations (one multiply + one add per multiply-accumulate). It reads `M*K + K*N` elements and writes `M*N`. Arithmetic intensity (FLOPs per byte moved), FP32 (4 B), square n:

```
FLOPs = 2 n^3          bytes (ideal, each matrix touched once) = 3 n^2 * 4 = 12 n^2
intensity = 2n^3 / 12n^2 = n/6 FLOP/B      n=4096 -> ~683 FLOP/B   (very compute-bound)
n = 64   -> ~10.7 FLOP/B     (small: likely memory/latency-bound)
```
Worked: n=4096 -> 2*4096^3 = 1.374e11 FLOPs (137 GFLOP). On a hypothetical GPU with 50 TFLOP/s achievable, that takes 137e9/50e12 = 2.7 ms. (The 50 is an assumption to show the arithmetic, not a spec.)

**Rule of thumb:** *never ship a hand-written GEMM where cuBLAS works*. Write your own kernels to learn, or when you need a fusion no library offers (then look at CUTLASS, covered in a later module).

---

## Lesson 2 - Handles, status codes, and the column-major trap

**Intuition.** cuBLAS follows Fortran/BLAS conventions: matrices are stored **column-major** (columns contiguous). C arrays are **row-major**. That mismatch causes the number-one cuBLAS bug: "my result is the transpose / garbage".

**Handle.** `cublasHandle_t h; cublasCreate(&h);` creates a context holding the stream, math mode, workspace and pointer-mode settings. Create once, reuse; creation is expensive (it can allocate memory and load kernels). One handle per host thread is the safe pattern. `cublasDestroy(h)` at the end. Attach a stream with `cublasSetStream(h, stream)`.

**Status.** Every call returns `cublasStatus_t`; compare with `CUBLAS_STATUS_SUCCESS`. Wrap in a macro (see `code/common.h`). Kernel launches are asynchronous, so an error may surface later at a sync - sync while debugging.

**Diagram: the same bytes, two readings**

```
memory (6 floats):  [ 1  2  3  4  5  6 ]

read as ROW-major 2x3 (C):      read as COLUMN-major 2x3 (cuBLAS, ld=2):
   | 1 2 3 |                       | 1 3 5 |
   | 4 5 6 |                       | 2 4 6 |

Element (i,j):   row-major  -> p[i*ncols + j]      column-major -> p[i + j*ld]
```
`ld` = *leading dimension* = distance in elements between the start of consecutive columns (>= number of rows). It lets you address a sub-matrix of a bigger matrix.

**The trick.** For row-major `C = A * B`, a row-major buffer *is* the column-major transpose. Since `C^T = B^T * A^T`, call cuBLAS with **B first, A second, and swap M and N**; no data is moved:

```
cublasSgemm(h, N, N,  n, m, k,  &alpha,  B, ldb=n,  A, lda=k,  &beta,  C, ldc=n);
              ^^^^   ^^^^^          ^^^^^^^^^^^^^^^^
        no transposes  (m,n swapped)   operands swapped
```
Worked 3x4 example (M=3,N=4,K=5): cuBLAS "m"=N=4, "n"=M=3, "k"=5; ld's are 4 (B, row length N), 5 (A, row length K), 4 (C). `code/01_sgemm_colmajor.cu` checks this against a CPU loop and also shows the explicit-transpose version (which yields a column-major C).

| You have | You want | Call (m,n,k as cuBLAS sees them) | lda / ldb / ldc |
|---|---|---|---|
| row-major A (MxK), B (KxN) | row-major C (MxN) | swap operands: pass B then A ; m=N, n=M, k=K | first-passed (B) ld=N, second-passed (A) ld=K, C ld=N |
| column-major everything | column-major C | normal order | rows of each matrix |

---

## Lesson 3 - `cublasSgemm` step by step

Signature (single precision, v2 API from `cublas_v2.h`):

```
cublasStatus_t cublasSgemm(cublasHandle_t handle,
    cublasOperation_t transa, cublasOperation_t transb,
    int m, int n, int k,
    const float* alpha, const float* A, int lda,
                        const float* B, int ldb,
    const float* beta,        float* C, int ldc);
```
Meaning: `C(m x n) = alpha * op(A)(m x k) * op(B)(k x n) + beta * C`. `op` is `CUBLAS_OP_N` (as-is), `CUBLAS_OP_T` (transpose), or `CUBLAS_OP_C` (conjugate transpose, only meaningful for complex).

Rules to memorise:
1. `lda` is for the matrix **as stored** (before op). If A is stored `k x m` and you pass `OP_T`, `lda >= k`.
2. `alpha`/`beta` are by pointer; by default **host** pointers (`cublasSetPointerMode` changes that to device pointers).
3. `beta = 0` means C is not read (NaNs in uninitialised C won't propagate); `beta = 1` accumulates.
4. Dimensions are 32-bit `int` in this API; sizes beyond ~2^31 elements per dimension/ld need the `_64` API variants in newer toolkits (check docs).
5. The call is **asynchronous** w.r.t. the host.

**Free fusion**: `alpha` can carry a scale such as `1/sqrt(d)` for attention (used in `code/03`).

**Expected behaviour** of `code/01`: both printed errors ~0 (inputs are small integers, so FP32 sums are exact and 0 is plausible), and a TFLOP/s line you compare with your example 005 kernel (typically many times faster; the ratio depends on the GPU).

---

## Lesson 4 - `cublasGemmEx`: data types, compute types, tensor cores

**Intuition.** Three independent choices: the *storage type* of A, B, C (memory cost), the *compute type* (how the multiply-accumulate is done), and the *algorithm*. Lower-precision storage halves bandwidth and unlocks tensor cores; accumulating in FP32 keeps sums accurate.

```
cublasGemmEx(h, transa, transb, m, n, k,
             &alpha, A, Atype, lda,
                     B, Btype, ldb,
             &beta,  C, Ctype, ldc,
             computeType, algo);
```
`Atype`... are `cudaDataType` (e.g. `CUDA_R_32F`, `CUDA_R_16F`, `CUDA_R_16BF`, `CUDA_R_8I`). `computeType` is `cublasComputeType_t`; `algo` is normally `CUBLAS_GEMM_DEFAULT` (legacy `*_TENSOR_OP` values exist but default lets the library use tensor cores).

| Storage | Compute type | What happens | Typical use |
|---|---|---|---|
| FP32 | `CUBLAS_COMPUTE_32F` | true FP32 on CUDA cores | reference, scientific |
| FP32 | `CUBLAS_COMPUTE_32F_FAST_TF32` | inputs rounded to TF32 (10-bit mantissa), FP32 accumulate, tensor cores (Ampere+) | drop-in speedup, small accuracy loss |
| FP16 | `CUBLAS_COMPUTE_32F` | FP16 in/out, FP32 accumulate | standard mixed precision |
| BF16 | `CUBLAS_COMPUTE_32F` | BF16 (8-bit exponent) in/out, FP32 accumulate | training/LLMs |
| INT8 | `CUBLAS_COMPUTE_32I` | integer GEMM, int32 accumulate | quantised inference (shape/alignment limits - check docs) |

With `CUBLAS_COMPUTE_32F`, `alpha`/`beta` are `float`. (For compute type 16F they'd be half; avoid it unless you know why.)

**Number formats at a glance**

```
FP32   1 sign | 8 exp | 23 mantissa
TF32   1 | 8 | 10        (stored in 32 bits, tensor core uses 10 mantissa bits)
FP16   1 | 5 | 10        range ~6e-5..65504
BF16   1 | 8 | 7         same range as FP32, coarse
FP8 E4M3  1|4|3  max 448      FP8 E5M2  1|5|2  max 57344
```

**Worked memory example:** a 4096x4096 matrix is 16.8M elements: 67 MB in FP32, 33.5 MB in FP16/BF16, 16.8 MB in FP8.

**Alignment:** tensor-core paths prefer dimensions and pointers aligned (multiples of 8 for FP16, 16 for FP8, pointers 16-byte aligned). Misaligned shapes can silently fall to slower kernels. Pad to multiples of 8/16.

**Expected from `code/02`:** FP32 slowest; TF32/FP16/BF16 faster on tensor-core GPUs. Error vs FP32 reference: illustrative ~1e-4..1e-3 mean relative for TF32, larger for half types. Note BF16 error > FP16 error for the same data (fewer mantissa bits) but BF16 never overflows where FP32 wouldn't.

---

## Lesson 5 - Batched GEMM: strided, pointer-array, grouped

**Intuition.** Attention computes many small independent matmuls (one per head per sequence). Launching each separately wastes time on launch overhead and leaves SMs idle. Batched GEMM does them in one launch.

```
Strided-batched:   A_b = A + b*strideA   (regular layout, no pointer arrays)
Pointer-array:     A_b = Aarray[b]       (any addresses, array lives in device memory)
Grouped:           several groups, each group has its own m,n,k  (irregular shapes; newer cuBLAS)

 loop of GEMMs:   [launch][gap][launch][gap][launch]...   SMs half empty for each small GEMM
 batched:         [one launch: all matrices tiled across all SMs]
```

Signatures (names/arg order from cuBLAS docs; strides are in **elements**, `long long int`):

```
cublasSgemmStridedBatched(h, ta, tb, m,n,k, &alpha, A, lda, strideA, B, ldb, strideB,
                          &beta, C, ldc, strideC, batchCount);
cublasGemmStridedBatchedEx(... same + data types, computeType, algo ...);
cublasSgemmBatched(h, ta, tb, m,n,k, &alpha, const float* const Aarray[], lda,
                   const float* const Barray[], ldb, &beta, float* const Carray[], ldc, batchCount);
```
`Aarray` etc. must be **device** pointers to arrays of device pointers. `cublasGemmBatchedEx` is the typed version. **Grouped** GEMM is `cublasGemmGroupedBatchedEx` in recent cuBLAS (12.5 era, as I recall) - verify the signature and availability in your toolkit's docs; this module does not ship code for it for that reason.

**Worked attention example** (`code/03`): batch*heads = 256, T=128, D=64. Per head: scores = 2*128*128*64 = 2.1 MFLOP; all 256: 537 MFLOP. At 20 TFLOP/s that is 27 microseconds - the same order as a few kernel launches (a launch costs on the order of microseconds). So looping 256 launches can cost several times the useful work. Expected: batched much faster than loop (illustrative: several x).

**Wrong-stride bug:** strideA must equal the element distance between matrices; a stride of `m*k` for packed matrices. A stride of 0 broadcasts the same matrix (handy for shared weights: strideB = 0).

---

## Lesson 6 - cuBLASLt: the descriptor model

**Intuition.** cuBLASLt ("Lt" = light-weight) is a lower-level, flexible GEMM API: you *describe* the problem with objects, ask a heuristic for algorithms, then run one. It exposes epilogues, FP8, layouts, workspace control and algorithm selection that `cublasGemmEx` hides.

```
cublasLtHandle_t  --create-->  lt
        |
   MatmulDesc ("what op": compute type, transposes, epilogue, scale pointers)
   MatrixLayout A, B, C, D ("what data": type, rows, cols, ld, order, batch)
   MatmulPreference ("limits": max workspace, alignment)
        |
   cublasLtMatmulAlgoGetHeuristic  -->  list of candidate algos (with workspace needs)
        |
   cublasLtMatmul(lt, desc, &alpha, A,Adesc, B,Bdesc, &beta, C,Cdesc, D,Ddesc, &algo, ws, wsSize, stream)
```
Note the separate **C and D**: `D = alpha*op(A)op(B) + beta*C`. D may alias C (in-place) in many configs.

Creation calls (real names): `cublasLtCreate`, `cublasLtMatmulDescCreate(&desc, computeType, scaleType)`, `cublasLtMatmulDescSetAttribute(desc, ATTR, &value, sizeof(value))`, `cublasLtMatrixLayoutCreate(&layout, dataType, rows, cols, ld)`, `cublasLtMatmulPreferenceCreate`. Destroy each with the matching `...Destroy`. Descriptors are cheap-ish to build but create them **once per problem shape**, not per call.

Common attributes: `CUBLASLT_MATMUL_DESC_TRANSA/TRANSB`, `..._EPILOGUE`, `..._BIAS_POINTER`, `..._A_SCALE_POINTER`, `..._B_SCALE_POINTER`; layout attributes: `CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT`, `..._STRIDED_BATCH_OFFSET`, `..._ORDER`.

Layouts default to column-major. The same row-major trick applies (swap A/B) unless you set the order attribute and the config supports it.

---

## Lesson 7 - Epilogues and fusion

**Intuition.** After the accumulator tile is finished in registers, applying bias/activation right there costs almost nothing, versus writing D to HBM and launching another kernel that reads it back.

```
UNFUSED:  GEMM -> D (write MxN) -> kernel: read D, +bias, relu, write D (read MxN, write MxN)
FUSED:    GEMM + (bias, relu applied in registers) -> D (write MxN once)
          saves: 1 launch and 2*M*N*bytes of HBM traffic
```
Worked: M=N=4096 FP16 -> M*N*2 B = 33.5 MB. Unfused extra traffic: read 33.5 + write 33.5 = 67 MB. At a hypothetical 1 TB/s HBM that's 67 microseconds extra, versus the GEMM itself at e.g. 137 GFLOP / 200 TFLOP/s = 0.69 ms. So fusion saves ~10% here (assumed hardware numbers); the saving is **proportionally larger when K is small** (GEMM cheap, epilogue traffic the same). This is why fusion matters for skinny/decode shapes.

Epilogue enum `cublasLtEpilogue_t` values (real): `CUBLASLT_EPILOGUE_DEFAULT`, `CUBLASLT_EPILOGUE_RELU`, `CUBLASLT_EPILOGUE_BIAS`, `CUBLASLT_EPILOGUE_RELU_BIAS`, `CUBLASLT_EPILOGUE_GELU`, `CUBLASLT_EPILOGUE_GELU_BIAS`. Variants with `_AUX` save pre-activation data for backward passes; others add dBias/dGELU for gradients. Support depends on data types and GPU - **the heuristic returning 0 algorithms is how you learn a combo is unsupported**.

Bias vector: length = number of rows of D (m), broadcast across columns, set via `CUBLASLT_MATMUL_DESC_BIAS_POINTER`; its data type defaults to match D's (there's an attribute to override - see docs).

Mapping to a typical linear layer: in PyTorch `y = x W^T + b` with `x:[tokens,in]`, row-major. In column-major thinking: `y^T[out,tokens] = W[out,in] * x^T[in,tokens] + b[out]` - bias per *row* of the column-major product, exactly what `BIAS` supports. This is the classic reason frameworks use Lt with the swapped layout. (Because a row-major `W[out,in]` reads as a column-major `[in,out]` matrix, real code sets `TRANSA=CUBLAS_OP_T` on it; `code/04` sidesteps this by using column-major inputs.)

`code/04` fuses bias+ReLU on FP16 and times it against GEMM + separate kernel. **Expected:** fused faster; speedup grows as K shrinks.

---

## Lesson 8 - Heuristics, algorithms and workspace

**Intuition.** For the same GEMM there are dozens of algorithms: different tile shapes (e.g. 128x256, 64x64), pipeline stages, split-K (split the K reduction over several thread blocks, then reduce), swizzling. Which is fastest depends on M,N,K, GPU, and available workspace.

```
small M*N, huge K   ->  few output tiles, SMs idle  ->  split-K (needs WORKSPACE to hold partials)
big M,N             ->  many tiles, big tile shape, no split-K needed
```
**Waves.** A GPU with S SMs runs `S * (blocks per SM)` thread blocks at once. If your tile count is 1.1 times that capacity you get a second, nearly empty "wave" - **wave quantisation**. Worked: 132 SMs, 1 CTA/SM, 144 tiles -> 2 waves, utilisation = 144/(2*132) = 55%. `cublasLtMatmulHeuristicResult_t.wavesCount` reports this fractional wave count (fractional part near 0 or 1 is good; e.g. 1.05 is bad).

**Workspace.** Scratch GPU memory some algorithms need (split-K partials, etc.). You allocate it and pass pointer + size. Set the max you allow with `CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES` (a `uint64_t`/`size_t`). The heuristic filters out candidates needing more. Guidelines (heuristic, not rules): tens of MiB is a common choice; allocate once and reuse across calls (never `cudaMalloc` per call - it can synchronise). One workspace per concurrent stream. With the plain cuBLAS API you can supply one via `cublasSetWorkspace` (newer toolkits - check docs).

**Heuristic vs autotune.** `cublasLtMatmulAlgoGetHeuristic(lt, desc, A,B,C,D layouts, pref, requestedCount, results[], &returned)` returns candidates ranked by *predicted* performance. Frameworks call it once per shape and **cache** the result. If you need the last few percent: time the top N candidates (`code/06`) and keep the winner - it's a few lines of code and results vary by a few to tens of percent (illustrative). Algorithms can also be enumerated with `cublasLtMatmulAlgoGetIds` and configured via `cublasLtMatmulAlgoInit/ConfigSetAttribute` (advanced; read docs).

Check `result.state == CUBLAS_STATUS_SUCCESS` before use if you inspect results manually; `returnedResults` can be less than requested, or 0.

---

## Lesson 9 - FP8 matmul with scaling

**Intuition.** FP8 has so few values that raw tensors overflow or underflow, so each tensor carries a **scale**: store `q = fp8(x * s)`, and multiply the result back by `1/(sa*sb)`. cuBLASLt applies per-tensor scale pointers in the epilogue.

```
real x (FP32/BF16) --* s_x--> clamp/round to E4M3 --> FP8 tensor
FP8 A , FP8 B --tensor core, FP32 accumulate--> acc --* a_scale * b_scale--> (+C, epilogue) --> D (BF16/FP16 or FP8)
```
| Format | Bits e/m | Max (approx) | Typical role |
|---|---|---|---|
| E4M3 (`CUDA_R_8F_E4M3`) | 4 / 3 | 448 | weights, activations (more precision) |
| E5M2 (`CUDA_R_8F_E5M2`) | 5 / 2 | 57344 | gradients (more range) |

What I am confident about: FP8 matmul exists in cuBLASLt from CUDA 11.8 on Ada/Hopper; inputs use scale pointers `CUBLASLT_MATMUL_DESC_A_SCALE_POINTER` / `B_SCALE_POINTER` (device FP32), compute type `CUBLAS_COMPUTE_32F`; there are also `C_SCALE`, `D_SCALE` and an `AMAX_D_POINTER` attribute for writing FP8 outputs with delayed scaling. Also, E5M2 x E5M2 is not supported (at least one operand must be E4M3). Layout restrictions (A transposed / B not, i.e. "TN"; dims multiple of 16) are as I remember them; **verify** in the docs for your version, as newer releases relax some. There is also an attribute for fast accumulation (`CUBLASLT_MATMUL_DESC_FAST_ACCUM`) trading accuracy for speed - check docs. Newer toolkits add block-scaled formats (e.g. MXFP8/NVFP4 on Blackwell); they are out of scope here, check docs.

Worked quantisation: values in [-1, 1], choose s = 224 -> range [-224, 224] inside E4M3's 448. Relative rounding error of E4M3 is up to about 2^-4 = 6% per element (3 mantissa bits), but averaging over K terms usually leaves smaller error in the dot product (illustrative: ~1-5% typical in `code/05`).

**Expected from `code/05`:** on sm_90 faster than BF16 at large shapes (peak ratio is nominally 2x; real ratio less). On unsupported GPUs, heuristic returns 0 and the program says so.

---

## Lesson 10 - Benchmarking honestly against your own kernels

**Why.** Your kernel's number means nothing without a baseline. Library = the reference ceiling for GEMM.

Checklist:
1. **Warm up** (first call loads kernels, initialises handles) - discard 5-10 runs.
2. **Event timing** around many iterations, divide (`time_ms` in `common.h`).
3. **Same math**: same data type, same accumulate; compare TF32 library to FP32 kernel and you're measuring tensor cores, not your skill. For fairness report FP32-vs-FP32 (`CUBLAS_COMPUTE_32F`, TF32 off) *and* the tensor-core path.
4. **Verify correctness first** (max abs error), tolerance scaled by K and type.
5. **Report TFLOP/s = 2MNK / time** and **percent of peak** from the GPU's datasheet (look it up; don't guess). A sustained clock below boost, power throttling and thermal effects mean 100% is unreachable; good GEMMs often reach a large fraction (illustrative: 70-90% of marketing peak on large shapes).
6. **Sweep shapes**: powers of two vs awkward (e.g. 4095, 4097). Also LLM shapes: tall-skinny decode (M=1..64 tokens) are *memory-bound*: bytes ~ `K*N*bytes_per_weight`, time ~ bytes/bandwidth, not FLOPs.
7. Lock clocks / `nvidia-smi` to monitor (need privileges; mention in report if not).

**Worked decode example (formula-only):** weight 4096x4096 BF16 = 33.5 MB. Batch of 1 token: FLOPs = 2*4096*4096 = 33.5 MFLOP (tiny), bytes ~33.5 MB. On a hypothetical 1 TB/s memory system time >= 33.5 MB / 1 TB/s = 33.5 microseconds regardless of tensor cores. FP8 weights halve it. This is the foundation of "quantise weights for decode" in LLM inference.

`code/06` times: your tiled kernel, `cublasSgemm`, and each Lt candidate at several workspace limits. `code/07` shows PyTorch hitting the same libraries.

**Expected:** own kernel well below cuBLAS (typical: a tiled-shared-memory FP32 kernel reaches a modest fraction; exact ratio GPU-dependent). Don't be discouraged; the purpose is knowing the gap, then studying what closes it (register tiling, vectorised loads, double buffering, tensor cores) in the kernel-optimisation modules.

---

## Lesson 11 - Streams, graphs, determinism and pitfalls

- **Streams:** `cublasSetStream(h, s)` makes subsequent calls run on `s` (like example 007). Use one handle per stream/thread, or serialise. A shared workspace across concurrent streams is a race.
- **CUDA graphs:** cuBLAS/Lt calls can be captured in graphs (given a fixed workspace you allocated beforehand - no allocation during capture). Details: consult docs.
- **Determinism:** results can differ run to run for some algorithms (split-K with atomics; multi-stream workspace). Different algorithms sum in different orders -> tiny differences; never compare floats with `==`.
- **Pointer mode:** device pointer mode for alpha/beta lets scales come from GPU memory (needed for graph capture with changing scales).
- **Pitfalls table**

| Symptom | Likely cause |
|---|---|
| Result looks transposed/garbled | column-major trap (lesson 2) |
| `CUBLAS_STATUS_INVALID_VALUE` | wrong `ld` (< rows), negative dims, null pointer |
| Heuristic returns 0 algos | unsupported type/epilogue/layout combo, workspace too small, bad alignment |
| Slow with odd sizes | misaligned dims, use multiples of 8/16 |
| Half result `inf` | FP16 overflow (>65504): use BF16 or scale |
| Sporadic crash/wrong with threads | sharing a handle/workspace across threads |
| Timing wildly fast | forgot to sync before stopping the timer (event sync required) |

- **When not to use Lt directly:** most users should use PyTorch (`torch.matmul`, `torch.nn.functional.linear`, which dispatch into cuBLAS/cuBLASLt) and drop to Lt only when building a C++ engine. Next stop for custom fused GEMMs: CUTLASS and Triton (other modules).

---

## Reading list (titles only; find them via NVIDIA documentation)

- "cuBLAS Library User Guide" (NVIDIA CUDA Toolkit documentation) - the authority for every signature here.
- "cuBLASLt" sections of that guide (matmul descriptors, epilogues, FP8).
- "CUDA C++ Programming Guide" - matrix multiply and tensor-core (WMMA) sections.
- "FP8 Formats for Deep Learning" (Micikevicius et al.) - E4M3/E5M2 definitions.

## Self-assessment before moving on
Complete `exercises.md`, then check `cheatsheet.md` from memory.
