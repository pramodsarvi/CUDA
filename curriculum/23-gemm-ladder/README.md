# Module 23 — The GEMM Ladder: from a 10-line kernel to (almost) cuBLAS

> **HONESTY NOTICE.** Nothing in this module was compiled or run when it was written (no GPU/nvcc was available). The code is carefully reasoned but **UNTESTED**. Every file says so in its header. Where I give performance, I give *formulas* or *clearly labelled typical ranges*, never invented measurements. If a build fails, treat it as a learning exercise, check the CUDA docs for the exact signature, and fix it — then tell yourself what the compiler error taught you. API names I am less than certain about are flagged "check the docs".

## Goal

After this module you will be able to:

1. Define GEMM (General Matrix Multiply) and compute its FLOPs and minimum memory traffic by hand.
2. Use the **roofline model** to predict whether a kernel is limited by memory or by arithmetic.
3. Write, read and profile eight progressively faster FP32 GEMM kernels, understanding *why* each step helps: naive → coalesced → shared-memory tiled → 1D register blocking → 2D register blocking → vectorised → double-buffered → warp-tiled.
4. Benchmark your kernels against **cuBLAS** and explain the remaining gap.
5. Understand what Tensor Cores add and where CUTLASS/cuBLASLt (modules 25, 26) pick up.

## Why GEMM?

GEMM is the engine of deep learning. A transformer layer is mostly GEMMs: the Q/K/V/O projections, the MLP up/down projections, the LM head. **LLM prefill is GEMM-bound; LLM decode is (mostly) GEMV/memory-bound** — a distinction this module's roofline lesson makes precise. Learning to optimise GEMM teaches almost every GPU optimisation idea (coalescing, tiling, reuse, occupancy, latency hiding, vectorisation) in one place.

## Prerequisites (repo examples)

| Need | Where | Why |
|---|---|---|
| Launch config, threads/blocks, memory copies | `001-Vector-Addition`, `002-Matrix-Addition` | indexing 2D data |
| Shared memory + `__syncthreads` | `005-Tiled-Matrix-Multiply` | the Step 3 idea, already seen once |
| Timing with events | `006-Timing-With-Events` | how we benchmark |
| Coalescing / shared-memory bank conflicts | `014-Matrix-Transpose` | Steps 2 and 7 |
| Warps and shuffles | `012-Warp-Shuffle` | Step 8 "warp as a unit" |
| Reduction/scan thinking | `004-Reduction-Sum`, `009-Prefix-Scan` | parallel-pattern vocabulary |
| Profiling/roofline background (optional, parallel) | module `20-profiling-and-roofline` in this curriculum | deeper Nsight Compute use |

Software: a CUDA Toolkit (nvcc + cuBLAS), an NVIDIA GPU. Step 7 (`cp.async`) needs compute capability ≥ 8.0 (Ampere or newer); everything else runs on ≥ 7.0 or so. `wmma_gemm.cu` needs ≥ 7.0.

## Time estimate

About **12–18 hours** total: ~4 h reading, ~6 h typing/building the kernels yourself (strongly recommended over copy-paste), ~4 h profiling and exercises. Lessons 1–4 can be done in one weekend.

## Lesson list

0. Setup: what GEMM is, row-major layout, how to build and read the benchmark
1. The roofline: why GEMM can be fast, and what "fast" means
2. Step 1 — Naive kernel
3. Step 2 — Memory coalescing
4. Step 3 — Shared-memory tiling
5. Step 4 — 1D register blocking (thread tiling)
6. Step 5 — 2D register blocking (outer products)
7. Step 6 — Vectorised loads/stores (`float4`) and transposed tiles
8. Step 7 — Double buffering and `cp.async`
9. Step 8 — Warp tiling
10. Comparing with cuBLAS; profiling with Nsight Compute
11. Beyond FP32: Tensor Cores, TF32/FP16, `wmma`, and the road to CUTLASS

Files: `code/` (all kernels, benchmark, cuBLAS baseline, WMMA kernel, roofline calculator), `exercises.md`, `cheatsheet.md`.

---

## Lesson 0 — Setup: what we are computing

### Intuition
GEMM computes **C = α·A·B + β·C**. A is an M×K matrix, B is K×N, C is M×N. Each output element is a dot product of one row of A with one column of B. There are M·N outputs and each takes K multiply-adds.

```
            K                    N                    N
      +-----------+        +-----------+        +-----------+
      |  row i -> | M      |     |     | K      |           | M
 A    |-----------|   x  B |     | col |     =  C     C[i][j]
      |           |        |     | j   |        |           |
      +-----------+        +-----+-----+        +-----------+
   C[i][j] = sum over k of A[i][k] * B[k][j]
```

### Cost model
- **FLOPs** = 2·M·N·K (a multiply and an add per (i,j,k) triple). *Worked:* M=N=K=4096 → 2·4096³ = 1.374×10¹¹ = **137.4 GFLOP**.
- An **FMA** (fused multiply-add) does `a*b+c` in one instruction and counts as 2 FLOPs. GPU peak FP32 numbers assume every CUDA core does one FMA per cycle: peak = (#FP32 lanes) × 2 × clock. Your datasheet's number is that product.
- **Minimum memory traffic** (read A, read B, write C once, FP32 = 4 bytes): 4·(MK + KN + MN) = 4·3·4096² = **201 MB**.
- **Arithmetic intensity** (AI) = FLOPs / bytes = 1.374×10¹¹ / 2.01×10⁸ ≈ **683 FLOP/byte** for the ideal. This large number is the whole reason GEMM *can* be compute-bound: the math grows as N³ but the data as N².

### Row-major layout, a definition you must own
A **row-major** matrix with row length L stores element (r, c) at `ptr[r*L + c]`: elements of one row are adjacent in memory. All kernels here use row-major. **cuBLAS is column-major** (Fortran heritage). The trick: a row-major matrix read as column-major is its transpose, and (A·B)ᵀ = Bᵀ·Aᵀ. So to get row-major C = A·B you call cuBLAS with the operands swapped (B first, then A) and dimensions (N, M, K). `common.cuh::cublas_sgemm_rowmajor` does exactly this. Exercise 2 asks you to verify it by hand.

### Code
`code/common.cuh` (error macros, timers, cuBLAS wrapper, error metric) and `code/gemm_bench.cu` (runs the whole ladder).

```bash
cd code
nvcc -O3 -std=c++17 -arch=sm_80 gemm_bench.cu -o gemm_bench -lcublas   # change sm_80 to your GPU
./gemm_bench 2048
```
`-arch=sm_XX`: the compute capability of your GPU (look it up in NVIDIA's CUDA GPUs table, or run `nvidia-smi --query-gpu=compute_cap --format=csv`). The benchmark requires size to be a multiple of 128 — the kernels deliberately have **no edge handling** to keep them readable (Exercise 7 adds it).

---

## Lesson 1 — The roofline model

### Intuition
A kernel does two things: move bytes and do math. Whichever takes longer is the bottleneck. The roofline model draws this as a graph: x-axis = arithmetic intensity (FLOP per byte moved), y-axis = achievable FLOP/s.

```
 achievable
 FLOP/s
    ^                       peak compute  ______________________  <- the "roof" (flat)
    |                                    /
    |                                   /
    |                       slope = memory bandwidth
    |                                 /
    |              memory-bound      /     compute-bound
    |                  region      /          region
    |                             /
    +----------------------------+-----------------------------> AI (FLOP/byte)
                                 ridge point = peak_FLOPs / peak_bandwidth
```

Attainable performance = **min( peak_FLOPs , AI × bandwidth )**.

### Cost model with worked numbers (HYPOTHETICAL GPU — substitute yours)
Suppose FP32 peak = 30 TFLOP/s and DRAM bandwidth = 900 GB/s. Ridge point = 30×10¹² / 900×10⁹ ≈ **33 FLOP/byte**. Anything below ~33 FLOP/B is memory-bound on this device.

Global-memory traffic for a 4096³ FP32 GEMM, by scheme (ignoring caches; `code/roofline.py` computes this table for your numbers):

| Scheme | Bytes (formula) | AI (FLOP/B) | Ceiling on the hypothetical GPU |
|---|---|---|---|
| Ideal (each matrix once) | 12·S² | ≈ 683 | compute roof (30) |
| Naive (each thread streams its row of A and column of B) | ≈ 8·S³ | **0.25** | 0.25×900 GB/s = **0.225 TFLOP/s** |
| Smem tile 32×32 | ≈ 8·S³/32 | 8 | 7.2 TFLOP/s |
| Block tile 128×128 | ≈ 8·S³/128 | 32 | 28.8 TFLOP/s (≈ at the ridge) |

The general rule: with a block tile of BM×BN (and a k-slab of any depth), global bytes ≈ 4·M·N·K·(1/BM + 1/BN), so **AI ≈ 2/(4(1/BM+1/BN)) = BM·BN/(2(BM+BN))** FLOP/B. For BM=BN=T this is T/4. Bigger tiles → higher AI → closer to the compute roof. This single formula motivates the whole ladder: *every step is a way to reuse each loaded byte more times.*

> **Caveat.** Real GPUs have an L2 cache that rescues the naive kernel partially, so real naive performance is better than the 0.25-AI ceiling suggests (but still terrible). The roofline is a *model*: use it to build intuition and to decide *which wall you are hitting*, then confirm with a profiler.

### The second roofline: shared memory and registers
After global traffic is tamed, the next ceiling is shared-memory bandwidth, and then instruction issue. Count **shared-memory loads per FMA** for a thread:

| Step | Thread tile | Smem loads per k-step | FMAs per k-step | Loads/FMA |
|---|---|---|---|---|
| 3 | 1×1 | 2 | 1 | **2.0** |
| 4 | 8×1 | 8 + 1 = 9 | 8 | 1.125 |
| 5 | 8×8 | 8 + 8 = 16 | 64 | **0.25** |

For a (TM×TN) tile: loads/FMA = (TM+TN)/(TM·TN). Shared memory can feed only a limited number of loads per cycle per SM, FMA units far more; so you want this ratio small. That is Steps 4–5.

### LLM tie-in
For decode (batch 1) each weight is used for exactly one multiply-add → AI ≈ 1 FLOP/B in FP16 (2 FLOPs per 2-byte weight) — deep in the memory-bound region. That is why decode speed is set by memory bandwidth and why batching, quantisation and KV-cache layout matter more than raw FLOPs. Prefill with thousands of tokens is a true GEMM and sits near the compute roof.

---

## Lesson 2 — Step 1: the naive kernel

### Intuition
One thread = one element of C. Each thread loops over K, reading a row of A and a column of B straight from global memory.

```
 grid of blocks (each 32x32 threads)           one thread (row r, col c)
 +----+----+----+                              for k in 0..K-1:
 |blk |blk |blk |  each thread -> 1 C element       acc += A[r][k] * B[k][c]
 +----+----+----+                              C[r][c] = acc
```

### What the hardware does (callout)
Threads execute in **warps** of 32 consecutive threads (consecutive `threadIdx.x`, row-major over the block) in lockstep. When a warp issues a load, the hardware **coalesces** the 32 addresses into as few 32-byte sectors / 128-byte lines as possible. 32 lanes reading 32 consecutive floats = 1 line = efficient. 32 lanes reading addresses K×4 bytes apart = up to 32 separate lines = 32× the memory traffic for the same useful data.

In `step1_naive.cuh::sgemm_naive`, `threadIdx.x` indexes the **row**. So at step k, lane ℓ reads `A[(base+ℓ)*K + k]` — addresses 4K bytes apart: **uncoalesced**. B is read at `B[k*N + col]`, the same for all lanes (a *broadcast*, cheap). Writes to C are strided by N: uncoalesced.

### Cost
FLOPs: 2·M·N·K. Global loads: 2·M·N·K floats (every FMA fetches two operands). That's the AI = 0.25 row of the table. Expected result: single-digit-percent-of-cuBLAS territory is typical for this kind of kernel in community write-ups (illustrative range, not a promise).

### Code
`code/step1_naive.cuh` → `sgemm_naive`. Read it now.

---

## Lesson 3 — Step 2: coalescing

### Intuition
Same arithmetic. Just swap which thread dimension means row vs column so that **consecutive lanes touch consecutive addresses**.

```
BEFORE (naive)  lanes -> rows         AFTER (coalesced) lanes -> columns
 B[k][col]  : broadcast (ok)           B[k][c0..c0+31] : 1 contiguous 128B line  (great)
 A[r0+l][k] : 32 lines, stride 4K B    A[row][k]       : broadcast (ok)
 C[r0+l][c] : 32 lines                 C[row][c0..+31] : 1 line
```

### What the hardware does
One warp-wide load becomes 1 transaction of 128 B (4 sectors) instead of up to 32. Each DRAM/L2 sector fetched is now fully used. Nothing changes in FLOPs; memory *efficiency* goes up a lot. This single index swap commonly gives a multi-× speed-up (typical, not measured here).

### Cost
Still AI ≈ 0.25 in terms of requested operands, but *wasted bytes* drop toward zero, and the L2 now captures A-row reuse across lanes. Still far from the roof: every thread still streams its full A row and B column from global memory (the L2 only softens this), so global traffic is unchanged in principle.

### Code
`sgemm_coalesced` in `code/step1_naive.cuh`. Diff it against `sgemm_naive`: only the two index lines change. Related: example `014-Matrix-Transpose` is the same lesson.

---

## Lesson 4 — Step 3: shared-memory tiling

### Intuition
A **block** (a group of threads that can cooperate; here 1024 threads) computes a 32×32 tile of C. Instead of every thread fetching its own operands from slow global memory, the block **stages** a 32×32 tile of A and a 32×32 tile of B into **shared memory** (fast on-chip scratchpad, shared by the block, tens to a couple of hundred KB per SM depending on GPU) and then each loaded element is used by 32 threads.

```
        k-slab s                      loop over slabs:
   +------+                      1) all threads copy A_tile, B_tile  global -> smem
 A | tile |----+                  2) __syncthreads()
   +------+    |  As (32x32)      3) each thread: 32 FMAs reading smem
               v                  4) __syncthreads()   (before overwriting smem)
 B  +--+     [ C tile ] <- acc in a register
    |t |
    +--+  Bs (32x32)
```

### What the hardware does
- Global → shared loads are coalesced (consecutive `tx` ↔ consecutive addresses).
- `__syncthreads()` is a block-wide barrier. The first makes loaded data visible to all; the second prevents a fast warp from overwriting the tile a slow warp still reads. Forgetting either = silent wrong answers.
- Shared memory has **32 banks**, each 4 bytes wide; lanes of a warp hitting different banks (or the same address = broadcast) are served in one pass; two lanes hitting the *same bank, different address* = **bank conflict** (serialised). In this kernel `Bs[d*32+tx]` is conflict-free (consecutive banks) and `As[ty*32+d]` is a broadcast.

### Cost model
Per C-tile: loads 2·32·K floats from global for 32·32·K FMAs → each global float feeds 32 FMAs. Global traffic ≈ 1/32 of naive; AI = 8 FLOP/B (table above). On the hypothetical GPU that lifts the memory ceiling from 0.2 to ~7 TFLOP/s — but now each FMA needs **2 shared-memory loads** (loads/FMA = 2.0), which limits us next.

### Code
`code/step3_smem.cuh`. Compare with example `005-Tiled-Matrix-Multiply` in this repo (same technique).

---

## Lesson 5 — Step 4: 1D register blocking

### Intuition
Registers are the fastest storage (per-thread, ~1 cycle). Let each thread compute **8 outputs** (a vertical strip) rather than 1. Load one B value into a register and reuse it for 8 FMAs against 8 different A values.

```
 Block tile 64x64, BK=8, 512 threads, thread tile 8x1
   Bs row d:  [ b0 b1 ... ]      thread (tr,tc) holds acc[0..7] for rows tr*8..tr*8+7, col tc
   b = Bs[d][tc]  (1 load)  -> 8 FMAs:  acc[i] += As[tr*8+i][d] * b
```

### Cost model
Smem loads per k-step: 8 (A) + 1 (B) = 9 for 8 FMAs → **1.125 loads/FMA** (was 2.0). Registers: 8 accumulators + a few = low pressure. Also the block does less sync work per FMA.

### What the hardware does
More independent FMAs per thread in flight → better **instruction-level parallelism (ILP)**: the SM can issue the next FMA without waiting for the previous result. Fewer threads per output tile means fewer warps contending for smem bandwidth.

### Code
`code/step4_blocktile1d.cuh`. Notice `#pragma unroll` on the `r` loop: it must be fully unrolled so `res[r]` stays in registers (a dynamically-indexed local array spills to slow "local" memory — check with `nvcc -Xptxas -v` for spills).

---

## Lesson 6 — Step 5: 2D register blocking (outer products)

### Intuition
Go 2D: each thread owns an **8×8 patch** of C (64 accumulators). Per k-step load 8 values of A's column and 8 of B's row into registers, then do all 64 products (a rank-1 update / **outer product**).

```
   rM[0..7]  (column slice of A)        acc[8][8] += rM (x) rN     (8x8 = 64 FMAs)
        |                                   from only 16 smem loads
        v      rN[0..7] (row slice of B)
   +--+--+--+--+--+--+--+--+
   |  |  |  |  |  |  |  |  |  <- 64 FMAs, 16 loads  => 0.25 loads/FMA
```

Block tile 128×128, BK=8, 256 threads: 128·128/64 = 256.

### Cost model
Loads/FMA = (8+8)/64 = **0.25** (8× better than Step 3). Global AI = 32 FLOP/B (BM=BN=128) — on the hypothetical GPU right at the ridge. Registers: 64 accumulators + 16 operands + addressing ≈ 100–128 per thread. 256 threads × ~128 regs = 32 K registers per block; an SM has 64 K registers (32-bit) on recent architectures, so ~2 blocks/SM — low **occupancy** (resident warps / maximum) but fine: GEMM wants ILP, not occupancy (a lesson that surprises beginners).

### What the hardware does
`__launch_bounds__(256)` tells the compiler the max block size so it can budget registers. If registers exceed the per-thread limit (255) the compiler **spills** to local memory — watch for it with `-Xptxas -v`.

### Code
`code/step5_blocktile2d.cuh`. The loader is the tricky part: 256 threads must cover a 128×8 A tile (1024 floats) → 4 passes, and an 8×128 B tile → 4 passes (`strideA`, `strideB`).

---

## Lesson 7 — Step 6: vectorised memory access

### Intuition
A load instruction can move 4 floats (16 bytes, `LDG.128`) instead of 1. Fewer instructions, better use of the memory pipeline. In CUDA C++: `float4` and `reinterpret_cast<float4*>(ptr)`. Requirement: the address must be **16-byte aligned** (offset divisible by 4 floats). `cudaMalloc` returns ≥256-byte-aligned pointers, and our row lengths/offsets are multiples of 4.

We also **transpose A while writing it to smem**, so the inner loop's reads `As[d*BM + threadRow*TM + i]` are *contiguous in i* — then the compiler can use a 128-bit shared load (`LDS.128`) for them. Strided reads (`As[(row*TM+i)*BK + d]`, stride BK) cannot be vectorised.

```
global A tile (BM x BK, row-major)   --float4 load-->   regs   --scatter-->  As[BK][BM]  (transposed)
   row r: a0 a1 a2 a3 | a4 a5 ...                                           As[k][r] = A[r][k]
```

### Cost / what the hardware does
No change in FLOPs or ideal traffic; fewer instructions issued per byte, so the load/store units and the issue slots free up for FMAs. Also `C` is read/written as `float4`. The scatter into As does *not* vectorise (4 separate 4-byte shared stores, possible bank conflicts) — an acceptable cost paid once per k-slab, not per FMA. Typical gain in write-ups: tens of percent (illustrative).

### Code
`code/step6_vectorized.cuh`. Check: `static_assert`s encode "one `float4` per thread per tile". Misaligned `float4` access = **crash (misaligned address)** — see Exercise 6.

---

## Lesson 8 — Step 7: double buffering and `cp.async`

### Intuition
Global-memory latency is hundreds of cycles. In Steps 3–6 the block alternates: *load tile → wait → compute*. During the wait the FMA units idle (other resident blocks may fill in, but with ~2 blocks/SM there is not much help). **Double buffering** uses two smem buffers: while computing on buffer 0, prefetch the next tile into buffer 1.

```
 time ->   load T0 | load T1     | load T2     | ...
                   | compute T0  | compute T1  | compute T2 ...
 buffers:  [0]       [1] <-fill   [0] <-fill
                     [0] <-read   [1] <-read
```

### What the hardware does
Ampere introduced `cp.async` (an asynchronous global→shared copy that bypasses registers). Instead of `register = global; smem = register` (which stalls the thread at the first use of the register), the thread issues the copy and keeps computing; later it waits on a *group*. In CUDA C++ the primitives are `__pipeline_memcpy_async(dst_shared, src_global, bytes)`, `__pipeline_commit()`, and `__pipeline_wait_prior(n)` (header `cuda_pipeline.h`; copy sizes 4, 8 or 16 bytes — check the CUDA C++ Programming Guide, section on asynchronous data copies, for your toolkit version). `__pipeline_wait_prior(1)` means "wait until all but the most recent 1 committed group has finished".

Loop invariant in `step7_double_buffer.cuh`:
1. Issue copy of tile t+1 into buffer (t+1)&1, commit.
2. `wait_prior(1)` → tile t has landed.
3. `__syncthreads()` → all threads' copies of tile t visible.
4. Compute from buffer t&1.
5. `__syncthreads()` → safe to overwrite buffer t&1 in the next iteration (it will receive tile t+2).

### Cost model
Ideal: per-iteration time goes from (T_load + T_compute) to max(T_load, T_compute). If compute dominates (as it should near the roofline), latency is fully hidden. Shared memory doubles: 2·(128·8 + 8·128)·4 B = 16 KB — well under the usual 48 KB static limit. A is **not** transposed in this kernel because `cp.async` copies bytes verbatim; it therefore uses stride-BK reads of A (broadcast-heavy, so tolerable) — an honest trade-off, and a good exercise to improve (Exercise 9).

> Expect modest gains or even none on some GPUs: the hardware's warp scheduler already overlaps other warps' loads. Measure, don't assume.

### Code
`code/step7_double_buffer.cuh`. Needs `-arch=sm_80`+; compile with `-DNO_STEP7` otherwise.

---

## Lesson 9 — Step 8: warp tiling

### Intuition
So far the *warp* (32 threads) was invisible. But the hardware executes, and shared memory serves, **per warp**. Organise the work hierarchically so each level maps to a hardware level:

```
 Grid  -> Block tile 128x128   (one block per SM slot; staged in shared memory)
            |
            +-> Warp tile 64x32     (8 warps per block: 2 along M x 4 along N)
                    |
                    +-> Thread tile 8x8   (32 lanes per warp: 8 along M x 4 along N; in registers)
```

### What the hardware does
Reasoning at warp level lets you control which 32 smem addresses one instruction touches. In `sgemm_warptile`, lanes with the same `laneRow` read the same A slice (broadcast), lanes with different `laneCol` read different B slices — a bounded number of distinct addresses per instruction, so bank conflicts are predictable (Exercise 9 has you count them with Nsight Compute). The same hierarchy is exactly what Tensor Core kernels use: the *warp tile* is where a warp-wide MMA instruction plugs in (Lesson 11), and what CUTLASS formalises as "threadblock tile / warp tile / instruction shape".

### Honest expectation
This simplified version (BK=16, warp-organised lane mapping) is *not* the fully-fledged version that splits warp tiles into sub-tiles (WMITER/WNITER) to tune bank behaviour. Do not expect a big jump over Step 6/7 — possibly a loss. The educational value is the hierarchy. Typical well-tuned SIMT (non-Tensor-Core) FP32 kernels in public write-ups reach very roughly 70–95% of cuBLAS FP32 on a given card; where you land depends on GPU, size and tuning (illustrative range).

### Code
`code/step8_warptile.cuh`, with `static_assert`s guaranteeing the warp/lane tilings multiply out.

---

## Lesson 10 — Comparing with cuBLAS; profiling

### cuBLAS in 6 lines
```cpp
cublasHandle_t h; cublasCreate(&h);
const float a = 1.f, b = 0.f;
// column-major: C(mxn) = a * op(A)(mxk) * op(B)(kxn) + b*C ; lda,ldb,ldc = leading dimensions
cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &a, A, lda, B, ldb, &b, C, ldc);
```
`cublasSgemm` signature as above is stable and real; `alpha`/`beta` are host pointers by default (pointer mode `CUBLAS_POINTER_MODE_HOST`). For other types use `cublasGemmEx` (see `cublas_gemm.cu`; verify the `cublasComputeType_t` enum names `CUBLAS_COMPUTE_32F`, `CUBLAS_COMPUTE_32F_FAST_TF32` in your toolkit's docs). Module 25 covers cuBLAS/cuBLASLt in depth.

### Reading the results table
`gemm_bench` prints GFLOP/s = 2MNK / time and "% of cuBLAS". Interpret with the roofline: compute your GPU's FP32 peak (lanes × 2 × clock), then % of peak. cuBLAS FP32 on large squares typically achieves a large fraction (often ≳ 70–90%) of FP32 peak (typical, GPU dependent). Beating it with hand-written SIMT code is unusual; matching 80–95% is a great learning outcome.

> **Warning for fair comparisons.** (1) Clocks: laptop/boosting GPUs throttle; run multiple times. (2) cuBLAS FP32 `Sgemm` default does *not* use TF32 Tensor Cores unless you opt in (math mode or `GemmEx` compute type), but check your toolkit docs and any `NVIDIA_TF32_OVERRIDE` env var. (3) Include warm-up. (4) Test several sizes; cuBLAS selects different kernels per shape, so small/odd sizes show larger gaps.

### Profiling recipe (Nsight Compute)
```bash
ncu --set full -k regex:sgemm -o prof ./gemm_bench 2048     # collects many metrics; slow
ncu-ui prof.ncu-rep                                         # or: ncu --import prof.ncu-rep
```
Look at the **Speed of Light** section (compute vs memory % of peak), **Memory Workload Analysis** (coalescing, bank conflicts), **Occupancy**, and **Warp State Statistics** (stall reasons). Metric names change between versions; use `ncu --query-metrics` / the Nsight Compute docs rather than trusting memory. Per-step "what to look for":

| Step | Expect to see (reasoning) |
|---|---|
| 1 naive | very low memory-throughput efficiency; many sectors per request |
| 2 coalesced | sectors/request near the ideal |
| 3 smem | global traffic way down; shared-memory pipe becomes busy |
| 4–5 reg blocking | FMA pipe utilisation climbs; smem pressure drops |
| 6 vector | fewer load instructions executed |
| 7 dbuf | "waiting on global/long scoreboard" stalls fall |
| 8 warp | check bank-conflict counters |

Compile with `-lineinfo` to map metrics back to source lines. Also `nvcc -Xptxas -v` for registers/spills.

---

## Lesson 11 — Beyond FP32: Tensor Cores and the road to CUTLASS

### Intuition
Tensor Cores are hardware units executing a small **matrix multiply-accumulate** (D = A·B + C on small tiles, e.g. 16×8×16 per warp-level instruction at the PTX level) in one instruction, at several times the throughput of the CUDA cores' FMAs, with low-precision inputs (FP16/BF16/TF32/INT8/FP8 depending on generation) and FP32 accumulation. All modern LLM GEMMs run on them.

```
 CUDA-core FMA:  1 lane : 1 multiply-add / cycle     (what Steps 1-8 use)
 Tensor Core MMA: 1 warp : an entire small matrix tile  multiply-add per instruction
```

### Precisions, one table
| Format | Bits | Mantissa | Notes |
|---|---|---|---|
| FP32 | 32 | 23 | CUDA cores (or TF32 if opted in) |
| TF32 | stored in 32, math ~19 | 10 | Tensor Cores on Ampere+, via cuBLAS opt-in |
| FP16 | 16 | 10 | range ±65504, needs loss scaling in training |
| BF16 | 16 | 7 | FP32's exponent range, popular for training/inference |
| FP8 / INT8 / INT4 | 8 / 8 / 4 | — | newer GPUs; inference focus; see module 31-quantization |

### Cost model
The roofline's compute roof rises (check the datasheet's Tensor Core TFLOP/s for your card), so the ridge point moves right: you need an even higher AI to be compute-bound — GEMMs that were compute-bound in FP32 can become memory-bound in FP16 unless tiles are larger. This is why Tensor Core kernels use bigger tiles, deeper pipelines (3–4 stages of `cp.async`, generalising Step 7), and on Hopper, TMA and warp-group MMA (module 26).

### Code
`code/wmma_gemm.cu`: one warp, one 16×16 output tile, `wmma::fragment`, `load_matrix_sync`, `mma_sync`, `store_matrix_sync` (the `nvcuda::wmma` API in `<mma.h>`). It is intentionally naive; the exercise (Exercise 10) is to rebuild Steps 3/7 around it. `cublas_gemm.cu` shows the library's TF32/FP16 paths for comparison. Next stops: module 24 (Tensor Cores in depth), 25 (cuBLAS/cuBLASLt) and 26 (CUTLASS/CuTe), which package exactly this tile hierarchy as templates.

---

## What to remember (full list in `cheatsheet.md`)
1. GEMM = 2MNK FLOPs; ideal AI grows with N; naive AI = 0.25.
2. Each rung = more reuse per byte: coalescing (efficiency) → smem (global reuse) → registers (smem reuse) → vectors (instruction efficiency) → double buffering (latency hiding) → warp tiles (hardware mapping).
3. Always check correctness against cuBLAS and re-measure; intuition about performance is wrong often.

## Verified-vs-unverified summary
- Reasoned and cross-checked by hand: index math, tile/thread counts (static_asserts), smem sizes, FLOP/traffic formulas.
- Not verified by execution: compilation, correctness, speed, alignment edge cases, `cp.async` behaviour on your toolkit. Treat the first build as a debugging exercise.
