# Module 28 - Triton and Kernel DSLs

> **Honesty note (read first).** Nothing in this module was compiled or run when it was written (no GPU, no Python GPU stack available). Every file in `code/` is **untested here**. Where a result is described, it is *expected-behaviour reasoning* (why it should happen), not a measurement. Numbers are formulas or labelled "typical ranges". API names used are ones the author is confident exist in Triton 2.x/3.x, Numba, CuPy and PyTorch 2.x; Triton and CuTe DSL in particular change quickly, so **check the official docs for your installed version** if a call errors. Nothing here cites URLs; look up documents by the exact titles given.

---

## 1. Goal

By the end you will be able to:

1. Explain what a *kernel DSL* is and why it exists (productivity vs. control).
2. Write Triton kernels: vector add, fused softmax, tiled matmul with `tl.dot`, and tune them with `@triton.autotune`.
3. Map any Triton kernel onto the CUDA concepts you already know (blocks, warps, shared memory, coalescing, tensor cores) and say what Triton does *for* you.
4. Use Numba CUDA and CuPy `RawKernel`/`ElementwiseKernel` to run GPU code from Python.
5. Use `torch.compile` (TorchDynamo + Inductor) and read the Triton it generates.
6. Place CuTe DSL, Pallas and ThunderKittens on the map and know when to pick each.
7. Make an informed choice: **PyTorch op -> torch.compile -> Triton -> CUDA C++/CUTLASS**, in that order of effort.

## 2. Prerequisites

| Need | Where in this repo |
|---|---|
| Thread/block/grid, bounds guards | example folder `001-*` (vector add) |
| Tiled matmul + shared memory | `002-*` matrix multiplication; deeper in module 23 (GEMM ladder) |
| Reductions, `__syncthreads` | module 22 (`22-reduction-scan-ladder`) |
| Coalescing, bandwidth vs compute bound | module 20 (profiling and roofline), module 21 (memory optimisation) |
| Tensor cores, fp16/bf16 accumulate in fp32 | module 24 |
| cuBLAS as the "baseline to beat" | module 25 |
| CUTLASS / CuTe C++ (for lesson 8) | module 26 |
| Python + PyTorch tensors | basic; you should be able to do `torch.randn(..., device="cuda")` |

(Example folders `001-*` to `017-*` are in the repo root; the `NN-` module folders are under `curriculum/`. If a name differs from what is written above, go by the topic.)

**Hardware/software:** an NVIDIA GPU, a recent driver, Python 3.9+ (check your Triton/PyTorch release notes for the exact supported range), `pip install torch triton numba cupy-cuda12x`. Triton is bundled with PyTorch CUDA wheels on Linux. Windows and macOS support is limited or absent: use Linux or a cloud GPU.

## 3. Time estimate

| Part | Hours |
|---|---|
| Lessons 1-3 (model, vector add, softmax) | 4-5 |
| Lessons 4-5 (matmul, autotune) | 5-6 |
| Lessons 6-7 (Numba, CuPy) | 3 |
| Lesson 8 (torch.compile/Inductor) | 3 |
| Lessons 9-10 (CuTe DSL, Pallas, ThunderKittens overview, decision guide) | 2 |
| Exercises | 6-10 |
| **Total** | **~25-30 h** |

## 4. Lesson list

1. Why kernel DSLs exist: the productivity/control ladder
2. The Triton programming model: block-level, not thread-level
3. Vector add: your first Triton kernel (and its CUDA twin)
4. Fused softmax: why fusion beats launching many kernels
5. Matmul in Triton: tiles, `tl.dot`, tensor cores, L2 grouping
6. Autotuning: configs, `num_warps`, `num_stages`, and the cost of searching
7. Numba CUDA and CuPy RawKernel: GPU from Python, CUDA-style
8. `torch.compile` and Inductor: the compiler that writes Triton for you
9. CuTe DSL, Pallas, ThunderKittens: the wider landscape
10. Choosing a tool: Triton vs CUDA C++ vs libraries (decision table)

Code map:

| File | Lesson |
|---|---|
| `code/00_vector_add_cuda_baseline.cu` | 3 |
| `code/01_vector_add_triton.py` | 3 |
| `code/02_fused_softmax_triton.py` | 4 |
| `code/03_matmul_triton.py` | 5 |
| `code/07_triton_autotune_sweep.py` | 6 |
| `code/04_numba_cuda.py` | 7 |
| `code/05_cupy_rawkernel.py` | 7 |
| `code/06_torch_compile.py` | 8 |

---

## Lesson 1 - Why kernel DSLs exist

### Intuition

Writing a fast CUDA C++ kernel means making dozens of decisions at once: how many threads, which thread loads which element (coalescing), what goes in shared memory, how to avoid bank conflicts, how to use tensor-core instructions, how deep to pipeline asynchronous copies. An expert gets near hardware peak; a beginner often gets 5-20% of it (a typical range, not a measurement).

A **DSL** (domain-specific language) is a smaller language that lets you state *what* tile of data to compute, and has a compiler choose *how* to schedule it. You trade some control for a lot of productivity.

### Diagram: the productivity/control ladder

```
   MORE PRODUCTIVE / LESS CONTROL
        ^
        |  PyTorch eager ops           one library kernel per op, zero effort
        |  torch.compile (Inductor)    compiler fuses ops & emits Triton for you
        |  Triton                      you write TILE programs in Python
        |  CuTe DSL / Pallas / ThunderKittens   tile/layout algebra, closer to HW
        |  CUDA C++ + CUTLASS/CuTe     templates, full tensor-core + TMA control
        |  CUDA C++ raw + PTX inline   every register, every barrier
        v
   LESS PRODUCTIVE / MORE CONTROL
```

### What the hardware does (callout)

The GPU has no idea which language you used. Every rung ends as **PTX** (NVIDIA's virtual assembly) and then **SASS** (real machine code for your GPU). A DSL is only a different way to *generate* the same kind of SASS. A DSL kernel can therefore match a hand-written one *if* the compiler made the same decisions; it can lose when the compiler's heuristics are wrong for your shape.

### Cost model: when does a DSL win?

Engineer time is the dominant cost for most kernels. A rough rule:

```
speedup_over_library = (library_time / your_time)   # usually <= 1 for plain GEMM
payoff = speedup * (how often it runs) - (engineer hours)
```

DSLs shine for kernels the libraries do **not** have: *custom fusions* (attention variants, quantized dequant-then-matmul, fused norm+activation). For a plain large fp16 GEMM, cuBLAS (module 25) is the baseline you must be honest about.

---

## Lesson 2 - The Triton programming model

### Intuition

In CUDA you write the body for **one thread** and launch many. In Triton you write the body for **one program instance** (which maps to one CUDA thread block) and every variable inside is a **tile** (a small array, e.g. 1024 floats or 128x128 floats). Operations apply to whole tiles. Triton's compiler decides how the block's threads cooperate: how a tile is split across threads, whether it lives in registers or shared memory, how loads are vectorised and coalesced.

### Diagram: same job, two mental models

```
Job: out[i] = x[i] + y[i] for i in 0..N-1,  N = 4096

CUDA C++ (thread-level)                 Triton (block/tile-level)
------------------------------          ------------------------------------
launch <<<16, 256>>>                    launch grid = (4,)   # 4 programs
thread t of block b:                    program pid:
   i = b*256 + t                           offs = pid*1024 + arange(0,1024)
   out[i] = x[i] + y[i]                    out[offs] = x[offs] + y[offs]
(one scalar per thread)                 (one 1024-vector per program;
                                         compiler spreads it over num_warps*32 threads)
```

### Vocabulary table

| Triton | CUDA analogue | Notes |
|---|---|---|
| program / `tl.program_id(axis)` | thread block / `blockIdx` | one instance per grid point |
| `tl.arange(0, B)` | `threadIdx`-derived index vector | B must be a **power of two** and `constexpr` |
| tile (tensor value) | per-thread registers collectively | compiler chooses layout |
| `tl.load / tl.store` with `mask` | guarded global load/store | mask replaces `if (i < n)` |
| `num_warps` | `blockDim / 32` | tunable; default 4 |
| `num_stages` | software-pipeline depth (cp.async stages) | for loops with loads + dot |
| `tl.constexpr` | template parameter / `constexpr` | compile-time constant; new value = new compiled kernel |
| `tl.dot(a, b)` | `mma` / WMMA / tensor-core instruction | needs tile dims >= 16 |
| (implicit) | `__shared__`, `__syncthreads()` | inserted by the compiler |

### What Triton does for you vs. what you still own

```
Triton does                       You still decide
-----------------------------     --------------------------------------
thread <-> element mapping        tile sizes (BLOCK_*)
coalesced/vectorised access       grid shape / which program does what work
shared-memory staging & sync      masks for ragged edges
tensor-core instruction choice    dtype of accumulator (use fp32!)
software pipelining (stages)      algorithm (fusion boundaries, data layout)
bank-conflict-avoiding layouts    tuning ranges
```

### Cost model

Per program, bytes moved vs FLOPs decides everything (module 20 roofline):

```
arithmetic intensity AI = FLOPs / bytes moved from HBM
memory-bound if AI < peak_FLOPs / peak_bandwidth   (the "ridge point")
```

A DSL cannot change this ratio; only changing the **algorithm** (fusing ops, tiling for reuse) can.

---

## Lesson 3 - Vector add

### Intuition

Smallest useful kernel; every concept appears: grid, tile index vector, mask, load, store. It is **memory bound**: 1 add per 12 bytes moved.

### Diagram: how a 10-element array maps with BLOCK_SIZE = 4

```
index:     0 1 2 3 | 4 5 6 7 | 8 9 . .
program:     pid 0     pid 1     pid 2
offsets:  [0 1 2 3] [4 5 6 7] [8 9 10 11]
mask:     [T T T T] [T T T T] [T T  F  F ]   (n_elements = 10)
                                  ^ out-of-range lanes do nothing
```

### Math / cost model with worked numbers

For `n = 2^24 = 16,777,216` fp32 elements:

```
bytes = 3 arrays * n * 4 B = 3 * 16,777,216 * 4 = 201,326,592 B  ~ 0.2 GB
time floor = bytes / bandwidth
```

*Illustrative* (substitute your GPU's spec-sheet bandwidth): at 500 GB/s the floor is 0.2013 GB / 500 GB/s ~ 0.40 ms; at 1000 GB/s ~ 0.20 ms. FLOPs = n = 16.8 M, trivial. So a **correct** Triton or CUDA kernel will both land near the bandwidth line; if yours is far away something is wrong (not enough bytes in flight, too-small blocks, timing cold).

Grid size: `cdiv(n, 1024) = 16,384` programs.

### Code

See `code/01_vector_add_triton.py` (Triton) and `code/00_vector_add_cuda_baseline.cu` (CUDA twin). Core of the Triton one:

```python
@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
    y = tl.load(y_ptr + offsets, mask=mask, other=0.0)
    tl.store(out_ptr + offsets, x + y, mask=mask)

grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
add_kernel[grid](x, y, out, n, BLOCK_SIZE=1024)
```

### Expected behaviour reasoning

* Output equals `x + y` exactly (single fp32 add, same rounding as PyTorch).
* Timing ~ torch's `x + y` because both are bandwidth-limited. Triton's first call includes compilation (seconds); `do_bench` warms up so reported times exclude it.
* GPU work is **asynchronous**: timing with `time.time()` without `torch.cuda.synchronize()` measures only the launch. Use `triton.testing.do_bench` or sync.

### Pitfalls

| Symptom | Likely cause |
|---|---|
| Error about `arange` | `BLOCK_SIZE` not a power of two or not `constexpr` |
| Garbage at the end | forgot `mask` on load/store |
| Passing a CPU tensor | pointers must be on the GPU |
| "Not contiguous" wrong results | the simple kernel assumes contiguous 1-D data; pass strides otherwise |

---

## Lesson 4 - Fused softmax

### Intuition

Softmax of a row: `softmax(x)_j = exp(x_j - max) / sum_k exp(x_k - max)`. In eager PyTorch written by hand that is ~5 kernels (max, subtract, exp, sum, divide), each reading and writing the whole matrix from HBM. The data is small enough that one row fits in on-chip memory, so **one program per row** can load once, do everything on-chip, store once.

### Diagram: memory traffic, unfused vs fused

```
UNFUSED (separate kernels)                 FUSED (one kernel)
HBM --read--> [max]    --write--> HBM      HBM --read row--> registers/SRAM
HBM --read--> [x-max]  --write--> HBM        max -> sub -> exp -> sum -> div
HBM --read--> [exp]    --write--> HBM      registers --write row--> HBM
HBM --read--> [sum]    --write--> HBM
HBM --read--> [divide] --write--> HBM
~ 5+ reads + 5 writes of the matrix        1 read + 1 write of the matrix
```

### Math / cost model with worked numbers

Matrix `M x N = 4096 x 1000` fp32: size = 4096*1000*4 = 16,384,000 B ~ 16.4 MB.

```
fused  traffic ~ 2 * 16.4 MB = 32.8 MB
naive  traffic ~ roughly 10-12 * 16.4 MB ~ 160-200 MB   (each of ~5 ops reads and writes a tensor
                                                          the size of the input; reductions write less)
expected speedup ~ traffic ratio ~ 4-6x   (an estimate from traffic only; real ratio varies)
```

Against `torch.softmax` (already a fused kernel) expect roughly parity, not a win.

Numerical stability: subtracting the row max makes the largest exponent `exp(0) = 1`, preventing overflow (`exp(89) > fp32 max ~ 3.4e38`).

Limit: this version needs the whole row in one tile: `BLOCK_SIZE = next_power_of_2(N)` must fit in registers. For very long rows (large vocabularies in LLMs) you use the **online softmax** (running max and running sum, rescaling as you stream chunks) - the same trick used inside FlashAttention.

### Code

`code/02_fused_softmax_triton.py`. Core:

```python
row = tl.program_id(0)
cols = tl.arange(0, BLOCK_SIZE)
mask = cols < n_cols
x = tl.load(in_ptr + row * in_row_stride + cols, mask=mask, other=-float("inf"))
x = x - tl.max(x, axis=0)
num = tl.exp(x)
tl.store(out_ptr + row * out_row_stride + cols, num / tl.sum(num, axis=0), mask=mask)
```

Note `other=-inf` for padding: it cannot win the max and contributes `exp(-inf)=0` to the sum.

### What the hardware does

`tl.max(..., axis=0)` over a tile becomes: each thread reduces its own elements, then warp shuffles (`__shfl_*`) combine within a warp, then shared memory + barrier combine across warps. You wrote one line; compare to the manual reduction in module 22.

---

## Lesson 5 - Matmul in Triton

### Intuition

`C[M,N] = A[M,K] @ B[K,N]`. Each program owns a `BLOCK_M x BLOCK_N` tile of C and walks along K, loading `BLOCK_M x BLOCK_K` of A and `BLOCK_K x BLOCK_N` of B, multiplying and accumulating. This is exactly the shared-memory tiled GEMM from example 002 - but you only write the outer structure; Triton generates the shared-memory staging, the tensor-core MMA instructions, and the pipelining.

### Diagram

```
            K ->                          N ->
        +------------+               +----------+
        | A tile     |  M            |  B tile  | K
 BLOCK_M|[BM x BK]-> |  |            |[BK x BN] | |
        +------------+  v            +----------+ v
                \                        /
                 \     acc += dot(a,b)  /      loop k = 0 .. K step BLOCK_K
                  v                    v
                 +------------------------+
                 |  C tile [BM x BN]      |   fp32 accumulator in registers
                 +------------------------+   cast to fp16 and store at the end
```

### Cost model with worked numbers

FLOPs for square `M=N=K=2048`: `2*M*N*K = 2 * 2048^3 = 17,179,869,184 ~ 17.2 GFLOP`.

Arithmetic intensity of one tile iteration with `BM=BN=128, BK=32`, fp16 (2 B):

```
bytes loaded per k-step = (BM*BK + BK*BN) * 2 = (4096 + 4096) * 2 = 16,384 B
FLOPs per k-step        = 2 * BM * BN * BK    = 2 * 128 * 128 * 32 = 1,048,576
AI (per tile, from HBM/L2 view) = 1,048,576 / 16,384 = 64 FLOP/byte
```

Compare tile `64x64`: bytes = (64*32+32*64)*2 = 8192; FLOPs = 2*64*64*32 = 262,144; AI = 32 FLOP/B. **Bigger tiles -> higher intensity -> closer to compute-bound**, but bigger tiles need more registers/shared memory per program and give fewer programs to fill the GPU's SMs. This tension is why we autotune.

Shared memory per stage: `(BM*BK + BK*BN) * 2 B = 16 KiB` for 128x128x32 fp16; with `num_stages=3` ~ 48 KiB. Check your GPU's per-block shared memory limit (module 21); too many stages/too large tiles fail to launch or spill.

Tensor-core throughput: look up the peak dense fp16/bf16 TFLOP/s on your GPU's whitepaper; report your result as `achieved / peak`. As a *typical range* (not a measurement), well-tuned kernels reach a large fraction of peak on big squarish shapes while naive ones reach single digits percent.

### L2 grouping ("swizzle")

Row-major program order means the first programs sweep along one row of C tiles: they share A's rows but need *all* of B. Grouping `GROUP_M` rows of tiles keeps a compact block of C tiles active together:

```
plain row-major order          grouped (GROUP_M = 2)
 0  1  2  3  4  5               0  2  4  6  8 10
 6  7  8  9 10 11               1  3  5  7  9 11    <- consecutive programs
                                                       touch the same A rows & nearby B cols
```

Better L2 hit rate -> less HBM traffic. This is a pure **scheduling** optimisation that a DSL makes a few lines of integer math (see the `pid_m / pid_n` computation in the code).

### Code

`code/03_matmul_triton.py`. Highlights:

```python
offs_m = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)) % M       # wrap indices so loads stay in bounds
a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak   # [BM,BK] pointer tile
acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
for k in range(0, tl.cdiv(K, BLOCK_K)):
    a = tl.load(a_ptrs, mask=offs_k[None, :] < K - k * BLOCK_K, other=0.0)
    b = tl.load(b_ptrs, mask=offs_k[:, None] < K - k * BLOCK_K, other=0.0)
    acc += tl.dot(a, b)
    a_ptrs += BLOCK_K * stride_ak; b_ptrs += BLOCK_K * stride_bk
```

### Expected behaviour reasoning

* fp16 inputs with fp32 accumulation: result differs slightly from cuBLAS because summation *order* differs (floating-point addition is not associative). A small nonzero max error is normal; a large one means a masking/stride bug.
* Do not expect to beat cuBLAS on every shape. Expect to be in the same ballpark on large squarish shapes after tuning, and weaker on skinny shapes, tiny shapes, or when the GPU architecture has features Triton does not yet exploit well. Measure.

### What the hardware does

`tl.dot` on fp16/bf16 tiles lowers to tensor-core `mma` (Ampere) or warpgroup MMA (Hopper) instructions. Operand fragments are loaded from shared memory; global-to-shared copies are done asynchronously (`cp.async`, with `num_stages` buffers) so that load of iteration k+1 overlaps compute of iteration k. Check the Triton docs for which architectures/features your version supports.

---

## Lesson 6 - Autotuning

### Intuition

Best tile size and warp count depend on shape, dtype, and GPU. Rather than guess, try a handful of candidate **configs**, time each, and cache the winner per problem shape.

### Diagram

```
@triton.autotune(configs=[C1, C2, C3, C4], key=["M","N","K"])
                         |
 first call with (M,N,K) |--> compile C1..C4 --> time each --> pick fastest --> cache[(M,N,K)]
 later same (M,N,K)      |--> use cache  (no search)
 new (M,N,K)             |--> search again
```

### The knobs

| Knob | Meaning | Too small | Too large |
|---|---|---|---|
| `BLOCK_*` | tile size (constexpr) | low data reuse, low AI | register spills, few programs, SM underfill |
| `num_warps` | threads per program / 32 | latency not hidden | sync overhead, fewer resident blocks |
| `num_stages` | pipeline depth | load latency exposed | shared-memory overflow, lower occupancy |
| `GROUP_M` | L2 swizzle group | poor L2 reuse | little extra gain |

### Cost model: price of searching

```
tuning_time ~ (#configs) * (compile_time + warmup + reps * kernel_time)
```

With 4 configs, ~1-5 s compile each (a typical range, not a measurement) the first call can cost many seconds; so: (a) keep search space small, (b) choose `key` carefully (every distinct key value re-tunes; for variable sequence length in serving, bucket sizes), (c) in production warm up at start-up or persist the cache (check the docs for your version's cache settings).

Search space growth: `3 BLOCK_M * 3 BLOCK_N * 3 BLOCK_K * 3 warps * 3 stages = 243` configs - 243 * several seconds is minutes. Prune to a dozen informed candidates; many are invalid anyway (shared-memory overflow).

### Code

`code/07_triton_autotune_sweep.py` runs the loop by hand on a simple scale kernel and then uses `triton.testing.perf_report` + `triton.testing.Benchmark` for a table. `code/03_matmul_triton.py` uses the real decorator.

### Expected behaviour

For a memory-bound copy-like kernel: tiny blocks are slower (too little in flight per program), mid/large blocks plateau at the bandwidth ceiling, so many configs tie. For matmul: differences among configs are larger because they change tensor-core feeding efficiency.

---

## Lesson 7 - Numba CUDA and CuPy RawKernel

### Intuition

Sometimes you do **not** want a tile compiler; you want CUDA's thread model, but from Python, without an nvcc build step.

* **Numba CUDA**: write CUDA-style kernels as Python functions with `@cuda.jit`. Same model as CUDA C++: `cuda.grid(1)`, `cuda.threadIdx.x`, `cuda.shared.array`, `cuda.syncthreads()`.
* **CuPy**: NumPy-like GPU arrays plus three kernel mechanisms: `ElementwiseKernel` (per-element expression), `ReductionKernel`, and `RawKernel` (paste real CUDA C++ source, compiled with NVRTC at first use).

### Diagram: where each sits

```
                     you write...            compiled by...          model
Triton               tile program (Python)   Triton -> LLVM -> PTX    block/tile
Numba CUDA           thread program (Py)     Numba -> LLVM -> PTX     thread
CuPy RawKernel       thread program (C++)    NVRTC -> PTX             thread
CUDA C++ (nvcc)      thread program (C++)    nvcc -> PTX/SASS         thread
```

### Comparison with the repo's earlier examples

```
CUDA C++ (001)                           Numba CUDA
__global__ void add(...) {                @cuda.jit
  int i = blockIdx.x*blockDim.x           def add(x, y, out):
        + threadIdx.x;                        i = cuda.grid(1)
  if (i<n) out[i]=x[i]+y[i];                  if i < out.size: out[i] = x[i] + y[i]
}                                         add[blocks, threads](x, y, out)
add<<<blocks, threads>>>(...)
```

### Cost model / gotchas

* **Host-device transfers dominate toy examples.** Moving `n` floats over PCIe at, say, 25 GB/s (a typical order of magnitude for PCIe 4.0 x16 in practice; check your system) costs `4n / 25e9` seconds - far more than the kernel (HBM, at roughly 1-3 TB/s on data-centre GPUs, is on the order of 40-100x faster). Keep data on the device (`cuda.to_device`, CuPy arrays) across calls.
* **JIT compile on first call**: always benchmark the second call.
* **Type matters in RawKernel launches**: passing a Python `int` where the kernel expects `int` is usually fine, but wrap scalars in the right NumPy/CuPy type (`cp.int32(n)`, `cp.float32(a)`) to avoid silent mismatches.
* Numba kernels use a Python **subset**: no arbitrary objects, no most of the standard library.
* Numba shared-array sizes must be compile-time constants (hence global `TPB`).

### Code

`code/04_numba_cuda.py` (vector add + shared-memory block reduction) and `code/05_cupy_rawkernel.py` (all three CuPy mechanisms).

### Expected behaviour

Both print `True` for the correctness checks. `block_sum` reproduces the tree reduction you wrote in CUDA C++: `log2(256) = 8` rounds of halving the active threads, with a barrier each round. Float summation order differs from NumPy so use a tolerance.

---

## Lesson 8 - `torch.compile` and Inductor

### Intuition

Most of a model is **memory-bound glue** (bias, GELU, residual, LayerNorm, dropout, casts) between a few big matmuls. Eager PyTorch runs each glue op as its own kernel, round-tripping through HBM. `torch.compile` captures your function as a graph, **fuses** the glue ops, and generates Triton kernels automatically.

### Diagram: the pipeline

```
 Python function / nn.Module
        |
  TorchDynamo   : traces Python bytecode -> FX graph (graph breaks on unsupported code)
        |
  AOTAutograd   : traces forward + backward ahead of time
        |
  Inductor      : decomposes ops, FUSES pointwise/reductions, schedules
        |            \--> GPU: emits Triton kernels      \--> CPU: C++/OpenMP
        v
  compiled callable (cached; recompiles if shapes/guards change)
```

### Before/after (concept)

```
EAGER   y = x + b      -> kernel 1 (read x,b ; write y)
        t = y*y*y ...  -> kernels 2,3,4 (each reads+writes a full tensor)
        tanh, mul, add -> kernels 5,6,7
        ~7 launches, ~7 full round trips

COMPILED  one fused Triton kernel: read x (and b), compute everything in registers, write out
        1 launch, ~1 round trip
```

### Cost model with worked numbers

Tensor `8192 x 4096` fp32 = 134,217,728 B = 128 MiB.

```
eager   : ~7 ops * (read 128 MiB + write 128 MiB) ~ 1.75 GiB moved
fused   : read 128 MiB + write 128 MiB            = 0.25 GiB moved
traffic ratio ~ 7x  ->  expected speedup upper bound ~ up to several x (launch & bias reads shift it)
```

(The op count is approximate: some PyTorch ops are already fused internally, and scalar-constant ops can be cheaper. Treat as an estimate.)

Compile-time cost: seconds to minutes on first call and on each recompile; amortise it. Common recompile triggers: changing tensor shapes (consider `dynamic=True` or marking dynamic dims), changing dtype/device, Python-side control flow depending on values.

### Modes (check docs for your PyTorch version)

| Call | Effect |
|---|---|
| `torch.compile(f)` | default: fuse + Triton codegen |
| `mode="reduce-overhead"` | uses CUDA graphs to cut launch overhead (good for small kernels, e.g. decode steps) |
| `mode="max-autotune"` | tries more kernel variants including Triton GEMM templates; long compile |
| `fullgraph=True` | error instead of silently breaking the graph |

### Seeing the Triton

Run with `TORCH_LOGS=output_code python 06_torch_compile.py` to print the generated Python/Triton source (or `TORCH_COMPILE_DEBUG=1` for a dump directory). **Read it.** Typical generated kernels look like the ones you wrote: `tl.program_id`, `tl.arange`, masks, `tl.load`, math, `tl.store`. This is the best way to learn idiomatic Triton and to learn what the compiler considers fusable.

### Code

`code/06_torch_compile.py`.

### Why still learn Triton by hand?

Inductor fuses what it can express; it does not invent new *algorithms* (FlashAttention-style online softmax, custom quantization schemes). You write custom Triton for those and may register it via `torch.library` / custom ops (check docs for the current registration API).

---

## Lesson 9 - CuTe DSL, Pallas, ThunderKittens: the wider landscape

> This lesson is an **overview**. Fast-moving projects: confirm APIs in each project's docs. No code is provided because the author cannot verify the exact signatures.

### CuTe and the CuTe DSL

* **CuTe** (inside CUTLASS 3.x, module 26) is a C++ library of **layouts**: a layout maps logical coordinates to memory offsets, written as `(shape):(stride)`. Tensors = pointer + layout. Layout algebra (composition, partition, tiling) expresses tiling and thread-data partitioning for tensor-core and TMA (Tensor Memory Accelerator on Hopper) operations.
* **CuTe DSL** is the Python-embedded front end to the same concepts, shipped with CUTLASS (see "CUTLASS Python / CuTe DSL" documentation), aimed at writing CUTLASS-class kernels with Python-speed iteration and fast JIT compile times. It exposes layouts, tiled MMA/copy atoms, and architecture features explicitly, so it sits **below Triton** in abstraction: more control, more concepts to learn.

Mini example of the layout idea (mental model, not API):

```
Layout (4,8):(8,1)  = row-major 4x8:   coord (i,j) -> offset i*8 + j*1
Layout (4,8):(1,4)  = column-major 4x8: coord (i,j) -> offset i*1 + j*4
```

### Pallas (JAX)

Pallas is JAX's kernel language (`jax.experimental.pallas`) that lowers to Triton-like GPU code and to TPU kernels (Mosaic). Model: you write a kernel over **blocks** with `BlockSpec`s describing how input/output arrays are tiled, closely paralleling Triton's tile model. Use it if your stack is JAX/TPU. Check the JAX docs for the current status of the GPU backends.

### ThunderKittens

A research library from the Hazy Research group: C++ **tile-based** abstractions (register tiles, shared tiles sized in 16x16 units that match tensor-core shapes) plus helpers for async copies and warp/warpgroup roles, designed so that FlashAttention-class kernels are short to write while approaching hand-tuned speed. It is lower-level than Triton (you still think in warps/warpgroups) but far less boilerplate than raw CUDA. Look for the paper and repository titled "ThunderKittens".

### Comparison table

| Tool | Language | Programming unit | Strength | Cost |
|---|---|---|---|---|
| Triton | Python | block of tiles | fast iteration, fusion, autotune | less control over scheduling/barriers; arch features lag |
| CuTe DSL | Python | tiles + layouts | CUTLASS-level control, fast compile | steeper concept load; NVIDIA-GPU only |
| CUTLASS/CuTe C++ | C++ templates | layouts, atoms | best-in-class GEMM/attention, newest hardware features | template complexity, long builds |
| ThunderKittens | C++ | warp/warpgroup tiles | compact fast attention-style kernels | smaller ecosystem; NVIDIA only |
| Pallas | Python (JAX) | blocks with BlockSpec | JAX/TPU portability | JAX-only |
| Numba CUDA | Python | thread | CUDA model w/o nvcc | no tensor-core abstraction to speak of |
| CuPy RawKernel | CUDA C++ strings | thread | drop-in C++ kernels in Python | strings, runtime errors |
| torch.compile | Python (automatic) | whole graph | zero effort fusion | not custom algorithms; compile time |

---

## Lesson 10 - Choosing a tool: Triton vs CUDA C++

### Decision flow

```
Is there a library op that does it? (cuBLAS/cuDNN/FlashAttention etc.)
   yes -> use it. Measure. Stop.
   no  -> Is it just a chain of pointwise/reduction ops?
              yes -> torch.compile. Look at the Triton. Stop if fast enough.
              no  -> Custom algorithm/fusion needed:
                       Need peak on newest hardware features (TMA, warp specialisation, clusters)?
                          yes -> CUTLASS/CuTe (C++ or DSL) or ThunderKittens
                          no  -> Triton
                       Need exact thread-level control (warp shuffles, atomics, irregular access)?
                          -> CUDA C++ (Numba/CuPy RawKernel for quick Python harness)
```

### Triton vs CUDA C++ in detail

| Aspect | Triton | CUDA C++ |
|---|---|---|
| Unit of thinking | tile / block | thread (+ warp + block) |
| Lines for tiled fp16 GEMM | tens | hundreds (CUTLASS: templates) |
| Shared memory | automatic | manual |
| Coalescing/vectorisation | automatic (given contiguous tile access) | manual |
| Tensor cores | `tl.dot` | WMMA/MMA PTX/CUTLASS |
| Irregular, divergent, atomic code | awkward | natural |
| Debuggability | `TRITON_INTERPRET=1` interpreter mode (check docs); printing tiles via `tl.device_print` | cuda-gdb, compute-sanitizer, Nsight |
| Peak performance | high, sometimes below expert | highest |
| Portability | NVIDIA, AMD, others via backends | NVIDIA |
| Build | JIT at runtime | nvcc ahead of time |

### LLM-inference relevance

Typical Triton kernels in LLM serving: fused RMSNorm/rotary-embedding, paged-attention variants, fused dequantize+GEMM for low-bit weights, sampling/top-k kernels, MoE grouped GEMM. Decode (one token per step) is **memory-bound** (weights streamed from HBM each step), so fusion and bandwidth utilisation matter more than raw FLOPs; prefill is more compute-bound. Module 40 returns to these.

### Debugging checklist

1. Correctness first against PyTorch, with `atol`/`rtol` suitable for the dtype.
2. Test ragged sizes: `n` not divisible by `BLOCK`.
3. Test non-contiguous inputs, or assert contiguity.
4. Only then benchmark; use `do_bench` and report achieved GB/s or TFLOP/s versus hardware peak.
5. Profile with Nsight Systems/Compute (module 20) if far from the roofline.

---

## 5. Where next

Module 23 (GEMM ladder) and 24 (tensor cores) explain what `tl.dot` does underneath; module 25-27 cover the libraries you benchmark against; module 40 applies these kernels to inference.

## 6. Files

* `exercises.md` - 8 graded exercises and quiz.
* `cheatsheet.md` - one-page facts.
* `code/` - runnable (untested) examples.
