# Module 26 - CUTLASS and CuTe

> **Honesty note.** Nothing in this module was compiled or run on a GPU when it was written.
> The one exception: `code/01_layout_sim.py` is plain Python and its output was checked on a laptop.
> Every `.cu` file and the CuTe DSL `.py` file is **untested**; each comes with "expected behaviour" reasoning.
> CUTLASS moves fast. Where I am unsure of an exact name or signature I say so; check the docs and the
> `examples/` and `media/docs` folders of your CUTLASS checkout. Numbers like "typically 70-90% of peak" are
> *illustrative ranges*, not measurements. No URLs are given; search for the exact titles quoted.

## Goal

By the end you can: (1) explain the CUTLASS tile hierarchy (threadblock / warp / instruction) and why it
exists; (2) read and write **CuTe layouts** and use them to partition tensors; (3) write a small GEMM in CuTe;
(4) instantiate CUTLASS 2.x and 3.x GEMMs, and tell them apart; (5) understand how epilogue fusion
(bias, activation, scaling) is expressed; (6) benchmark kernels with the **CUTLASS profiler**;
(7) read a first kernel in the **CuTe DSL** (Python).

## Prerequisites

| Need | Where |
|---|---|
| Kernels, grids, blocks, threads | repo examples 001-003 |
| Shared memory + tiling | 004-008 (tiled matmul), 014 matrix transpose (bank conflicts) |
| Reductions / scans / sync | 009-016 |
| Matrix multiply intuition | `Matrix Multiplication` early commit; module on GEMM fundamentals elsewhere in this curriculum |
| C++ templates (basic), `nvcc` | comfortable reading `template <class T>` and `using` aliases |

Hardware: any NVIDIA GPU to *read*; sm_80+ (Ampere) recommended for tensor-core examples; sm_90a (Hopper) for file 05.

**Time estimate:** 25-35 hours (lessons 1-4: ~8h; lessons 5-7: ~10h; 8-10: ~10h; exercises: ~6h).

## Lessons

1. Why CUTLASS exists: GEMM as the engine of everything
2. The tile hierarchy: threadblock -> warp -> instruction
3. Tensor cores and MMA instructions in one page
4. CUTLASS 2.x: the template parameter pyramid
5. CuTe I: layouts (shape, stride) - the single most important idea
6. CuTe II: layout algebra - coalesce, composition, complement, divide
7. CuTe III: tensors, tiling, partitioning, copy and gemm
8. Writing a GEMM with CuTe (walkthrough of `code/03_cute_sgemm.cu`)
9. CUTLASS 3.x: collectives, kernel schedules, Hopper (TMA, WGMMA, clusters)
10. Epilogues and fusion: from `alpha*AB+beta*C` to the Epilogue Visitor Tree
11. The CUTLASS profiler: measuring and choosing kernels
12. CuTe DSL in Python
13. Where CUTLASS sits among cuBLAS, cuBLASLt, Triton, FlashAttention

---

## Lesson 1 - Why CUTLASS exists

**Intuition.** A GEMM (general matrix multiply) `C = A x B` is the main workload of deep learning: linear
layers, attention projections, MLPs, convolutions-as-GEMM. cuBLAS gives you a fast, closed-source GEMM.
But real models need *variants*: fused bias+GELU, FP8 with per-row scales, grouped GEMM for mixture-of-experts,
unusual layouts. You cannot open cuBLAS and edit it. CUTLASS ("CUDA Templates for Linear Algebra Subroutines")
is NVIDIA's open-source C++ template library that exposes the *same building blocks* NVIDIA uses, so you can
assemble or modify a GEMM.

```
   cuBLAS / cuBLASLt          CUTLASS                     Triton / CuTe DSL
   (closed binary)            (open C++ templates)        (Python-level kernel languages)
   call a function  ------>   compose building blocks --> write tile-level code, compiler schedules
   least control                most control, most work     middle ground
```

**Cost model, worked numbers.** GEMM with M=N=K=4096 does `2*M*N*K = 2 * 4096^3 = 137.4 GFLOP`
(factor 2: one multiply + one add per term). Minimum data moved in FP16 = (MK + KN + MN) * 2 bytes
= 3 * 16.8M * 2 = ~100.7 MB. Arithmetic intensity = 137.4e9 / 100.7e6 = ~1365 FLOP/byte. A modern GPU's
ridge point (peak FLOPs / peak bandwidth) is typically in the low hundreds of FLOP/byte, so large GEMM is
**compute-bound** - *if* you reuse data through shared memory and registers. That reuse is exactly what tiling
does (examples 005-008). CUTLASS is "tiling, industrialised".

Small-M GEMMs (LLM decoding, M=1..16) flip this: intensity drops to ~M FLOP/byte-ish and you are
**memory-bound**. Then tile shapes must change (Lesson 11, split-K / stream-K).

## Lesson 2 - The tile hierarchy

**Intuition.** One giant matrix is chopped into smaller and smaller pieces, each owned by a bigger-to-smaller
hardware unit. Each level loads its pieces from the next-slower memory into the next-faster one.

```
 Global C (M x N)
 +----------------------------------------------------------+
 | CTA tile (threadblock tile) e.g. 128 x 128   [owned by 1 CTA = thread block]
 |  +-----------------+-----------------+
 |  | warp tile 64x64 | warp tile 64x64 |   [owned by 1 warp = 32 threads]
 |  |  +----+----+    |                 |
 |  |  |16x8|16x8|... |  <- instruction tile: ONE tensor-core MMA op (e.g. m16n8k16)
 |  |  +----+----+    |                 |
 |  +-----------------+-----------------+
 |  | warp 64x64      | warp 64x64      |
 |  +-----------------+-----------------+
 +----------------------------------------------------------+
 Memory:   GMEM --(cp.async / TMA)--> SMEM --(ldmatrix)--> REGISTERS --(mma)--> accumulators in REGISTERS
```

| Level | Typical size (Ampere FP16) | Owner | Operand lives in | CUTLASS name (2.x) |
|---|---|---|---|---|
| Threadblock tile | 128x128x32 | one CTA, 128-256 threads | shared memory | `ThreadblockShape` |
| Warp tile | 64x64x32 | one warp | registers (after `ldmatrix`) | `WarpShape` |
| Instruction | 16x8x16 | warp-wide MMA | registers | `InstructionShape` |

The three numbers are (M, N, K). K is the *reduction* dimension: a CTA loops over K in steps of the K-tile,
accumulating into the same C tile ("mainloop").

**Worked numbers.** CTA tile 128x128x32, FP16 inputs (2 bytes). Per K-step it loads A: 128*32*2 = 8 KiB and
B: 32*128*2 = 8 KiB, total 16 KiB, and does 2*128*128*32 = 1,048,576 FLOP. Intensity vs. GMEM = 1,048,576 /
16,384 = **64 FLOP/byte** from just this level (before caches). Compare a 32x32 tile: loads 4 KiB, does 65,536
FLOP -> 16 FLOP/byte. Bigger tile = more reuse. The limit is shared memory and registers:
with 3 pipeline stages, 128x128x32 FP16 needs 3 * 16 KiB = 48 KiB smem.
Warps per CTA = (128/64)*(128/64) = 4 warps = 128 threads. Accumulator per thread =
64*64 / 32 = 128 FP32 registers (just for C!) - this is why bigger warp tiles spill.

**What the hardware does.** Each SM (streaming multiprocessor) has a fixed shared memory and register file
(sizes vary by architecture; check your GPU's datasheet). Tile size decides how many CTAs fit per SM
("occupancy"). Big tiles -> few CTAs per SM but great reuse; small tiles -> more latency hiding but less reuse.
Choosing this trade-off is the whole game, and why the profiler (Lesson 11) sweeps tile shapes.

**Pipelining ("stages").** While tensor cores work on K-tile *k*, async copies fetch tile *k+1*, *k+2*.
```
 time ->   |load k0|load k1|load k2|...
                    |  mma k0  |  mma k1  |  mma k2 |
 "3 stages" = 3 smem buffers in flight. Ampere: cp.async. Hopper: TMA + mbarriers.
```

## Lesson 3 - Tensor cores in one page

**Intuition.** A CUDA core does one FMA (fused multiply-add) on scalars. A tensor core does a small
*matrix* multiply-accumulate `D = A*B + C` per instruction. The warp cooperates: no single thread holds a whole
tile; each holds a **fragment** (a fixed, hardware-defined slice of the operand).

```
 mma.sync.aligned.m16n8k16 (Ampere, FP16 in, FP32 acc)
     A: 16x16   B: 16x8   C/D: 16x8        = 16*8*16 = 2048 MACs = 4096 FLOP per warp instruction
 Which thread holds which element? Fixed by the PTX ISA spec  ->  CuTe encodes this as a Layout.
```

Key facts: input types (FP16, BF16, TF32, INT8, FP8 on newer parts) vs accumulator (usually FP32 or INT32);
Hopper adds **WGMMA** (warpgroup MMA: 4 warps = 128 threads issue one asynchronous bigger MMA reading operands
from shared memory, e.g. m64nNk16); Blackwell adds further instructions (`tcgen05`/TMEM) - consult docs for
the details, I do not reproduce them here.

**Why CuTe matters here.** The thread-to-element map of every MMA instruction is a layout. CuTe's `MMA_Atom`
packages "instruction + its layouts", so tiling across atoms is just layout algebra, with no hand-written index math.

## Lesson 4 - CUTLASS 2.x: the template parameter pyramid

CUTLASS 2.x (the `cutlass::gemm::device::Gemm` API) is a *pyramid* of nested templates:

```
 device::Gemm            <- launch / argument handling (what you instantiate)
   kernel::Gemm          <- one CTA's program
     threadblock::MmaPipelined / MmaMultistage   <- mainloop over K, stages, smem iterators
       warp::MmaTensorOp                         <- warp tile loops over instructions
         arch::Mma<16,8,16,...>                  <- one PTX mma
     epilogue::threadblock::Epilogue              <- accumulators -> alpha*acc+beta*C -> store
```
`code/04_cutlass2x_gemm.cu` instantiates this with `GemmShape<128,128,32>` / `<64,64,32>` / `<16,8,16>`.

Strengths: mature, huge variety of kernels, what many libraries still ship. Weakness: layouts and thread
mappings are hard-coded in *C++ iterator classes*; adding a new layout or instruction means writing new
iterators, which is expert work. CUTLASS 3.x (next) replaced this plumbing with CuTe.

| | CUTLASS 2.x | CUTLASS 3.x |
|---|---|---|
| Namespace entry | `cutlass::gemm::device::Gemm` | `GemmUniversalAdapter<GemmKernel>` + `CollectiveBuilder` |
| Layout machinery | per-operand iterator classes | CuTe `Layout`/`Tensor` |
| Tile description | `GemmShape<M,N,K>` x3 | `Shape<_M,_N,_K>` CTA tile + cluster shape |
| Targets | Volta..Ampere (works on newer via SM80 path) | Hopper/Blackwell-era features (TMA, WGMMA, clusters), also Ampere |
| Customisation | subclass templates | compose a "collective mainloop" + "collective epilogue" |

## Lesson 5 - CuTe I: layouts

**Intuition.** Memory is a 1-D tape of numbers; a "matrix" is just a rule that says *where on the tape*
element (row, col) lives. CuTe makes that rule a first-class object: a **Layout = Shape : Stride**.
Offset = sum of (coordinate_i * stride_i).

```
 Layout (4,6):(1,4)   column-major           Layout (4,6):(6,1)   row-major
   col->  0  1  2  3  4  5                      col->  0  1  2  3  4  5
 row0      0  4  8 12 16 20                    row0      0  1  2  3  4  5
 row1      1  5  9 13 17 21                    row1      6  7  8  9 10 11
 row2      2  6 10 14 18 22                    row2     12 13 14 15 16 17
 row3      3  7 11 15 19 23                    row3     18 19 20 21 22 23
   offset(2,3) = 2*1 + 3*4 = 14                   offset(2,3) = 2*6 + 3*1 = 15
```
(These tables are exactly what `code/01_layout_sim.py` prints. Run it.)

Vocabulary: **shape** = extents per mode; **stride** = step in memory per mode; **mode** = one axis (a
position in the tuple); **rank** = number of top-level modes; **size** = product of the shape (number of
logical elements); **cosize** = largest offset + 1 (memory span). Padding (`(4,6):(1,5)`) gives size 24, cosize 29.

**Nesting is the superpower.** A mode's shape may itself be a tuple: `((2,2),(2,3)):((1,4),(2,8))`
is a 4x6 matrix whose rows are split (2,2) and columns (2,3) - a *tiled* layout where 2x2 blocks sit contiguously.
Any "hierarchical" arrangement (swizzles aside) is expressible. Integer coordinates are unrolled
**colexicographically** (leftmost mode varies fastest), so a 1-D index can address a multi-mode layout.

**Static vs dynamic.** `Int<4>{}` (printed `_4`) is a compile-time integer; plain `4` is runtime. Static
shapes/strides let the compiler fold all index math into constants, the key to speed. Alias `_1,_2,_4,_8,_16,_32,_64,_128...` exist in `cute`.

**Cost model.** A layout is zero-cost abstraction: it holds no data. A `Tensor` = engine (pointer) + layout.
Indexing `t(i,j)` compiles to `ptr[i*s0 + j*s1]`; with static strides, one add and maybe a shift.

**Swizzle (preview).** To avoid shared-memory bank conflicts (example 014!), CuTe composes a
`Swizzle<B,M,S>` functor with a layout, XOR-ing some index bits so a column access lands on different banks.
Swizzle parameters are fiddly; start with CUTLASS's provided canonical smem layout atoms and read their docs.

```cpp
// code/02_cute_layouts.cu
auto col = make_layout(make_shape(4, 6), make_stride(1, 4));
print_layout(col);                 // draws the offset grid
int o = col(2, 3);                 // 14
```

## Lesson 6 - CuTe II: layout algebra

Layouts are functions, so they compose. The four operations to know (informal definitions; check the
CuTe docs "Layout Algebra" for the exact rules and divisibility conditions):

| Operation | Plain English | Use |
|---|---|---|
| `coalesce(L)` | merge adjacent modes that are contiguous, drop size-1 | simplify; `(2,4):(1,2)` -> `8:1` |
| `composition(A,B)` | `A(B(i))`: feed B's outputs into A as coordinates | re-index a layout; basis of everything below |
| `complement(L, M)` | the layout that enumerates "the rest" of 0..M not hit by L | find the repeats when tiling |
| `logical_divide(L, Tiler)` | split L into (tile, rest-of-tiles) | partition a big tensor into tiles |

```
 logical_divide of a length-12 line by tile 4:       result modes: (TILE, NUM_TILES)
   idx: 0 1 2 3 | 4 5 6 7 | 8 9 10 11                  = (4,3):(1,4)
        tile 0     tile 1     tile 2            tile coordinate -> which block; in-tile coord -> element in block
```
Practical rewrites you will actually call: `local_tile` (pick this CTA's tile), `local_partition` (give each
thread its slice), `zipped_divide`, `tiled_divide` (variants that arrange the result modes differently),
`flat_divide`. In practice, 90% of CuTe code is `local_tile` + `local_partition` + `partition_fragment_*`.

The pure-Python model in `code/01_layout_sim.py` implements evaluation and `coalesce` only; try
Exercise 3 to add `logical_divide` for 1-D.

## Lesson 7 - CuTe III: tensors, tiling, partitioning, copy, gemm

```
 gmem tensor mA (M,K) ---local_tile(CTA coord)---> gA (BLK_M, BLK_K, k_tiles)
 smem tensor sA (BLK_M, BLK_K)
 gA ---local_partition(thread layout tA, tid)---> tAgA (THR_M, THR_K, k_tiles)   "this thread's loads"
 sA ---local_partition(thread layout tC, tid, Step<_1,X>)---> tCsA (THR_M, BLK_K)   "this thread's compute operands"
 cute::copy(tAgA(_,_,k), tAsA);        // element-wise cooperative copy
 cute::gemm(tCsA, tCsB, tCrC);         // tCrC(m,n) += sum_k tCsA(m,k)*tCsB(n,k)
```
Notation: `tAgA` = "thread-partition of A, **g**lobal". `X` in a `Step<>` means "ignore this mode of the
tiler", `_` as a coordinate means "keep this whole mode" (so the K-tile index stays free for the loop).
Naming convention `t<Operand><Source>` is used throughout CuTe tutorials; adopt it.

Higher-level CuTe uses `TiledCopy` (a copy atom - e.g. `cp.async` 16-byte, `ldmatrix`, TMA - plus thread/value
layouts) and `TiledMMA` (an MMA atom replicated over warps). `thr_mma.partition_A(gA)` then yields exactly the
fragment each thread must hold for the tensor-core instruction. The structure of the program does not change
between SIMT FMA and tensor-core MMA; only the *atom* changes. That is the CuTe payoff.

## Lesson 8 - Writing a GEMM with CuTe

Walk through `code/03_cute_sgemm.cu` (FP32 SIMT, structure after the CuTe tutorial `sgemm_1`).

Setup: C(1024x1024) = A(1024x256) * B; CTA tile 128x128x8; 256 threads; thread grid for compute 16x16 so each
thread owns 128/16 = 8 rows and 8 columns -> an **8x8 register tile = 64 FP32 accumulators**.

```
 per K-tile iteration (BLK_K = 8):
   1) all 256 threads copy A(128x8) and B(128x8) gmem -> smem   (each thread: 4 floats of A, 4 of B)
   2) __syncthreads()
   3) each thread: for k in 0..7: acc(8x8) += a(8) outer b(8)   -> 64 FMAs per k, from 16 smem reads
   4) __syncthreads()
```
**Cost model.** Per K-tile per CTA: FLOP = 2*128*128*8 = 262,144. GMEM bytes = (128*8 + 128*8)*4 = 8 KiB ->
32 FLOP/byte at CTA level. Per thread per k-step: 64 FMA for 16 smem loads = 4 FMA per smem load; smem
bandwidth, not FMA throughput, is the early ceiling - which is why real kernels use *vectorised* loads,
register double-buffering and (for tensor cores) `ldmatrix`.

**Expected behaviour.** Result matches a CPU reference to ~1e-3 (FP32 reassociation). It will be faster than a
naive kernel (examples 005/006) but typically well below cuBLAS: no vector loads, no double buffering, FP32
SIMT (no tensor cores; note cuBLAS may use TF32 only if enabled). Exercise 5 asks you to measure the gap.

**Constraints.** M, N multiples of 128 and K multiple of 8 (no predication). Real CuTe kernels add
`make_identity_tensor` + predicates for ragged edges. Check the tutorial for the predicated version.

**Going to tensor cores** (conceptually): replace `tC` thread layout + `gemm` on SIMT with
`TiledMMA` built from `MMA_Atom<SM80_16x8x16_F16F16F16F16_TN>` (atom name from memory; confirm in
`cute/arch/mma_sm80.hpp`), replace `copy` with `TiledCopy` using `SM80_CP_ASYNC_CACHEALWAYS<uint128_t>`
(also verify), use a swizzled smem layout, and `partition_fragment_A/B/C`. The CuTe tutorial series
(`sgemm_2`, `tiled_copy`) shows each step.

## Lesson 9 - CUTLASS 3.x: collectives and Hopper

**Intuition.** 3.x splits a GEMM kernel into three pluggable pieces:

```
 GemmUniversal  (kernel: how CTAs/warps are *scheduled*, e.g. warp-specialised, persistent)
   |-- CollectiveMainloop   (how to load A,B and issue MMA over K: TMA / cp.async, stages, WGMMA / mma.sync)
   `-- CollectiveEpilogue   (how to turn accumulators into D: scaling, fusion, store, TMA store)
 GemmUniversalAdapter<GemmKernel>   (host-side: Arguments, can_implement, initialize, run)
```
`CollectiveBuilder` is a *factory*: give it element types, layouts, alignment, tile shape, cluster shape,
stage count, schedule -> it builds a reasonable collective. `code/05_cutlass3x_gemm_sm90.cu` uses it.
Use `Auto` options first; override one at a time when profiling shows a reason.

**Hopper features (what the hardware does).**

| Feature | Idea | Why it helps |
|---|---|---|
| **TMA** (Tensor Memory Accelerator) | one thread issues a bulk async tensor copy gmem<->smem described by a tensor map | frees threads from address math and issue slots |
| **WGMMA** | warpgroup (128 threads) async MMA reading operands from smem | larger MMA tiles, overlap with other work |
| **Thread-block clusters + multicast** | CTAs in a cluster share smem (DSMEM); one TMA load can multicast to many CTAs | cuts duplicate gmem reads of A/B across CTAs |
| **Warp specialisation** | producer warp(s) do TMA loads; consumer warpgroups do MMA | loads and math overlap explicitly |
| **Persistent kernels** | launch ~#SMs CTAs, each loops over many output tiles | amortises launch/prologue costs |
| **FP8** | 8-bit float (E4M3/E5M2) inputs, FP32 accumulate, per-tensor/row/block scales | 2x math rate vs FP16 on supporting parts |

Kernel schedule names (e.g. `KernelTmaWarpSpecializedCooperative`, `...Pingpong`) exist in 3.x; I believe
that is right but confirm the exact spellings in your version. *Cooperative*: two consumer warpgroups
split one tile. *Pingpong*: consumers alternate tiles so one's epilogue overlaps another's MMA.

**Cost model: why clusters help.** Tile 128x128, K=4096, FP16, 2-CTA cluster sharing the same A tile
(CTAs on adjacent N-tiles): without multicast each CTA reads its A slab: 128*4096*2 = 1 MiB twice. With
multicast: read once -> A traffic halves, B unchanged: total (A+B) reads drop from 4 MiB to 3 MiB per pair, a 25% cut.

**Other 3.x variants worth knowing exist:** grouped GEMM (many independent problem sizes in one launch - MoE),
batched GEMM, stream-K / split-K scheduling (fix tail effects, small-M), block-scaled GEMM for low-precision
formats, sparse (2:4 structured) GEMM. Read the "Functionality" docs page for what your version supports.

## Lesson 10 - Epilogues and fusion

**Intuition.** After the mainloop the accumulator holds `A*B` in registers. Writing it to memory and then
launching another kernel for `+bias, GELU` costs a full extra read+write of C. **Fusing** the elementwise work
into the epilogue does it while the data is still in registers.

```
 UNFUSED                                      FUSED (epilogue)
 GEMM --write C--> HBM                        GEMM --acc in regs--> +bias --> GELU --> convert fp16 --> store
 HBM --read C--> bias+GELU kernel --write-->  (one write of D, bias read once per column)
 traffic for 4096x4096 fp16 C (33.5 MB):      traffic: 1 write (33.5 MB) vs  write+read+write = 100.7 MB
                                              -> the post-GEMM part is ~3x less memory traffic
```
At large K the GEMM time dominates and the saving is a few percent; at small K or in memory-bound cases (decode)
it matters more. Illustrative only, so measure.

**2.x:** epilogue is `epilogue::thread::LinearCombination<ElementOut, Count, ElementAcc, ElementCompute>`
(computes `alpha*acc + beta*C`) and siblings such as `LinearCombinationRelu`, `LinearCombinationGELU`
(names from memory; look under `cutlass/epilogue/thread/`). Passed as the `EpilogueOutputOp` template argument.

**3.x Epilogue Visitor Tree (EVT).** A fusion is described as an expression tree of nodes evaluated per output
element/fragment. The names I'm fairly (not fully) sure of live in `cutlass::epilogue::fusion`:
`Sm90EVT<Compute, Children...>`, `Sm90AccFetch` (the accumulator), `Sm90SrcFetch` (the C source),
`Sm90ScalarBroadcast`, `Sm90RowBroadcast`, `Sm90ColBroadcast`, `Sm90Compute<Op, ...>`. Pseudo-structure of
`D = relu(alpha * acc + bias_row)`:

```
              Sm90Compute<relu>
                    |
              Sm90Compute<plus>
              /               \
   Sm90Compute<multiplies>    Sm90RowBroadcast (bias)
      /            \
 ScalarBroadcast  AccFetch
   (alpha)         (acc)
```
Common fusions also have ready-made pre-built operations (e.g. "linear combination with activation/bias")
that you pass to the epilogue builder, and the builder constructs the EVT for you. Use these first;
hand-write an EVT only for exotic needs (per-row dequant scales, auxiliary outputs for backward, amax reduction for FP8).

## Lesson 11 - The CUTLASS profiler

The repo contains `tools/profiler`, built as `cutlass_profiler`. Workflow (`code/07_profiler_commands.sh`):

1. Configure CMake for **one** architecture (`-DCUTLASS_NVCC_ARCHS=...`). Building all kernels for all archs is very slow.
2. Optionally filter with `-DCUTLASS_LIBRARY_KERNELS=<name patterns>`.
3. Run `cutlass_profiler --operation=Gemm --m= --n= --k= --A=f16:column ...`; it sweeps matching kernels and
   prints runtime and GFLOP/s, optionally writes CSV (`--output`).
4. Read the kernel name: it encodes opclass, instruction, dtype, tile, K-tile and stages
   (e.g. `128x128_32x3` = CTA 128x128, K-tile 32, 3 stages).

**Interpreting results.** GFLOP/s = 2*M*N*K / time. Compare to your GPU's *datasheet* peak for the dtype
(find the exact number in NVIDIA's spec sheet for your card; well-tuned large GEMMs typically land somewhere
in the range of roughly 60-90% of peak, illustrative). If far lower, suspect: wrong alignment
(unaligned pointers force slow paths), too-small problem (wave quantisation: #tiles not a multiple of #SMs),
or clock throttling.

**Wave quantisation, worked.** 4096x4096 output with 128x128 tiles = 32*32 = 1024 tiles. A GPU with 108 SMs and
one CTA/SM: 1024/108 = 9.48 waves -> 10 waves, last wave 48% full -> efficiency ~ 9.48/10 = 94.8%.
A 3072x3072 problem: 24*24 = 576 tiles / 108 = 5.33 -> 6 waves -> 88.9%. Stream-K and persistent
schedulers attack exactly this.

**Skinny GEMM (decode).** M=8, N=4096, K=4096 FP16: FLOP = 2*8*4096*4096 = 268 MFLOP; bytes ~ weights
4096*4096*2 = 33.5 MB (activations negligible). At, say, 2 TB/s bandwidth (illustrative) time >= 33.5e6/2e12 = 16.8 us
regardless of FLOPs: **memory-bound; speed = weight bytes / bandwidth**. This is why quantised weights (FP8/INT4)
speed up decode, and why you profile small-M separately with split-K-friendly tiles.

## Lesson 12 - CuTe DSL in Python

CUTLASS 4.x introduced the **CuTe DSL**: write CuTe-style kernels in Python (decorated functions, JIT-compiled
to GPU code), with the same layout/tensor concepts as C++ but without minutes-long C++ template compile times.
I am confident about: the `@cute.kernel` (device code) and `@cute.jit` (host launcher) decorators,
`import cutlass.cute as cute`, `cute.arch.thread_idx()/block_idx()`, and interop with PyTorch through DLPack
(`from_dlpack`). I am **not** certain of every signature (launch syntax, slicing helpers, compile caching) -
see `code/06_cute_dsl_elementwise.py`, its warnings, and the docs section titled "CuTe DSL" plus the Python
examples in the CUTLASS repo.

| | CUTLASS C++ | CuTe DSL |
|---|---|---|
| Compile time | minutes for big templates | seconds-ish JIT (qualitative) |
| Debuggability | template error walls | Python errors, printing |
| Peak performance | full | aims at parity for GEMM-class kernels (check current claims in docs) |
| Maturity | high | young, API moving |

Use the DSL to *prototype* a kernel's tile/layout choices, then port or keep it if performance suffices.

## Lesson 13 - CUTLASS in the ecosystem

| Tool | Choose it when |
|---|---|
| cuBLAS / cuBLASLt | standard GEMM, want best-effort peak with zero effort; cuBLASLt gives epilogue options and heuristics |
| CUTLASS | need a custom epilogue/dtype/layout, grouped GEMM, or to study how fast GEMM is built |
| Triton | fast Python prototyping of fused kernels, decent GEMM |
| CuTe DSL | CUTLASS-level control from Python |
| FlashAttention-3 / FlashInfer-style kernels | attention; many are built on CUTLASS/CuTe internally |

Rule of thumb: benchmark cuBLAS first. Reach for CUTLASS only when cuBLAS cannot express your operation
or loses on your shapes.

## Common pitfalls

1. **Alignment.** Tensor-core kernels assume operand pointers/leading dims aligned (typically 16 bytes). Violating it -> `can_implement` fails or slow fallback.
2. **Layout letters.** "TN"/"NT" naming varies by library: draw the strides yourself.
3. **Accumulator type.** FP16 accumulate can overflow/lose precision; default to FP32.
4. **Architecture mismatch.** `-arch=sm_90` vs `sm_90a`: Hopper-specific instructions (WGMMA/TMA paths) need the `a` variant.
5. **Compile time.** Instantiating hundreds of kernels is slow. Filter.
6. **Benchmarks.** Warm up, use CUDA events, fix clocks if you can, report TFLOP/s not ms.

## Files in `code/`

| File | What | Tested? |
|---|---|---|
| `01_layout_sim.py` | pure-Python layout evaluator + coalesce | yes (output pasted in Lesson 5 tables) |
| `02_cute_layouts.cu` | CuTe layouts/tensors/tiling on host | no |
| `03_cute_sgemm.cu` | complete CuTe SIMT GEMM | no |
| `04_cutlass2x_gemm.cu` | 2.x device GEMM, tensor cores | no |
| `05_cutlass3x_gemm_sm90.cu` | 3.x CollectiveBuilder GEMM, Hopper | no, version-sensitive |
| `06_cute_dsl_elementwise.py` | CuTe DSL kernel | no, API young |
| `07_profiler_commands.sh` | build/run profiler | no |

## References (titles only; search by exact name)

- NVIDIA CUTLASS repository: `media/docs` (CuTe layout, layout algebra, tensors, MMA atoms docs) and `examples/`, `test/unit/cute`.
- NVIDIA technical blog / GTC talk: "CUTLASS: Fast Linear Algebra in CUDA C++" (2.x design) and GTC sessions on CUTLASS 3.x / CuTe.
- Paper: "FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision" (uses CUTLASS/CuTe on Hopper).
- CUDA C++ Programming Guide; PTX ISA (mma, wgmma, cp.async.bulk sections).
- Blog series: "CUTLASS Tutorial: Fast GEMM with WGMMA on NVIDIA Hopper GPUs" (Colfax Research).
- Series: "CuTe layout algebra" by Cris Cecka (cuTe docs notes; check repository docs).
