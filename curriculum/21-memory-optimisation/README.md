# Module 21 - Memory Optimisation Deep Dive

> **HONESTY NOTICE.** Everything in `code/` was written without access to a GPU or `nvcc`. **None of it has been compiled or run.** Each lesson gives *expected-behaviour reasoning* (formulas and worked arithmetic), not measured results. All numbers labelled "typical" or "illustrative" are ranges you should reproduce on your own card. If a build error appears, treat it as an exercise: fix it and note what you changed. Where an API detail is uncertain, this text says so and points you to the CUDA C++ Programming Guide, the CUDA Runtime API reference, or the PTX ISA document (find them by those exact titles on NVIDIA's docs site).

## Goal

Almost every kernel you will write for LLM inference (attention, layernorm, softmax, KV-cache reads, dequantisation, embeddings) is **memory-bound**: it is limited by how fast bytes move, not by arithmetic. After this module you can:

1. Predict, from a kernel's access pattern, how many bytes the hardware really moves vs. how many you needed.
2. Fix uncoalesced access, bank conflicts, and register spills.
3. Use vector loads, `cp.async` and (conceptually) TMA to overlap memory with compute.
4. Climb a "kernel ladder" from naive to near-bandwidth-limit and know when to stop.
5. Read Nsight Compute memory metrics and tie them to code.

## Prerequisites (repo examples)

| Need | Repo example |
|---|---|
| Launching kernels, threads/blocks/grid, indexing | 001 - 004 |
| Matrix multiply, tiling intuition | Matrix Multiplication (early commits), 011-013 |
| Shared memory + `__syncthreads` | the tiled examples in 005 - 013 |
| Matrix transpose (we go deeper) | 014-Matrix-Transpose |
| Stream compaction, bitonic sort, game of life (stencil access patterns) | 015, 016, 017 |

If an example number above does not match its folder contents, check the folder README; the point is: you must already be comfortable writing a kernel with `threadIdx/blockIdx`, `cudaMalloc/cudaMemcpy`, and `__shared__`.

**Time estimate:** 10 - 14 hours (about 1.5 hours reading per lesson, plus 5 hours on exercises and profiling).

## Lesson list

1. The memory hierarchy and the bytes-moved mindset
2. Coalescing: how a warp talks to DRAM
3. Vectorised loads (`float2`, `float4`)
4. Shared memory and bank conflicts
5. L2 and L1 behaviour: caches, sectors, residency
6. Asynchronous copies: `cp.async`, pipelines, and TMA (concept)
7. Registers, occupancy, and spilling
8. Constant, read-only and texture memory
9. The memory-bound kernel ladder (capstone: reduction)
10. Profiling checklist (Nsight Compute)

---

## Lesson 1 - The memory hierarchy and the bytes-moved mindset

### Intuition
A GPU is a huge kitchen with thousands of cooks (threads) and a warehouse far away (DRAM). Cooks are fast; the warehouse trip is slow. Good kernels (a) make each trip carry a full truckload, (b) reuse what is already in the kitchen, (c) keep cooks busy while trucks are on the road.

**Definitions.**
- **Warp**: 32 threads that execute one instruction together (SIMT).
- **SM (streaming multiprocessor)**: one of ~tens-to-100+ compute units on the chip; each runs many warps.
- **DRAM / global memory / HBM / GDDR**: the big off-chip memory. High bandwidth, high latency (hundreds of cycles).
- **Bandwidth**: bytes per second moved. **Latency**: time for one request to return.

### Diagram

```
 thread ──> REGISTERS (per-thread, ~1 cycle)           ~64K x 4B per SM
   │
   ├──> SHARED MEMORY (per-block, on-chip, ~20-30 cyc) ┐ same physical SRAM pool
   ├──> L1 CACHE (per-SM, on-chip)                     ┘ per SM (split configurable)
   │
   ├──> L2 CACHE (whole chip, shared by all SMs)       tens of MB on recent datacentre GPUs
   │
   └──> DRAM (HBM/GDDR)  ~hundreds of cycles          GBs; ~1-3+ TB/s on datacentre parts
   
 Special read paths: constant cache (64 KB __constant__), read-only/texture path.
 Local memory = per-thread spill/array space, physically lives in L1/L2/DRAM.
```

### Cost model
Time of a memory-bound kernel is approximately:

    t ≈ bytes_actually_moved / achievable_bandwidth

- *Achievable* bandwidth is typically ~80-92% of the spec-sheet peak on a plain copy kernel (illustrative range; measure with a copy kernel on your own GPU - that is your real ceiling).
- Worked example: vector add `c = a + b` on N = 2^26 floats (67,108,864). Bytes needed = 3 arrays x 4 B x N = 805,306,368 B ≈ 0.805 GB. If your measured copy ceiling is 1000 GB/s, the floor time is 0.805 / 1000 s = 0.805 ms. Arithmetic is N adds - trivial. If your kernel takes 2 ms, you are at ~40% of the ceiling and the *only* question is "which bytes were wasted or which stalls were exposed?"
- **Arithmetic intensity** = FLOPs / bytes moved. Vector add: 1 FLOP / 12 B = 0.083. A GPU needs intensity in the tens to hundreds to become compute-bound, so vector add, reduction, layernorm, softmax, and decode-time attention are all memory-bound.

### What the hardware does
DRAM is read in **32-byte sectors**; the L2 and L1 track data in **128-byte cache lines made of four sectors**. You cannot fetch 4 bytes alone: you fetch at least a 32 B sector. This single fact drives Lessons 2 and 3.

### Code
Measure your own ceiling first: run `code/02_vectorized.cu` and note the best GB/s. Every later number is judged against it. Query spec peak with `cudaDeviceGetAttribute` (`cudaDevAttrMemoryClockRate`, `cudaDevAttrGlobalMemoryBusWidth`): peak GB/s ≈ 2 x memClock(kHz) x 1e3 x busWidth(bits)/8 / 1e9 for double-data-rate memory (check the formula against your card's spec sheet; HBM reporting can be unintuitive).

---

## Lesson 2 - Coalescing: how a warp talks to DRAM

### Intuition
When a warp executes `x = in[i]`, the 32 lanes issue 32 addresses at once. The hardware merges them into as few 32-byte sectors as possible. If lane k reads element base+k (4 B each), the warp covers 128 contiguous bytes = 4 sectors = one cache line: **perfect, 100% efficiency**. If lane k reads base + 32*k, each lane lands in a different line: 32 lines, 32 sectors = 1024 B fetched to use 128 B: **12.5% efficiency**.

### Diagram

```
Coalesced (stride 1), one warp, floats:
 lane:   0  1  2  3 ... 31
 addr:  [b][b+4][b+8]...[b+124]   -> one 128B line -> 4 sectors, 128/128 useful

Strided (stride 2 floats = 8 B):
 addr:  b, b+8, b+16, ... b+248   -> 256 B span -> 8 sectors, 128 useful of 256  (50%)

Strided (stride >= 8 floats = 32 B):
 each lane in its own sector -> 32 sectors = 1024 B fetched, 128 useful (12.5%)

Misaligned (offset by 1 float):
 addr: b+4 ... b+128 -> straddles two 128B lines, 5 sectors touched: 160 B for 128 useful (80%)
```

### Cost model
    efficiency = useful_bytes / (sectors_touched x 32)

| Pattern (float, warp) | sectors | fetched | efficiency | slowdown if BW-bound |
|---|---|---|---|---|
| stride 1 | 4 | 128 B | 100% | 1x |
| stride 2 | 8 | 256 B | 50% | ~2x |
| stride 4 | 16 | 512 B | 25% | ~4x |
| stride 8+ | 32 | 1024 B | 12.5% | ~8x |
| offset 1 | 5 | 160 B | 80% | ~1.25x |

(The caches soften this when neighbouring lanes' unused sectors are reused later; real slowdown is often smaller. That is why you *measure*.)

**The AoS vs SoA rule.** An array of structs `struct P{float x,y,z;}` read as `p[i].x` has stride 3 floats: ~33% efficiency on that field. Store a struct of arrays (`x[i]`, `y[i]`, `z[i]`) so a warp reads each field contiguously.

**2-D rule.** In a row-major matrix, make `threadIdx.x` walk the **column index** (fastest-varying). Swapping x and y is the classic 8-32x slowdown.

### What the hardware does
The load/store unit groups the warp's addresses per 128 B line and emits one request per line, sectors as needed. Nsight Compute reports "sectors per request" for global loads: ideal for 4-byte loads is 4; 32 means fully scattered.

### Code
`code/01_coalescing.cu` copies with stride 1,2,4,8,16,32 and with offsets 0,1,8. Expected: stride-1 hits your ceiling; each doubling of stride loses bandwidth until ~stride 8; offset-1 loses a small amount. Caveat in the file: `(i*stride) % n` is not a permutation for even strides, so treat it as qualitative. A cleaner exercise (Exercise 2) is to write a proper strided-access benchmark.

---

## Lesson 3 - Vectorised loads (`float2`, `float4`)

### Intuition
A `float4` load fetches 16 bytes per thread in a single instruction (SASS `LDG.E.128`) instead of four 4-byte instructions. A warp then moves 512 B per instruction. Fewer instructions to issue, fewer address calculations, and more bytes in flight per thread, which is exactly what you need to hide DRAM latency (Little's law, below).

### Diagram

```
scalar:   thread t:  LDG.32 [a+4t]                       1 instr / 4 B
float4:   thread t:  LDG.128 [a+16t]                     1 instr / 16 B

warp view (float4):  lane0:[0..15] lane1:[16..31] ... lane31:[496..511]  -> 512 B = 4 lines, still coalesced
```

### Cost model: Little's law
Bytes in flight needed = bandwidth x latency. Illustrative: 1500 GB/s x 600 ns ≈ 900 KB in flight across the chip. With ~100 SMs that is ~9 KB per SM. Four-byte loads need ~2,250 outstanding loads per SM; 16-byte loads need ~560. Vectors let fewer threads/warps saturate memory, freeing registers/occupancy for other uses. (The latency and SM count here are illustrative; plug in your GPU.)

### Rules
- Pointer must be aligned to the vector size (16 B for `float4`). `cudaMalloc` returns ≥256 B-aligned pointers; an offset like `p+1` breaks it. Misaligned vector access is an error/undefined behaviour.
- Element count must be divisible by 4, or use a vector body + scalar tail (see `copy4_tail`).
- For `half`/`bf16`, `float4` still moves 16 B = 8 halves. Reinterpret the pointer, then unpack. This is how quantised/half kernels in inference reach bandwidth.
- Don't expect miracles on a pure copy: the DRAM is already the limit; typical gain is small. The gain is larger when the scalar version was instruction-bound (small data types, low occupancy, many ops per element).

### Code
`code/02_vectorized.cu` compares scalar, `float2`, `float4`, and `float4 + tail`. Confirm the vector load by running `cuobjdump -sass ./vectorized | grep LDG` and looking for `.128`.

---

## Lesson 4 - Shared memory and bank conflicts

### Intuition
Shared memory is fast on-chip SRAM split into **32 banks**, each 4 bytes wide. Think of 32 cashier lanes. Word w (4-byte index) lives in bank `w % 32`. In one cycle each bank serves **one** word. If 32 lanes hit 32 *different* banks: one cycle. If several lanes hit *different words in the same bank*: those accesses serialise (an **n-way bank conflict** takes n cycles). If several lanes read the **same word**, it is a broadcast: free.

### Diagram

```
float tile[32][32]; lane t reads tile[t][0]  (column read)
 word index = t*32 + 0 -> bank (t*32) % 32 = 0 for all t  -> 32-way conflict

float tile[32][33]; lane t reads tile[t][0]
 word index = t*33     -> bank (t*33) % 32 = t           -> conflict-free

 bank:   0  1  2  3 ... 31
 pad 0:  all 32 lanes pile onto bank 0  [################]
 pad 1:  one lane per bank              [ # # # # # ... ]
```

### Cost model
Shared-memory time for an access ≈ (max lanes mapping to one bank, excluding same-word broadcasts) cycles. Worked example, transposing a 32x32 tile: read-by-column with no padding = 32-way conflict = 32x slower than the conflict-free access, per access. With `[32][33]` padding = 1x. Cost of the fix: 32 extra floats (128 B) per tile: negligible.

Other fixes: **swizzling** (XOR the column index with the row index: `col ^ row`) keeps the tile dense and conflict-free; it is what CUTLASS/CuTe and TMA use (Module on GEMM). For 8-byte (`double`/`float2`) and 16-byte accesses the hardware services a warp in multiple phases (half-warp / quarter-warp); the conflict analysis is per phase. Check the CUDA C++ Programming Guide "Shared Memory" section for exact rules on your architecture.

### Transpose, the canonical example
1. Naive: read coalesced, write strided (uncoalesced write: ≤12.5-25% efficiency on the write side).
2. Shared tile: both global accesses coalesced; but reading the tile by column conflicts 32-way.
3. Padded tile `[32][33]`: both global coalesced, shared conflict-free. Expected to land near copy bandwidth (typically within ~10-20%, illustrative).

### What the hardware does
Shared memory and L1 are the same SRAM pool per SM; the split is configurable (`cudaFuncSetAttribute` with `cudaFuncAttributeMaxDynamicSharedMemorySize` to use more than the default 48 KB of dynamic shared memory; exact limits vary per architecture - check the Programming Guide's compute-capability table).

### Code
`code/03_transpose_bank_conflicts.cu`: naive, shared, shared+padded; includes correctness check. Profile with Nsight Compute and compare the bank-conflict counters between kernels (metric names differ across versions; use `ncu --query-metrics` to search for "bank").

---

## Lesson 5 - L2 and L1 behaviour

### Intuition
Between your threads and DRAM sit two caches. **L1** is per-SM (shares SRAM with shared memory). **L2** is chip-wide and every global access goes through it. A cache hit costs far less latency and does not consume DRAM bandwidth. So: *reuse data while it is still in cache*.

### Diagram

```
        SM0        SM1   ...   SMn
       [L1]       [L1]         [L1]        <- per-SM, ~128-256 KB incl. shared (arch-dependent)
          \         |         /
           ======  L2 (chip-wide, tens of MB)  ======
                        |
                      DRAM
```

### Cost model: working set vs cache
- If a kernel's reused working set fits in L2, repeated passes cost L2 bandwidth (often ~2-4x DRAM bandwidth, illustrative) rather than DRAM.
- Worked example: reading a 16 MB table 100 times from many blocks. 16 MB < L2 (tens of MB) so after the first pass it is served from L2. Reading a 4 GB table cannot be cached: DRAM-bound.
- **Tile ordering / block rasterisation.** In GEMM, which output tiles run at the same time determines which A/B tiles are hot in L2. Launching blocks in a "swizzled" (grouped) order, e.g. processing 8x8 groups of tiles together instead of a whole row, can raise L2 hit rate. Same trick matters for stencils (017) and attention.
- **Streaming data**: data touched once should not evict reusable data. Loads like `__ldcs` (cache-streaming) and `__stcs`/`__stwt` store variants exist; check the Programming Guide "Load Functions Using Cache Hints" for the full list and semantics.
- **L2 persistence** (Ampere+): `cudaAccessPolicyWindow` in a stream/kernel-node attribute lets you mark a region as persisting in L2, with `cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, ...)` reserving space. Names are from the CUDA Runtime API; verify field names (`base_ptr`, `num_bytes`, `hitRatio`, `hitProp`, `missProp`) in the docs before using. Useful for e.g. a hot embedding table or KV prefix. Keep persistent size ≤ your measured benefit.
- **Thrashing**: if concurrent blocks together touch more than L2 holds before reuse, hit rate collapses. Shrink the concurrent footprint (smaller tiles, fewer blocks per wave, reorder).

### What the hardware does
Loads allocate in L1 by default on recent architectures for global reads; stores generally write through to L2 (L1 is not coherent across SMs). Do not rely on L1 for communication between blocks.

### Practice
Exercise 6: run a kernel that repeatedly reads an array of size S for S from 1 MB to 1 GB and plot GB/s vs S. Expect clear steps at the L1 size, then the L2 size, then DRAM. The step locations tell you your cache capacities empirically.

---

## Lesson 6 - Asynchronous copies: `cp.async`, pipelines, TMA (concept)

### Intuition
The classic tiled kernel does: load tile (global -> register -> shared), `__syncthreads`, compute, `__syncthreads`, repeat. While loading, the SM may idle; while computing, memory idles. **Software pipelining** overlaps them: while computing tile t, load tile t+1 into a second buffer. Ampere (sm_80) added **`cp.async`**: a PTX instruction that copies global -> shared **directly**, without staging through registers, and returns immediately; you wait later.

### Diagram

```
Classic (serial):
 time ->  [load t0][compute t0][load t1][compute t1][load t2]...

Double-buffered cp.async:
 load  :  [L0][L1][L2][L3]...
 compute:     [C0][C1][C2]...        (load of t+1 overlaps compute of t)

Buffers:   smem[0] <- being computed   smem[1] <- being filled by cp.async
```

### Cost model
Per tile: serial time = t_load + t_compute; pipelined steady-state ≈ max(t_load, t_compute). Worked example: t_load = 4 us, t_compute = 3 us per tile, 100 tiles: serial 700 us; pipelined ≈ 4 x 100 + 3 (prologue/epilogue) ≈ 403 us, about 1.7x faster. If t_compute is tiny (as in `04_cp_async.cu`, a plain sum) gain is small, since you were already memory-bound; pipelining pays when *both* sides are substantial, as in GEMM and attention.

Deeper pipelines use S stages (3-5 is common in GEMM) with `commit_group` / `wait_group N` semantics: "wait until at most N groups are still pending."

### API (CUDA C++ level)
The primitives in `<cuda_pipeline.h>` (from the CUDA C++ Programming Guide "Asynchronous Data Copies"):
- `__pipeline_memcpy_async(void* dst_shared, const void* src_global, size_t size_and_align)` (size 4, 8 or 16; 16 B bypasses L1 with `.cg`). An optional 4th `src_size` parameter allows zero-fill; verify in the docs.
- `__pipeline_commit()` closes the current batch ("group").
- `__pipeline_wait_prior(N)` waits until all but the N most recent groups are done.
- You still need `__syncthreads()` after the wait before *other threads* read what a thread copied.

A higher-level alternative is `cuda::pipeline` and `cuda::memcpy_async` from libcu++ (`<cuda/pipeline>`, `cooperative_groups::memcpy_async` with `cg::wait`). Check docs for the exact current spelling.

PTX level (for reference): `cp.async.ca/cg.shared.global`, `cp.async.commit_group`, `cp.async.wait_group N`.

### TMA (Tensor Memory Accelerator) - concept only
Hopper (sm_90) adds a hardware copy engine: a **single thread** describes an entire multi-dimensional tile (a "tensor map" created on the host with the driver API `cuTensorMapEncodeTiled`) and issues one instruction (`cp.async.bulk.tensor` in PTX); the TMA unit moves the whole tile global<->shared asynchronously, handles bounds (out-of-range zero fill), computes addresses and applies the swizzle. Completion is signalled through an **mbarrier** (shared-memory barrier object) rather than `wait_group`. Benefit: frees all threads from address arithmetic and register pressure, enabling "warp-specialised" kernels where one producer warp feeds TMA and consumer warps run tensor-core math. We do not write TMA code in this module (it needs sm_90 hardware and tensor-map setup); in the GEMM and FlashAttention modules you will meet it via CUTLASS/CuTe. Verify details in the PTX ISA document and CUDA Driver API reference.

### Code
`code/04_cp_async.cu`: classic vs double-buffered `cp.async`. It prints the sum so you can verify correctness. Expect near-equal times (memory-bound); the learning goal is the commit/wait/sync dance. In Exercise 5 you add real compute per tile and watch the overlap appear.

---

## Lesson 7 - Registers, occupancy, and spilling

### Intuition
Registers are the fastest memory: private per thread. Each SM has a fixed register file (commonly 65,536 32-bit registers on recent architectures; verify via `cudaDevAttrMaxRegistersPerMultiprocessor`) shared by all resident threads. Use more registers per thread -> fewer threads fit -> lower **occupancy** (resident warps / maximum warps). If the compiler runs out (hard limit 255 per thread), it **spills** values to **local memory**, which despite its name physically lives in the cache/DRAM hierarchy, so a spill is a slow store+load.

### Diagram

```
Register file per SM: 65,536 regs
 threads/block = 256
 regs/thread = 32  -> 8,192 regs per block -> 8 blocks fit  (register limit)
 regs/thread = 64  -> 16,384 per block     -> 4 blocks fit
 regs/thread = 128 -> 32,768 per block     -> 2 blocks fit
 regs/thread = 255 -> 65,280 per block     -> 1 block fits  (only 8 warps resident)
 (also bounded by max threads/SM, shared memory, max blocks/SM)
```

### Cost model
    blocks_by_regs = floor(65536 / (regs_per_thread x threads_per_block))
(Real allocation rounds per-warp to an allocation granularity, so use the occupancy API/spreadsheet for exact numbers.)

Worked example: 256 threads x 40 regs = 10,240 -> floor(65536/10240) = 6 blocks = 48 warps. Dropping to 32 regs gives 8 blocks = 64 warps, if the SM allows 64 warps.

**Higher occupancy is not always better.** Memory latency hiding needs enough bytes in flight (Lesson 3); a kernel with high ILP (instruction-level parallelism: many independent loads per thread, like `acc[K]` in `05_registers_spills.cu`) can reach full bandwidth at low occupancy. GEMM kernels intentionally run at 1-2 blocks/SM with 128-255 registers per thread.

### Tools
- `nvcc -Xptxas -v` prints registers, spill stores/loads, shared memory per kernel.
- `__launch_bounds__(maxThreadsPerBlock, minBlocksPerSM)` guides the compiler; `-maxrregcount=N` caps globally (blunt).
- Spill detection: any non-zero "spill stores/loads" in ptxas output; in Nsight Compute check local-memory traffic.
- Arrays indexed by runtime values go to local memory even with no register pressure (see `dyn_index` in the code). Fix: unroll so indices are compile-time constants, or use shared memory.
- `cudaOccupancyMaxActiveBlocksPerMultiprocessor` (used in the example) is the runtime occupancy query.

### Code
`code/05_registers_spills.cu` prints register/local-memory use through `cudaFuncGetAttributes` (`numRegs`, `localSizeBytes`). Build twice (with and without `-maxrregcount=32`; leave `-DUSE_LB` off, because `__launch_bounds__` overrides `-maxrregcount`) and compare ptxas -v output. Expected: with the cap, `K=32` live accumulators plus addressing cannot fit in 32 registers, so spills appear (the exact count depends on the compiler; that is the observation to record).

---

## Lesson 8 - Constant, read-only and texture memory

### Intuition
Specialised read paths exist for specific patterns.

| Space | Size | Best when | Worst when |
|---|---|---|---|
| `__constant__` | 64 KB | all lanes in a warp read the **same** address (broadcast) | each lane reads a different address -> serialised |
| global via read-only path (`const __restrict__`, `__ldg()`) | any | read-only data, irregular reads | data modified during kernel |
| texture / surface objects | any | 2-D/3-D spatial locality, hardware interpolation and boundary handling | plain 1-D streaming |
| shared memory | up to ~100-228 KB/SM depending on arch | block-level reuse | no reuse |

Constant memory suits kernel parameters, small filter coefficients, lookup tables read uniformly (e.g. a convolution kernel `c_tab[k]` loop index). Copy with `cudaMemcpyToSymbol`.

### Cost model
Warp reading constant memory at `c_tab[idx]` with `d` distinct addresses among 32 lanes costs ~d serialised steps. Uniform: d=1. Per-lane indices: d up to 32 -> up to ~32x slower than a broadcast on that load. Global memory through L1 handles divergent addresses far better: a warp touching d distinct 128 B lines takes d cache-line passes, but the data are cached.

### What the hardware does
Kernel arguments live in constant bank 0 (that is why large struct arguments are cheap if read uniformly; the limit is 4 KB in classic CUDA, with larger limits in recent toolkits: verify in the Programming Guide). Texture reads go through the same L1/texture cache hardware; for plain 1-D data `__ldg` is typically all you need now. Texture shines for image-like access with `cudaTextureObject_t` and normalised coordinates/interpolation.

### Code
`code/06_constant_readonly.cu`: uniform vs per-lane index, constant vs `__ldg`. Expected: constant-uniform ≈ fastest or tied; constant-divergent clearly slower; `__ldg` flat across both.

---

## Lesson 9 - The memory-bound kernel ladder (capstone)

### Intuition
Reduction (sum of N floats) does 1 add per 4 bytes: the purest bandwidth test. Climb the ladder, and at each rung ask "what bytes or stalls did I just remove?"

### The ladder

| Rung | Change | What it fixes | Expected effect |
|---|---|---|---|
| v0 | interleaved addressing, `t % (2*s)==0` | baseline | divergent warps, slow `%`, idle lanes |
| v1 | sequential addressing (`t < s`) | warp divergence; shared-memory bank conflicts | notable speedup |
| v2 | grid-stride loop (thread sums many elements first) | per-block tree overhead, atomics count, launch size | large speedup: fewer blocks, more bytes per thread |
| v3 | warp shuffle (`__shfl_down_sync`) for the last 32 lanes | shared-memory traffic and `__syncthreads` | small-moderate |
| v4 | `float4` loads | instruction count; bytes in flight | small-moderate; approaches copy bandwidth |

### Diagram

```
v0 (interleaved)           v1 (sequential)           v3 (shuffle)
 step1: 0+1 2+3 4+5 6+7     step1: 0+4 1+5 2+6 3+7    lane0..31: v += shfl_down(v,16,8,4,2,1)
 step2: 0+2     4+6         step2: 0+2 1+3            no shared memory, no barrier
 step3: 0+4                 step3: 0+1                warp result in lane 0
 active lanes scattered     active lanes contiguous
```

### Cost model
Floor time = N x 4 B / copy-ceiling. For N = 2^26: 268.4 MB. At a 1000 GB/s ceiling = 0.268 ms. Anything above ~1.1x that floor means stalls or waste remain. You cannot beat this floor: every input byte must be read once. This **"bytes-needed" floor** is the stopping rule: when you reach ~90% of the measured copy ceiling, stop optimising memory and look at the bigger picture (fusion with neighbouring kernels).

### The big idea for inference: fusion
The largest memory win is rarely inside one kernel: it is avoiding the round trip entirely. Unfused `y = softmax(x + bias)` makes three kernels, each reading and writing the whole tensor: ~6 tensor-sized transfers. Fused: one read, one write = 2. Same idea in FlashAttention (never write the NxN score matrix to DRAM) and in quantised matmul (dequantise in registers, never materialise FP16 weights). Decoding an LLM token reads every weight once: tokens/s ≈ memory_bandwidth / model_bytes, e.g. 14 GB of weights on a 1000 GB/s card: ≤ ~71 tokens/s for batch 1, illustrative upper bound, so quantisation to 4-bit (≈3.5 GB) raises the ceiling ~4x.

### Code
`code/07_reduction_ladder.cu` runs all five versions and checks the answer (data are 1.0f and the true sum is 2^26; fp32 partial sums above 2^24 can round and summation order changes the result, so the check uses a tolerance).

---

## Lesson 10 - Profiling checklist (Nsight Compute)

1. Time first: `nsys profile ./a.out` (Nsight Systems) to find which kernel matters; do not optimise kernels that are 1% of runtime.
2. Per-kernel: `ncu --set full -k <kernel_name> ./a.out` then open the report; read **Speed Of Light** (SOL): Memory % vs Compute %. Memory SOL high -> memory-bound.
3. **Memory Workload Analysis**: look at "sectors/request" (coalescing), shared-memory bank conflicts, L1/L2 hit rates, DRAM throughput %.
4. **Launch Statistics / Occupancy**: registers per thread, achieved vs theoretical occupancy.
5. **Warp State Statistics**: top stall reason ("Long Scoreboard" = waiting on global/local memory; "Barrier"; "MIO throttle" = shared-memory pipeline pressure).
6. Compare against your copy-kernel ceiling, not the datasheet peak.
Section and metric names change between Nsight Compute versions; run `ncu --list-sets` and `ncu --query-metrics` for what your installed version has.

| Symptom in ncu | Likely cause | Lesson |
|---|---|---|
| sectors/request >> 4 (for 4-B loads) | uncoalesced | 2 |
| DRAM throughput % low, high Long Scoreboard stall | not enough bytes in flight | 3, 6, 7 |
| high shared-memory bank conflicts | unpadded/unswizzled tile | 4 |
| local memory traffic non-zero | spills or dynamic array indexing | 7 |
| low L2 hit rate on reused data | footprint exceeds L2; bad tile order | 5 |
| constant-cache serialisation | divergent `__constant__` indexing | 8 |

---

## Files in this module

- `code/01_coalescing.cu` - strided/offset copy bandwidth
- `code/02_vectorized.cu` - float / float2 / float4 copy
- `code/03_transpose_bank_conflicts.cu` - naive, shared, padded transpose
- `code/04_cp_async.cu` - `cp.async` double-buffered tiles (sm_80+)
- `code/05_registers_spills.cu` - registers, launch bounds, spills
- `code/06_constant_readonly.cu` - `__constant__` vs `__ldg`
- `code/07_reduction_ladder.cu` - five-rung reduction ladder
- `exercises.md`, `cheatsheet.md`

All code: **untested here**. Use `-arch=sm_XX` matching your GPU (`nvidia-smi --query-gpu=compute_cap --format=csv`). `04_cp_async.cu` requires sm_80 or newer.
