# Module 20 - Profiling, the Roofline Model, and Honest Benchmarking

> **Honesty notice.** Nothing in this module was compiled or run when it was written (no GPU/nvcc was available). All code in `code/` is **untested here**. Where I describe what a program "should" print, that is *reasoning from the hardware model*, not a measurement. All GPU specs and speeds in worked examples use a **hypothetical "Example GPU"** with round, made-up numbers (20 TFLOP/s FP32, 800 GB/s DRAM) so the arithmetic is easy to follow. They are not any real product. Always look up your own GPU's spec sheet. Command-line flags and API names are ones I am confident exist, but check `--help` / the CUDA Runtime API docs for your installed toolkit version. If a snippet fails to compile, treat that as a doc-checking exercise, not a mystery.

## Goal

After this module you can answer, for any kernel, three questions with evidence instead of guesses:

1. **Is it correct?** (compute-sanitizer)
2. **Where does the time go?** (Nsight Systems timeline, honest timing)
3. **Why is this kernel not faster, and how fast could it be?** (Nsight Compute, roofline, occupancy)

Every later module (GEMM, attention, inference engines) assumes you can do this. Optimising without measuring is guessing with extra steps.

## Prerequisites

- Repo examples 001-017 completed, in particular: **001 Vector Addition** (launch syntax, `cudaMalloc`/`cudaMemcpy`), **005 Tiled Matrix Multiply** (a kernel that is worth optimising), **006 Timing With Events** and **007 Streams** (the basics this module deepens), **014 Matrix Transpose** (memory access patterns), **016 Stream Compaction** and **015 Bitonic Sort** (multi-kernel programs where launch overhead and sync matter). Skim the README of whichever of those you are rusty on.
- Comfortable with: thread/block/grid indexing, global vs shared memory, `__syncthreads()`.
- A machine with an NVIDIA GPU and the CUDA Toolkit (which includes `nvcc`, Nsight Systems `nsys`, Nsight Compute `ncu`, and `compute-sanitizer`). Version of the Nsight tools bundled with the toolkit varies; GUI availability varies by OS.

**Time estimate:** 8-12 hours: ~4 h reading, ~4 h running the code files, ~2-4 h exercises.

## Lesson list

1. The mental model: latency vs throughput (and why a GPU needs thousands of threads)
2. Benchmark honestly: the 8 ways timings lie
3. Arithmetic intensity and the roofline model
4. Occupancy: what it is, and what it is not
5. The profiling workflow: sanitizer -> Nsight Systems -> Nsight Compute
6. Reading Nsight Compute: from "speed of light" to a diagnosis
7. Streams: overlap copies and compute
8. CUDA Graphs: kill launch overhead
9. A diagnosis playbook (symptom -> likely cause -> next action)

Files: `code/01_bench_harness.cu`, `02_roofline_kernels.cu`, `03_occupancy.cu`, `04_streams_graphs.cu`, `05_sanitizer_bugs.cu`, `06_roofline_plot.py`, `07_profiling_commands.sh`. Then `exercises.md` and `cheatsheet.md`.

---

## Lesson 1 - Latency vs throughput

### Intuition

A CPU is a sports car: it gets *one* thing done very fast (low **latency**: time to finish one task). A GPU is a freight train: any single item is slow to arrive, but enormous numbers move at once (high **throughput**: tasks finished per second).

Definitions:
- **Latency**: time from issuing an operation until its result is available (e.g. a global-memory load takes hundreds of clock cycles).
- **Throughput**: how many operations complete per unit time.
- **SM (streaming multiprocessor)**: the GPU's basic compute unit; a GPU has tens to over a hundred of them.
- **Warp**: 32 threads that are scheduled and issue instructions together on an SM (conceptually lockstep; on Volta and later threads can diverge and reconverge independently).

### Diagram: how a GPU hides latency

```
Time ->   t0    t1    t2    t3    t4    t5    t6    t7    t8
Warp A:  [run][LOAD ........ waiting for DRAM ........][run]
Warp B:        [run][LOAD ........ waiting ..........][run]
Warp C:              [run][LOAD ........ waiting .........]
Warp D:                    [run][LOAD ....................]
SM issue: A     B     C     D     (A's data not yet here)  ...  A  B  C
          ^ the SM never sits idle IF enough warps are resident
```

**What the hardware does:** each SM holds many warps at once (registers for all of them live on-chip, so switching between warps is essentially free). When one warp stalls on memory, the scheduler issues instructions from another ready warp. Latency is not removed; it is *overlapped*. This is why GPUs want **massive parallelism**.

### Cost model: Little's Law

`bytes in flight = bandwidth x latency`

Worked example (Example GPU, illustrative): DRAM bandwidth 800 GB/s = 800 bytes/ns. Suppose memory latency ~ 500 ns (order-of-magnitude placeholder; real values vary by GPU and access pattern). Then you need about 800 x 500 = **400,000 bytes in flight** to saturate DRAM. If each thread has one 4-byte load outstanding, that is 100,000 threads concurrently waiting on loads. With 80 SMs this is ~1,250 threads/SM - a large fraction of an SM's capacity. Takeaways: (a) low parallelism = underused bandwidth; (b) loading wider (`float4`, 16 B) or issuing several independent loads per thread (ILP) reduces the number of threads needed.

### Code
No new file; `03_occupancy.cu` and `02_roofline_kernels.cu` let you observe it.

---

## Lesson 2 - Benchmark honestly

### Intuition

GPU launches are **asynchronous**: `kernel<<<...>>>(...)` returns to the CPU almost immediately; the GPU runs it later. A CPU stopwatch around a launch measures the *queueing*, not the work.

### Before / after

```
WRONG                                    RIGHT
------------------------------------     --------------------------------------
t0 = now();                              warm-up x several (discard)
kernel<<<g,b>>>(...);                    cudaEventRecord(start);
t1 = now();      // ~5 us, always!       kernel<<<g,b>>>(...);
                                         cudaEventRecord(stop);
                                         cudaEventSynchronize(stop);
                                         cudaEventElapsedTime(&ms, start, stop);
                                         repeat N times -> report median (+min/max)
```

### The 8 ways timings lie (checklist)

| # | Trap | Fix |
|---|------|-----|
| 1 | Timing an async launch with a host clock | `cudaEvent` pair, or sync before reading the clock |
| 2 | First run includes context creation, module load, clock ramp-up, cold caches | Warm-up iterations, discarded |
| 3 | Single sample | Many reps; report median and spread, not the best-ever |
| 4 | Data stays hot in L2 between reps, hiding DRAM cost | Flush L2 (write a large buffer) if you want cold numbers; say which you measured |
| 5 | Compiler deleted the work (result unused) | Write results to memory; check them |
| 6 | Not checking errors: a failed launch "runs" in 0 us | `cudaGetLastError()` after launch, `cudaDeviceSynchronize()` + check |
| 7 | Debug build (`-G`) or no `-O3`; comparing different build flags | Benchmark release builds; `-lineinfo` is free and fine |
| 8 | Comparing against a bad baseline, or different problem sizes/precisions | Report speed relative to a hardware limit (roofline) *and* to a library (cuBLAS etc.) |

Also: GPU clocks change with temperature/power. Variation of a few percent between runs is normal; if two variants differ by less than the run-to-run spread, you have not measured a difference.

### Cost model: effective bandwidth and FLOP rate

```
effective GB/s  = bytes_moved / time          (count reads + writes that really hit DRAM)
achieved GFLOP/s = flops / time               (1 fused multiply-add = 2 flops)
```
Worked example: a copy of N = 2^26 floats (read 256 MiB + write 256 MiB = 536,870,912 B). If the median time is 0.80 ms (hypothetical), effective BW = 536.9e6 B / 0.8e-3 s = 671 GB/s; against Example GPU's 800 GB/s peak that is 84% - a good streaming result (typical well-tuned streaming kernels land somewhere around 70-90% of spec; illustrative range, GPU-dependent).

### Code
`code/01_bench_harness.cu` demonstrates trap 1 vs. the right way, plus warm/cold L2. Read its comments, then run it. Expected (by reasoning): the "WRONG" time is small (microseconds, though the very first launch can add lazy module-load cost of up to milliseconds, which is itself a lesson); the COLD median is >= the WARM median.

---

## Lesson 3 - Arithmetic intensity and the roofline

### Intuition

Every kernel does two things: **moves bytes** and **does math**. Whichever resource runs out first limits you. Think of a chef (math) and a delivery truck (memory). A kitchen with a fast chef but one slow truck sits idle waiting for ingredients (memory-bound). A kitchen with plenty of ingredients but a slow chef is compute-bound.

Definitions:
- **FLOP**: floating-point operation. An FMA (fused multiply-add) counts as 2.
- **Arithmetic intensity (AI)** = FLOPs performed / bytes moved to/from DRAM, units flop/byte.
- **Peak compute** `P` (FLOP/s) and **peak bandwidth** `B` (B/s): hardware ceilings from the spec sheet.
- **Machine balance** = `P / B` flop/byte: the AI at which the two ceilings cross.

### Diagram: the roofline

```
 GFLOP/s (log)
   ^
 P |                 ______________________  <- compute roof (peak FLOP/s)
   |               /|
   |             /  |
   |           /    |     * kernel C (compute-bound: near flat roof)
   |         /      |
   |   *   /        |
   |  A  /  * B     |
   |   /  (under the sloped roof but far from it
   | /     = memory-bound, but inefficient)
   +-------------------+-----------------------> AI (flop/byte, log)
                  P/B (knee = machine balance)

   sloped roof:  attainable = AI x B     (memory-bound region, left of the knee)
   flat roof:    attainable = P          (compute-bound region, right of the knee)
   attainable = min(P, AI x B)
```

How to read it: find your kernel's AI on the x-axis; the roof above it is the **best possible** performance. The gap between your measured dot and the roof is the optimisation headroom. A dot far below the roof means something else (latency, occupancy, divergence, bank conflicts, uncoalesced access) is wrong.

### Worked numbers (Example GPU: P = 20 TFLOP/s FP32, B = 800 GB/s)

Machine balance = 20,000 GFLOP/s / 800 GB/s = **25 flop/byte**.

| Kernel | FLOPs / element | Bytes / element | AI | Attainable | Verdict |
|---|---|---|---|---|---|
| `c = a + b` (float) | 1 | 12 (2 reads + 1 write) | 0.083 | 0.083 x 800 = **66.7 GFLOP/s** | Memory-bound (0.3% of P) |
| SAXPY `y = a*x + y` | 2 | 12 (read x, read y, write y) | 0.167 | **133 GFLOP/s** | Memory-bound |
| Naive N x N matmul, no reuse (each FMA loads 2 floats from DRAM) | 2 | 8 | 0.25 | **200 GFLOP/s** | Memory-bound -> why we tile |
| Tiled matmul, tile T = 32 (each loaded value reused T times) | 2 | 8/T = 0.25 | 8 | **6.4 TFLOP/s** | Still memory-bound at AI 8 < 25 |
| Ideal matmul N = 4096, FP32: flops = 2N^3 = 1.37e11; minimum bytes = 3 x N^2 x 4 = 201 MB | - | - | ~683 | **20 TFLOP/s (P)** | Compute-bound in principle |

Lesson: a vector add can never exceed ~67 GFLOP/s on this machine no matter how clever you are - it is *bandwidth* work. Only data reuse (tiling, caching, fusion) moves a kernel to the right on the roofline. This is the whole motivation of GEMM optimisation and of FlashAttention-style fusion in later modules.

**Caveat on "bytes moved":** use bytes that actually cross DRAM. If data hits in L2/L1/shared memory, DRAM traffic is smaller than the naive count and measured AI (vs DRAM) is higher. Nsight Compute can report the real DRAM traffic. Also, there are separate compute roofs (FP32 non-tensor, FP16/BF16/FP8 tensor cores, ...) - pick the roof matching the instructions your kernel really uses.

### Code
`code/02_roofline_kernels.cu` sweeps AI from 0.25 to 256 flop/byte (ITERS FMAs per element, AI = ITERS/4) and prints CSV; `code/06_roofline_plot.py` draws the roofline (pass your own peaks). Expected shape: a rising line, then a plateau. If the plateau sits well under your spec peak, that is the dependent FMA chain being latency-bound - see Lesson 4.

---

## Lesson 4 - Occupancy

### Intuition
Lesson 1 said we need many warps resident to hide latency. **Occupancy** measures how many we have.

**Occupancy = resident warps per SM / maximum resident warps per SM.**

Resources are shared; the *tightest* one decides how many blocks fit:

```
Per SM budget (numbers vary by architecture - hypothetical here):
   max threads/SM = 2048   registers/SM = 65,536   shared mem/SM = 100 KB   max blocks/SM = 32

Block of 256 threads, kernel uses 64 regs/thread, 0 smem:
   by threads : 2048/256         = 8 blocks
   by registers: 65536/(64*256)  = 4 blocks   <-- limiter
   by smem    : unlimited
   => 4 blocks x 256 = 1024 threads = 50% occupancy

Same kernel after reducing to 32 regs/thread:
   registers: 65536/(32*256) = 8 blocks  -> 100% occupancy
```

(Real hardware also allocates registers in granules and warp-level units, so the API result can differ slightly from this hand calculation - use the API in `03_occupancy.cu`.)

### What the hardware does
Registers and shared memory are carved up when a block is *launched* and held until it finishes. Too many registers per thread -> fewer blocks fit -> fewer warps to switch between -> exposed latency. Too few registers -> the compiler **spills** to "local memory" (actually off-chip, cached) which adds memory traffic.

### Occupancy is not the goal
Higher occupancy helps only while latency is not yet hidden. Beyond that it can *hurt* (fewer registers per thread -> spills, less ILP). **Instruction-level parallelism (ILP)** - several independent operations per thread - also hides latency, so a kernel at 25% occupancy with 4 independent loads per thread can match one at 100% occupancy with one. Rule: use occupancy as a *diagnostic* (is "warps can't hide latency" the stall reason?), not a target.

Tools: `-Xptxas -v` (compile-time regs/smem/spill), `cudaOccupancyMaxActiveBlocksPerMultiprocessor`, `cudaOccupancyMaxPotentialBlockSize`, `__launch_bounds__(maxThreads, minBlocksPerSM)`, the occupancy section in Nsight Compute. Also, "theoretical" occupancy (from resources) differs from "achieved" occupancy (measured; reduced by tail effects, imbalance, barriers).

### Code
`code/03_occupancy.cu` reports regs/thread, blocks/SM, theoretical occupancy and timing across block sizes for three kernels. Predict the table before you run it.

---

## Lesson 5 - The profiling workflow

### Intuition: zoom levels

```
  ZOOM OUT                                                    ZOOM IN
  compute-sanitizer  ->  Nsight Systems (nsys)  ->  Nsight Compute (ncu)
  "is it correct?"       "which kernel / where     "why is THIS kernel
                          are the gaps?"            slow, how close to peak?"
```

Rule: **never open Nsight Compute on a kernel before Nsight Systems tells you that kernel matters** (Amdahl's law: speeding up a kernel that is 3% of runtime gains at most 3%).

### Step 0 - compute-sanitizer (correctness)
| Tool | Finds |
|---|---|
| `--tool memcheck` (default) | out-of-bounds / misaligned global & shared accesses (leak reporting needs `--leak-check full`) |
| `--tool racecheck` | shared-memory data races (missing `__syncthreads`) |
| `--tool initcheck` | reads of uninitialised global memory |
| `--tool synccheck` | invalid synchronisation (e.g. barrier in divergent code) |

Build with `-lineinfo` (or `-G` for debugging) to get source lines. Runs are much slower; use small inputs. `code/05_sanitizer_bugs.cu` contains one bug per tool; fix them all.

### Step 1 - Nsight Systems (system-wide timeline)
```
nsys profile -o trace --trace=cuda,nvtx,osrt ./app
nsys stats trace.nsys-rep
```
What to look for on the timeline:

```
CPU thread : |launch|launch|launch|     |sync.................|
CUDA API   : |cudaLaunch.|.............|cudaDeviceSynchronize..|
GPU kernel :       [k1][gap][k2][gap][k3]        <- gaps = GPU starved (launch bound / CPU bound)
GPU memcpy : [H2D==========]           [D2H====]   <- serial with compute? use streams
```
Questions: Is the GPU busy most of the time? Are there gaps between kernels (-> CUDA Graphs, kernel fusion, fewer syncs)? Do copies overlap compute? Which 1-3 kernels dominate GPU time (-> those go to Nsight Compute)? Add **NVTX ranges** (`nvtxRangePushA("name")` / `nvtxRangePop()`, header `nvtx3/nvToolsExt.h` in recent toolkits - check your install) to label phases of your program.

### Step 2 - Nsight Compute (per-kernel)
```
ncu -o report -k regex:my_kernel --launch-count 3 ./app
ncu --set full -o full_report -k regex:my_kernel --launch-count 1 ./app
```
`ncu` replays the kernel multiple times to collect many counters, serialises kernels, and by default controls clocks - so use it for **ratios and diagnosis**, not for headline timings. Use `-k` and `--launch-count` to avoid profiling thousands of launches. See `code/07_profiling_commands.sh`.

---

## Lesson 6 - Reading Nsight Compute

Section names I am confident exist in the report: **GPU Speed Of Light Throughput**, **Memory Workload Analysis**, **Compute Workload Analysis**, **Launch Statistics**, **Occupancy**, **Warp State Statistics**, **Scheduler Statistics**, **Source Counters**. Exact metric names and layout change between versions; treat the table below as a *method*, not a menu to memorise.

### Step-by-step decision tree

```
Speed Of Light: Compute (SM) % vs Memory %
 |
 +-- Memory % high (>~60-70), Compute % low   -> MEMORY-BOUND
 |     -> check Memory Workload Analysis:
 |        * DRAM throughput near peak?  yes -> you're at the roof; reduce bytes (fusion, lower precision, reuse)
 |        * sectors/request high (>4 for 4B loads)? -> uncoalesced access; fix indexing/layout
 |        * shared-memory bank conflicts? -> pad / swizzle
 |        * L2/L1 hit rates low with reuse available? -> tile
 |
 +-- Compute % high, Memory % low             -> COMPUTE-BOUND
 |     -> check pipe utilisation: FP32 vs tensor vs integer/ALU. Use tensor cores? lower-precision? fewer instructions?
 |
 +-- BOTH low                                  -> LATENCY-BOUND (neither unit is busy)
       -> Warp State Statistics: top stall reason?
          * long scoreboard (waiting on global/local memory) -> more parallelism/ILP, prefetch
          * barrier (waiting at __syncthreads)               -> imbalance between warps
          * short scoreboard (smem/special function)         -> bank conflicts
          * not selected / no eligible warp                  -> occupancy, divergence, small grid
```

### Worked example (reasoning only; no real data)
Suppose a transpose kernel (see example 014) reports Memory 35%, Compute 5%, and the Memory Workload section shows 32 sectors requested per warp store instead of 4. Diagnosis: **uncoalesced writes** - each thread of the warp writes to a different 32-byte sector. Next action: stage through shared memory so both read and write are coalesced, then re-profile and confirm sectors/request drops and Memory % rises. That is a hypothesis -> change -> measurement loop, the only reliable optimisation loop.

### Rules of thumb
- Change **one** thing per iteration. Re-measure.
- Save profile reports; compare before/after (Nsight Compute has a baseline feature in the GUI).
- If a dot is far below the roof and none of the above explains it, check launch config (too few blocks to fill all SMs? tail effect?).

---

## Lesson 7 - Streams

### Intuition
A **stream** is a queue of GPU operations that execute **in order** within the stream; **different streams may overlap**. Default: everything goes in one queue, so a copy followed by a kernel followed by a copy are strictly serial.

### Diagram: pipelining with 4 streams

```
Single stream:
 H2D  [=========]
 Kern            [=========]
 D2H                        [=========]            total = 3T

4 streams (chunks):
 s0 H2D [==]        Kern[==]        D2H[==]
 s1      H2D[==]         Kern[==]        D2H[==]
 s2           H2D[==]         Kern[==]        D2H[==]
 s3                H2D[==]         Kern[==]        D2H[==]
                                                   total ~ T + 2T/4 (ideal), if engines are independent
```

### What the hardware does
Modern GPUs have separate **copy engines** (host-to-device, device-to-host) and the SMs. Copies and kernels from different streams can run simultaneously **if**:
1. Host memory is **pinned** (page-locked: `cudaMallocHost` / `cudaHostAlloc`). Pageable memory forces staging and typically prevents true async behaviour.
2. You use `cudaMemcpyAsync` with a non-default stream.
3. Resources allow it (a huge kernel that fills the GPU leaves nothing for a concurrent kernel).
4. You avoid hidden syncs (`cudaMalloc`, `cudaFree`, `cudaDeviceSynchronize`, legacy default-stream interactions can serialise). Check the CUDA Programming Guide section on stream semantics and default-stream behaviour.

### Cost model
Ideal pipelined time with K chunks, per-phase times `Th` (total H2D), `Tk` (total kernel), `Td` (total D2H): approximately `(Th + Tk + Td)/K + (K-1)/K x max(Th, Tk, Td)` - one chunk through every stage (fill/drain), then K-1 more chunks at the pace of the slowest stage. Example: Th = 30, Tk = 40, Td = 30 ms, K = 4 -> 100/4 + 3/4 x 40 = 25 + 30 = 55 ms vs 100 ms serial. (With equal stages T each this gives T + 2T/K, matching the diagram.) (illustrative arithmetic, not a measurement; real overlap is rarely perfect).

### Other stream tools
`cudaEvent` + `cudaStreamWaitEvent` for cross-stream dependencies; `cudaStreamSynchronize` to wait on one stream; stream priorities (`cudaStreamCreateWithPriority`).

### Code
`code/04_streams_graphs.cu`, Part A. Verify overlap in Nsight Systems, not just in the printed time.

---

## Lesson 8 - CUDA Graphs

### Intuition
Each kernel launch costs the CPU a few microseconds of driver work (order of magnitude; GPU/driver dependent). If your kernels run for 5 us each (common in LLM decoding with small batches), the CPU can't launch fast enough and the GPU sits idle between kernels. A **CUDA graph** records a whole DAG of work once and replays it with one launch.

### Before / after

```
Plain launches (launch-bound):
CPU: |L|L|L|L|L|L|L|L|           each L ~ few us
GPU: [k]  [k]  [k]  [k]  ...    gaps between tiny kernels

Graph replay:
CPU: |launch graph|              one call
GPU: [k][k][k][k][k][k][k][k]   gaps shrink; driver optimised the whole DAG ahead of time
```

### How to make one (stream capture - the easy way)
```cpp
cudaGraph_t g; cudaGraphExec_t exec;
cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal);
  kernelA<<<grid, blk, 0, s>>>(...);   // recorded, not run
  kernelB<<<grid, blk, 0, s>>>(...);
cudaStreamEndCapture(s, &g);
cudaGraphInstantiateWithFlags(&exec, g, 0);   // one-time cost
for (int step = 0; step < steps; ++step) cudaGraphLaunch(exec, s);
```
(`cudaGraphInstantiate` exists too, but its signature changed between CUDA versions, so I use `...WithFlags` here; verify in your toolkit's docs.)

Constraints and gotchas:
- Kernel **arguments are baked in** at capture. Pointers must stay valid and stay the same; to change data, update buffers in place or update the graph (`cudaGraphExecKernelNodeSetParams` / `cudaGraphExecUpdate` - check docs for current semantics).
- Capturing forbids synchronous calls (e.g. `cudaMalloc` in capture mode, `cudaDeviceSynchronize`). Shapes must be static - why LLM engines capture one graph per batch-size bucket.
- Break-even: instantiate cost is paid once; benefit appears when replayed many times *and* kernels are short.

### Cost model, worked
1000 tiny kernels, each GPU time 2 us, launch cost 4 us on the CPU (hypothetical): plain = launch-bound ~ 1000 x 4 = 4 ms. Graph: GPU-bound ~ 1000 x (2 us + small per-node gap) ~ 2-3 ms. For kernels of 500 us the difference is noise. The takeaway: graphs fix **gaps**, not slow kernels.

### Code
`code/04_streams_graphs.cu`, Part B.

---

## Lesson 9 - Diagnosis playbook

| Symptom (where you see it) | Likely cause | Next action |
|---|---|---|
| nsys: GPU idle between many tiny kernels | Launch/CPU bound | CUDA Graphs; fuse kernels; remove syncs |
| nsys: memcpy and kernels never overlap | Single stream or pageable memory | Pinned memory + multiple streams |
| nsys: long cudaDeviceSynchronize on CPU, GPU busy | Normal - CPU waiting | Nothing; check GPU work itself |
| ncu: Memory% high, DRAM near peak, AI low | At the bandwidth roof | Cut bytes: fuse, reuse, smaller dtype |
| ncu: sectors/request >> ideal | Uncoalesced access | Re-index, change layout, stage via shared |
| ncu: both Memory% and Compute% low | Latency-bound | More parallelism/ILP; check occupancy limiter, grid size |
| ncu: top stall long scoreboard | Waiting on memory | More loads in flight, prefetch, vectorise |
| ncu: shared bank conflicts | Strided smem access | Pad arrays, swizzle |
| ncu: achieved occupancy << theoretical | Tail effect, imbalance, tiny grid | Resize grid/blocks; persistent kernels |
| Result differs run to run | Race / uninitialised memory | racecheck / initcheck |
| Speed gain vanishes in the full app | Amdahl; wrong kernel optimised | Return to nsys; rank kernels by total time |

## Where this leads
- Next modules (GEMM, cuBLAS/CUTLASS, attention, inference engines) use exactly this loop: roofline to set the target, ncu to diagnose, nsys + CUDA Graphs for end-to-end serving latency.
- Further reading, by exact title: *CUDA C++ Programming Guide*, *CUDA C++ Best Practices Guide*, *Nsight Systems User Guide*, *Nsight Compute Profiling Guide*, *Compute Sanitizer User Manual*; paper: "Roofline: An Insightful Visual Performance Model for Multicore Architectures" (Williams, Waterman, Patterson).
