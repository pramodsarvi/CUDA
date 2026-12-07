# Module 22 -- The Reduction / Scan / Softmax Optimisation Ladder

> **Honesty notice.** Everything in this module was written without access to a GPU or
> `nvcc`. **No code in `code/` has been compiled or run.** Every "expected behaviour" below is
> reasoning from the hardware model, not a measurement. Numbers are either (a) arithmetic you can
> verify by hand, or (b) clearly labelled *illustrative*. Build the code, measure on your own GPU,
> and trust your measurements over this text. API names used (`__shfl_down_sync`,
> `cub::DeviceReduce::Sum`, ...) are ones I am confident exist; if a signature differs on your
> toolkit, check the CUDA C++ Programming Guide / the CUB documentation shipped with it.

## Goal

By the end you can take any "many values in, few values out" GPU problem (sum, max, prefix sum,
softmax, layernorm statistics), predict how fast it *can* go from bytes moved, write the kernel
at each rung of the ladder, explain *why* each rung is faster, and know when to stop writing
kernels and call CUB (or Triton) instead.

## Prerequisites (repo examples)

| Need | Where |
|---|---|
| Kernels, blocks, threads, indexing | `001-Vector-Addition`, `002-Matrix-Addition` |
| Shared memory + `__syncthreads` | `005-Tiled-Matrix-Multiply` |
| Timing with events | `006-Timing-With-Events` |
| A first reduction | `004-Reduction-Sum` |
| A first scan | `009-Prefix-Scan`, `016-Stream-Compaction` |
| Warp shuffles (intro) | `012-Warp-Shuffle` |
| Atomics (intro) | `008-Histogram` |

Sibling curriculum modules: `20-profiling-and-roofline` (how to measure),
`25-cublas-and-cublaslt`, `26-cutlass-and-cute`, `27-nvidia-library-tour` (CUB/Thrust in context).

**Time estimate:** 8-12 hours: ~3 h reading, ~3 h building/measuring the ladder, ~2 h scan,
~2 h softmax, ~1-2 h exercises.

## Lesson list

1. Why reduction is *the* pattern (and why it is memory-bound)
2. The cost model: bytes, bandwidth, and the floor
3. Rung v0 -- interleaved addressing with divergence
4. Rung v1 -- strided index and shared-memory bank conflicts
5. Rung v2 -- sequential addressing
6. Rung v3 -- first add during the global load
7. Rung v4 -- unrolling the last warp with shuffles
8. Rung v5 -- grid-stride loops and Brent's theorem
9. Rung v6 -- vector loads and shuffle-based block reduction
10. Rung v7 -- single pass with atomics (and its price)
11. Prefix scan: warp, block, multi-block, Blelloch, decoupled look-back
12. Softmax: safe, online, warp-per-row, and the road to FlashAttention
13. CUB (and Triton) equivalents -- what to call in real life
14. Measuring honestly and wrapping up

---

## Lesson 1 -- Why reduction is the pattern

**Intuition.** A *reduction* collapses an array to one value with an associative operator
(`+`, `max`, `min`, `*`...). *Associative* means `(a+b)+c == a+(b+c)`, so we may regroup freely --
that freedom is what allows parallelism. Serially you add one number at a time (N-1 dependent
steps). In parallel you add in pairs, then pairs of pairs: a **tree** with `log2(N)` levels.

```
Serial (N-1 dependent steps)         Tree (log2 N levels, each level parallel)

 ((((a+b)+c)+d)+e)+f+g+h              a  b  c  d  e  f  g  h
                                        \ /   \ /   \ /   \ /      level 1: 4 adds in parallel
                                        a+b   c+d   e+f   g+h
                                          \   /       \   /        level 2: 2 adds
                                          a..d        e..h
                                              \       /            level 3: 1 add
                                                a..h
```

Why this matters beyond sums: softmax needs a max and a sum per row; layernorm/RMSNorm need a
sum of squares per row; attention needs row max and row sum; losses need totals; gradient
clipping needs a global sum of squares. **Every LLM inference step runs dozens of these.**

**What the hardware does (callout).** A GPU executes threads in groups of 32 called a **warp**.
All 32 lanes execute the same instruction in lockstep. A **block** is up to 1024 threads (1-32
warps) sharing fast on-chip **shared memory** and able to synchronise with `__syncthreads()`.
Different blocks cannot synchronise inside one kernel launch -- which is why a multi-block
reduction needs either a second launch, or atomics.

```
Grid (the whole launch)
 +-- Block 0 --------------------+  +-- Block 1 ... --+
 | warp0 warp1 ... warp7         |  |                 |
 | shared memory (fast, on-chip, |  |  (cannot talk to Block 0 mid-kernel
 |  visible to the whole block)  |  |   except via global memory/atomics)
 +-------------------------------+  +-----------------+
```

**Cost model.** Sum of N floats needs N-1 additions but must *read* 4N bytes. A GPU can do far
more arithmetic per second than it can fetch bytes, so the kernel is **memory-bound**: its speed
is set by how fast bytes stream from DRAM (the GPU's main memory, "global memory"). The whole
ladder is a campaign to **stop wasting anything other than that streaming**.

**Code.** `code/reduce_ladder.cu`; the CPU double-precision reference is in its `main`.

---

## Lesson 2 -- The cost model: bytes, bandwidth, floor

**Terms.**
- **Bandwidth**: bytes per second the memory system can deliver (spec sheets quote GB/s).
- **Arithmetic intensity** (AI): FLOPs per byte moved. Reduction AI = 1 add / 4 bytes = 0.25 FLOP/B.
- **Roofline**: a kernel's ceiling is `min(peak FLOPs, AI x bandwidth)`. At 0.25 FLOP/B you sit far
  left, deep in bandwidth-limited territory.
- **Floor time** = bytes_moved / peak_bandwidth.

**Worked numbers (exact arithmetic, hypothetical GPU).**

```
N        = 2^24 floats = 16,777,216 floats
bytes    = N x 4 = 67,108,864 B  (64 MiB, ~67.1 MB)
If spec bandwidth = 900 GB/s  (replace with YOUR GPU's):
floor    = 67.1e6 / 900e9 = 74.6 microseconds
If spec bandwidth = 300 GB/s  -> floor = 223.7 microseconds
```

So the best possible reduction at 900 GB/s takes about 75 us -- no instruction trick beats it,
because the data must cross the memory bus once. A kernel taking 150 us is at ~50% of the floor;
that gap is the headroom the ladder chases.

| Quantity | Formula | Example (2^24 floats) |
|---|---|---|
| Bytes read | 4N | 67,108,864 |
| Floor time | bytes / BW | 74.6 us @ 900 GB/s |
| Effective BW | bytes / measured_time | what the harness prints |
| Efficiency | effective BW / peak BW | aim for a large fraction |

Caveat: real GPUs rarely reach 100% of the spec number even for a pure copy. Time a device-to-
device `cudaMemcpy` (or a trivial copy kernel) on your machine and treat *that* as the achievable
ceiling. `code/cost_model.py` computes floors for you.

```
slow kernel :  [load][store smem][sync][add][sync][add][sync]...[idle warps].....
fast kernel :  [load][load][load][load][load][load][load]...[tiny tail]
                ^ the memory pipeline is kept full the whole time
```

---

## Lesson 3 -- v0: interleaved addressing with divergence

**Intuition.** The textbook tree: in step `s` (s = 1, 2, 4, ...), thread `t` adds the value at
`t+s` into its own slot *if* `t` is a multiple of `2s`.

```
smem idx:   0   1   2   3   4   5   6   7
start:     [a] [b] [c] [d] [e] [f] [g] [h]
s=1 (t%2==0):  0+=1   2+=3   4+=5   6+=7      active threads: 0,2,4,6
s=2 (t%4==0):  0+=2          4+=6             active: 0,4
s=4 (t%8==0):  0+=4                           active: 0
```

**What the hardware does.** A warp issues one instruction for all 32 lanes. If only lanes
0,2,4,... take the `if`, the others are *masked off* but the warp still spends the issue slot:
**warp divergence**. With `tid % (2s)` the active lanes are spread over *every* warp for the
first five steps, so no warp retires early. Also `%` is much slower than a shift or compare.

**Worked count (256-thread block = 8 warps, 8 steps).**

| Step stride | Active threads | Warps with >=1 active lane |
|---|---|---|
| 1 | 128 | 8 |
| 2 | 64 | 8 |
| 4 | 32 | 8 |
| 8 | 16 | 8 |
| 16 | 8 | 8 |
| 32 | 4 | 4 |
| 64 | 2 | 2 |
| 128 | 1 | 1 |
| **warp-steps total** | | **47** |

v2 (Lesson 5) needs 12. Fewer warp-steps = fewer issued instructions.

**Expected behaviour.** Correct, but the slowest rung. Memory traffic is identical on every rung
(each input float is read once), so slowness here is instruction/latency overhead. Expect v0 to be
several times slower than later rungs on a modern GPU (illustrative; the classic NVIDIA material
on this ladder reports large speedups from the first rungs).

```cuda
for (int st = 1; st < blockDim.x; st *= 2) {
  if (tid % (2 * st) == 0) s[tid] += s[tid + st];   // divergent + modulo
  __syncthreads();
}
```
Code: `reduce_v0`.

---

## Lesson 4 -- v1: strided index and bank conflicts

**Intuition.** Avoid divergence by making the *first* threads do the work: thread `t` handles
slot `index = 2*s*t`.

```
s=1:  t0->s[0]+=s[1]  t1->s[2]+=s[3]  t2->s[4]+=s[5] ...   active = threads 0..127 (contiguous)
s=2:  t0->s[0]+=s[2]  t1->s[4]+=s[6] ...                    active = threads 0..63
```
Warps 0-3 are fully active, warps 4-7 idle: no intra-warp divergence.

**New problem: banks.** Shared memory is split into **32 banks**; consecutive 4-byte words live in
consecutive banks (word `w` -> bank `w mod 32`). Each bank serves one word per cycle. If several
lanes of a warp hit *different words in the same bank*, the accesses are **serialised** -- a
**bank conflict**. (Many lanes reading the *same* word is a broadcast, not a conflict.)

| Stride s | Word index per lane | Banks touched | Conflict degree |
|---|---|---|---|
| 1 | 2t | every 2nd bank, twice | 2-way |
| 2 | 4t | every 4th bank | 4-way |
| 4 | 8t | every 8th | 8-way |
| 8 | 16t | 2 banks | 16-way (full warp) |
| 16 | 32t | bank 0 only | 32-way (full warp) |

The "conflict degree" column assumes all 32 lanes of a warp are active. In a 256-thread block
only `256/(2s)` threads are active at stride `s` (128, 64, 32, 16, 8, ...), so for s >= 8 fewer
than 32 lanes participate and the real degree is capped by the active count: with 256 threads,
s = 1,2,4,8,16 give 2,4,8,8,8-way. Larger blocks (e.g. 1024) approach the table. An N-way
conflict makes that smem access up to ~N times slower. v1 fixes divergence but trades it for
conflicts; expect a modest gain over v0. Code: `idx = 2*st*tid; if (idx < blockDim.x) s[idx] += s[idx+st];`

---

## Lesson 5 -- v2: sequential addressing

**Intuition.** Run the tree *backwards*: start with stride = blockDim/2 and halve. Thread `t < st`
adds `s[t+st]` into `s[t]`.

```
256 values:  st=128: t0..127 add s[t+128]  -> 128 partial sums in s[0..127]
             st=64 : t0..63  add s[t+64]
             st=32, 16, 8, 4, 2, 1 ...
```

Lanes of a warp read consecutive words `s[t]` and `s[t+st]`: **consecutive banks, zero
conflicts**. Active threads are always `0..st-1`, so whole warps drop out cleanly (no divergence
until `st < 32`).

**Worked numbers.** Warp-steps: stride 128 -> 4 warps, 64 -> 2, 32 -> 1, then 16,8,4,2,1 -> 1 each
= 4+2+1+5 = **12 versus v0's 47**; conflicts: zero versus up to 8-way here (32-way with full warps).

| | v0 | v1 | v2 |
|---|---|---|---|
| Divergence | heavy | none (within warp) | none until st<32 |
| Bank conflicts | none | 2..8-way (256 thr) | none |
| Modulo | yes | no | no |
| Warp-steps (256 thr) | 47 | 12 (contiguous active threads; conflicts instead) | 12 |

---

## Lesson 6 -- v3: first add during the global load

**Intuition.** In v2, half the threads are idle on the *very first* step. So make each thread
load **two** elements and add them before ever writing to shared memory:
`v = in[i] + in[i + blockDim]`. A block now consumes `2*blockDim` inputs, you launch half as many
blocks, and the first tree level costs no shared-memory step.

```
Before (v2): block covers 256 inputs, 8 tree levels, first level half-idle
After  (v3): block covers 512 inputs, 8 tree levels, each thread had 2 loads in flight
```

**Worked numbers (N=2^24, 256 threads).** v2 launches 65,536 blocks, v3 launches 32,768; the
second pass then combines 32,768 partials (v3) instead of 65,536 (v2). The host driver
`run_tree` loops passes until one value remains.

**Why it helps.** More independent loads per thread = **memory-level parallelism**: more bytes
requested before the SM must wait on the first response, hiding DRAM latency (hundreds of cycles).

---

## Lesson 7 -- v4: unroll the last warp with shuffles

**Intuition.** Once only 32 values remain, all participants are in *one warp*. We do not need
`__syncthreads()` or shared memory: a **warp shuffle** moves a register value from one lane to
another directly.

```
__shfl_down_sync(mask, v, delta):   lane i receives v from lane i+delta
delta=16:  lane0 += lane16, lane1 += lane17, ... lane15 += lane31
delta=8, 4, 2, 1  ->  lane 0 holds the sum of all 32
```
Five shuffle+add steps (log2 32) replace five smem round-trips with syncs.

**Callout -- the mask.** `0xffffffff` = all 32 lanes participate, and all of them must execute
the call. Since Volta, lanes may be scheduled independently, so the old "warp-synchronous
`volatile`" trick from historic ladder slides is unsafe; always use the `_sync` variants. See
`012-Warp-Shuffle`.

```cuda
__device__ float warp_sum(float v) {
  for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
  return v;                                   // valid in lane 0
}
```
`reduce_v4` runs the smem tree down to 64 values, then `x = s[tid]+s[tid+32]` for `tid<32`, then
`warp_sum(x)`. Requires `blockDim.x >= 64`.

---

## Lesson 8 -- v5: grid-stride loops and Brent's theorem

**Intuition.** One thread per element means each thread does 1-2 loads, then waits through the
tree. Instead launch a **fixed number of blocks** (a small multiple of the number of SMs --
*streaming multiprocessors*, the GPU's compute units) and let each thread loop:
`for (i = gid; i < n; i += gridDim.x*blockDim.x) acc += in[i];`. Each thread accumulates many
elements in a *register* (free, no syncs) and only then joins the tree.

```
thread 7 of 1,024 total threads, N = 1M:
  reads elements 7, 1031, 2055, ... (every 1024th) -> ~1024 loads/adds in a register
  then ONE value enters the block tree
```

**Brent's theorem (informal).** With P processors you can do N work in about `N/P + log N` time
if each processor first does a serial chunk. The tree cost (`log2(block)` syncs) is amortised
over many elements instead of paid per 2 elements.

**Worked numbers.** Suppose 80 SMs x 8 blocks = 640 blocks x 256 threads = 163,840 threads.
N = 2^24 / 163,840 ~ 102 elements per thread. The second pass reduces only 640 partials (one block).

**Coalescing.** In a grid-stride loop, consecutive lanes read consecutive addresses each
iteration, so a warp's 32 loads merge into a few 128-byte transactions. Giving each thread its own
contiguous chunk would *break* coalescing (lanes would be far apart).

---

## Lesson 9 -- v6: vector loads and shuffle-based block reduction

**Intuition 1: `float4`.** One load instruction can fetch 16 bytes per thread (`float4 v = in4[i]`):
4x fewer load instructions per byte. Requires 16-byte alignment (`cudaMalloc` base is aligned)
and a scalar tail loop for `n % 4`.

**Intuition 2: shuffle block reduce.**
```
 each warp: warp_sum(v) via shuffles       (no smem, no sync)
 lane 0 of each warp writes its total to smem[warpId]   (<= 32 words)
 __syncthreads()
 warp 0 loads the totals and does one more warp_sum
```
```
 256 threads = 8 warps
 [w0][w1][w2]...[w7]  each -> 1 value via shuffles
        |  smem[8]  |
        +--> warp0 reduces 8 values --> block total
```
Only **one** `__syncthreads` and 8 smem words per block (v2 used 9 syncs and 256 words).

**Expected.** If v5 already saturates DRAM, v6 will look the same -- the ladder's payoff is
*reaching the floor*, not beating it. Gains from v6 appear where instruction issue (not DRAM) is the
limit, e.g. small inputs resident in L2, or fp16/bf16 data (exercise 6).

---

## Lesson 10 -- v7: single pass with atomics

**Intuition.** A second kernel launch costs fixed overhead (a few microseconds) plus a scratch
buffer. Alternative: each block ends with `atomicAdd(out, block_total)` into one global float.

| | Two-pass (v6) | Atomic (v7) |
|---|---|---|
| Launches | 2 | 1 (+ a memset) |
| Determinism | bitwise repeatable | **add order varies** -> last bits can differ run to run |
| Contention | none | ~hundreds of atomics on one address (small) |
| Needs zeroed output | no | yes (`cudaMemsetAsync`) |

Floating-point addition is **not exactly associative** (rounding), so a different summation order
gives slightly different bits. For reproducible training or exact tests prefer two-pass; for
inference sums where ~1e-7 relative noise is irrelevant, atomics are fine. A single-launch,
deterministic alternative is the "last block done" pattern (exercise 9).

**Callout.** A *tiny* input (say 10^4 elements) is dominated by launch latency, not bandwidth:
the ladder barely matters there; kernel fusion does.

---

## Lesson 11 -- Prefix scan

**Definitions.** Inclusive scan of `[3 1 7 0]` is `[3 4 11 11]`; exclusive is `[0 3 4 11]`. Uses:
stream compaction (`016`), radix sort, allocating output slots (e.g. token routing in LLM serving),
cumulative probabilities for top-p sampling.

```
Hillis-Steele (inclusive, O(n log n) work, log n steps; great inside a warp with shuffles)
 x:        a  b  c  d  e  f  g  h
 offset 1: a  ab bc cd de ef fg gh        (each adds the element 1 to the left)
 offset 2: a  ab abc abcd bcde cdef defg efgh
 offset 4: a  ab abc abcd abcde abcdef abcdefg abcdefgh

Blelloch (exclusive, O(n) work, 2 log n steps; good for large smem scans)
 up-sweep: build partial sums in a tree      then set root = 0
 down-sweep: swap-and-add moving down the tree -> exclusive prefixes
```

**Warp scan** (`warp_inclusive_scan` in `code/scan.cu`): five steps `o = 1,2,4,8,16`; lane `i`
adds the value from lane `i-o` if `i >= o` (`__shfl_up_sync`).

**Block scan** (one element per thread):
1. every warp scans itself;
2. last lane of each warp writes the warp total to smem; warp 0 scans those totals;
3. each warp adds the scanned total of all earlier warps.

**Multi-block = three phases** (blocks cannot talk mid-kernel):
```
tiles:     |  tile 0  |  tile 1  |  tile 2  |  tile 3  |
phase 1:   scan each tile locally; tile totals T0 T1 T2 T3
phase 2:   scan [T0 T1 T2 T3] -> [T0, T0+T1, T0+T1+T2, ...]
phase 3:   tile k adds (scanned totals)[k-1] to all its elements
```
Traffic: read N + write N (phase 1), tiny phase 2, read N + write N (phase 3) = about **4N**
element transfers versus the 2N floor. Hence **decoupled look-back** (Merrill & Garland,
*Single-pass Parallel Prefix Scan with Decoupled Look-back*, NVIDIA technical report): each
tile publishes a status flag + value in global memory; a tile *looks back* at predecessors' flags
to assemble its prefix, so data is read once and written once (~2N). CUB's `DeviceScan` uses this
approach. Implementing it correctly (fences, flag packing) is subtle -- read first, write later.

**Worked numbers.** N = 2^20 floats = 4 MiB. 3-phase traffic ~ 4 x 4 MiB = 16 MiB; look-back
~ 2 x 4 MiB = 8 MiB: roughly half the DRAM traffic.

**Test design.** `scan.cu` uses small integers (0..2) so all float prefix sums are exact (< 2^24),
letting the check use `!=` safely, and a deliberately ragged `n` to test tail handling. The phase-2
scan reuses `scan_tile` in one block of 1024 threads, so this demo supports up to 1024 tiles.

**Bank conflicts in Blelloch.** The textbook version has strided smem accesses (like v1);
the GPU Gems 3 chapter adds index padding. Exercise 8.

---

## Lesson 12 -- Softmax

`softmax(x)_j = exp(x_j) / sum_k exp(x_k)`. **Overflow:** fp32 `exp(x)` overflows to `inf` for x above about 88.7 (the largest float is ~3.4e38),
and fp16 overflows already around x = 11. **Safe softmax** subtracts the row
max `m`: mathematically identical, numerically safe. That means **two reductions per row**
(max, then sum).

**Rung S0: 3-pass.** (1) max, (2) sum of exp, (3) write exp/sum. Traffic per row, if nothing is
cached: read C + read C + read C + write C = **4C** elements.

**Rung S1: online softmax.** Keep a running `(m, d)`; when a new `x` arrives:
```
m' = max(m, x);   d' = d * exp(m - m') + exp(x - m')
```
Merging two partial states: `m = max(m1,m2); d = d1*exp(m1-m) + d2*exp(m2-m)` -- **associative**,
so it works in per-thread loops *and* in the shuffle tree. Stats now need ONE read pass; the output
pass is a second read: 2 reads + 1 write = **3C**. (Paper: *Online normalizer calculation for
softmax*, Milakov & Gimelshein; verify the exact title yourself.) In code, `-INFINITY` marks an
empty state and `md_merge` guards it, avoiding `(-inf) - (-inf) = NaN`.

**Rung S2: warp-per-row.** For rows up to a few thousand columns give each row to **one warp**: no
shared memory, no `__syncthreads`, reductions via `__shfl_xor_sync` (the xor "butterfly" leaves
the result in *every* lane, so no broadcast step). Holding the row in registers (each lane keeps
`C/32` values) lets the second pass skip DRAM: true **2C** traffic (exercise 7).

```
Traffic per row of C elements
 3-pass (no cache help): 4C    online + 2nd pass: 3C    register-cached (small C): 2C  <- floor
```

**Worked numbers.** R=8192, C=1024, fp32: ideal traffic = 2 x 8192 x 1024 x 4 B = 67,108,864 B
(floor 74.6 us at the hypothetical 900 GB/s). 3-pass without cache help moves 134,217,728 B ->
floor 149 us. L1/L2 caches often absorb part of the repeated reads for rows this small, so the
measured gap may be smaller than the traffic ratio -- that is exactly what you test.

**Road to FlashAttention.** Attention is `softmax(QK^T)V`. The score matrix is `seq x seq`;
writing it to DRAM is the bottleneck. FlashAttention (*FlashAttention: Fast and Memory-Efficient
Exact Attention with IO-Awareness*) processes K/V in tiles and uses the online-softmax recurrence
to rescale the running output as the max changes, never materialising the matrix. If you understand
`md_merge` in `softmax.cu`, you understand the core trick.

Code: `code/softmax.cu` (CUDA), `code/softmax_triton.py` (Triton).

---

## Lesson 13 -- CUB and Triton equivalents

**CUB** ships with the CUDA Toolkit as header-only templates (`<cub/cub.cuh>`).

| Level | Reduce | Scan | When |
|---|---|---|---|
| Warp | `cub::WarpReduce<T>` | `cub::WarpScan<T>` | inside your kernel, per warp |
| Block | `cub::BlockReduce<T, BLOCK>` | `cub::BlockScan<T, BLOCK>` | inside your kernel, per block |
| Device | `cub::DeviceReduce::Sum/Max/...` | `cub::DeviceScan::InclusiveSum/ExclusiveSum` | whole array, host-callable |
| Segmented | `cub::DeviceSegmentedReduce::Sum` | -- | one result per row/segment |

Device functions use the **two-call pattern**: first call with `d_temp_storage = nullptr` fills
`temp_storage_bytes`; allocate; second call runs. `BlockReduce` results are valid in thread 0
only; reusing `TempStorage` needs a `__syncthreads()` in between. `code/cub_equivalents.cu` shows
every level.

| Ours | CUB / library |
|---|---|
| `warp_sum` | `cub::WarpReduce<T>(tmp).Sum(v)` |
| `block_sum` | `cub::BlockReduce<T,N>(tmp).Sum(v)` |
| `reduce_v6` + second pass | `cub::DeviceReduce::Sum` |
| `scan_tile` + 3 phases | `cub::DeviceScan::InclusiveSum` (look-back inside) |
| row-wise sums | `cub::DeviceSegmentedReduce::Sum` |
| `softmax_*` | framework fused kernels (e.g. `torch.softmax`), cuDNN, or Triton |

Thrust (`thrust::reduce`, `thrust::inclusive_scan`) is a higher-level C++ layer in the toolkit,
convenient for prototypes; check docs for version specifics.

**Triton** (`code/softmax_triton.py`): one *program* per row; `tl.max` / `tl.sum` generate the
shuffle/smem reductions for you. Popular for fused norm/softmax kernels in LLM inference; you give
up control of the exact instruction mix.

**Rule of thumb.** Write your own reduction when it is *fused* into something else (norm +
quantise, softmax + mask) or has a custom operator; otherwise call CUB.

---

## Lesson 14 -- Measuring honestly

1. Warm up (first launch pays context/cache-cold costs).
2. Time many repetitions with `cudaEvent`s and divide.
3. Verify against a double-precision CPU result *before* trusting any time.
4. Report **effective bandwidth**, not just ms; compare with a copy-kernel ceiling.
5. Use inputs larger than L2 cache, else you measure cache, not DRAM (L2 size varies by GPU).
6. Keep clocks/thermals steady; run several times, report the median.
7. Profile (Nsight Compute) to confirm *why* a rung helped: memory throughput %, shared-memory
   bank conflicts, warp stall reasons (module 20).

**Expected shape of results (reasoning, not data).**

```
effective GB/s
  ^                                              ______ v5/v6/v7 ~ near-copy ceiling
  |                                  ___--------
  |                       ___-------  v3,v4
  |             ___------ v2
  |   __---- v1
  | v0
  +--------------------------------------------------> rung
```
v0->v2 remove instruction/sync waste; v3-v4 remove idle work; v5-v7 keep memory saturated. If two
adjacent rungs tie, your GPU was already saturated at the earlier one -- a *finding*, not a failure.

**Next:** GEMM (modules 25/26), then fused attention and kernel fusion for inference.

---

## Files

| File | What it is |
|---|---|
| `code/reduce_ladder.cu` | v0..v7 sum reduction + timing/verification harness |
| `code/scan.cu` | warp/block/3-phase scan + Blelloch |
| `code/softmax.cu` | 3-pass, online, warp-per-row softmax |
| `code/cub_equivalents.cu` | CUB device/block/warp equivalents |
| `code/softmax_triton.py` | Triton row-softmax |
| `code/cost_model.py` | bytes/bandwidth floor calculator (pure Python) |
| `exercises.md` | graded exercises + quiz |
| `cheatsheet.md` | one-page recall sheet |

## References (by title; look them up yourself)

- *Optimizing Parallel Reduction in CUDA* (Mark Harris, NVIDIA) -- origin of the ladder idea.
- *Parallel Prefix Sum (Scan) with CUDA* (GPU Gems 3 chapter) -- Blelloch scan with padding.
- *Single-pass Parallel Prefix Scan with Decoupled Look-back* (Merrill & Garland).
- *Online normalizer calculation for softmax* (Milakov & Gimelshein).
- *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness* (Dao et al.).
- CUDA C++ Programming Guide (warp shuffle, shared memory banks); CUB documentation in your toolkit.
