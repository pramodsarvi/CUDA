# Module 39: Scientific and Classic Algorithms, and How to Design Them for a GPU

> You asked for algorithms "so I can understand the design". This module is therefore organised around
> **design reasoning**, not API calls. For each algorithm you get the same seven things:
>
> 1. the **serial baseline** (the algorithm as you would first write it on a CPU),
> 2. **why it does not map to a GPU directly**,
> 3. the **design insight / redesign**,
> 4. a **diagram** of data movement and thread mapping,
> 5. **work / span and memory-traffic analysis**, with a **tiny example traced by hand**,
> 6. a **runnable implementation** (in `code/`) with a CPU reference to check against,
> 7. **pitfalls and when NOT to use it**.

---

## 0. Honesty notes (read first)

* **The code was written without access to `nvcc` or a GPU.** It has not been compiled or run by the author. I
  re-read every kernel and hand-checked the indexing, and every "expected" number in this document was computed
  by hand or with a throw-away Python script, but you should expect to fix a typo or two. Each program prints
  `PASS`/`FAIL` against a CPU reference, so you will find out immediately whether it works on your machine.
* **There are no benchmark results here.** Where I talk about speed I give *formulas* (bytes moved, operations)
  or clearly say "illustrative". Measure on your own GPU (Nsight Systems / Nsight Compute, or `cudaEvent` timing).
* Library code (cuFFT, cuRAND, Thrust, ...) is what you should use in real projects. The hand-written versions
  here exist so you can see *why* the libraries are built the way they are.
* Papers and books are cited by exact title only; look them up yourself.

## 1. Vocabulary (terms used throughout)

| Term | Meaning |
|---|---|
| **Work** `W` | Total number of basic operations the algorithm performs (what one CPU core would do serially). |
| **Span** `S` (a.k.a. depth, critical path) | Length of the longest chain of operations that *must* run one after another. Even with infinite processors you need at least `S` steps. |
| **Parallelism** | `W / S`. How many processors you could keep busy. |
| **Dependency** | "B needs A's result". A dependency chain is what creates span. |
| **Arithmetic intensity** | FLOPs performed per byte moved to/from global memory. Low (< ~10) means *memory-bound*; high means *compute-bound*. |
| **Memory-bound / compute-bound** | Whether runtime is dominated by moving data or by arithmetic. |
| **Tile** | A rectangular chunk of data a thread block works on together. |
| **Halo / ghost cells / overlap** | Extra cells around a tile that belong to neighbouring tiles but are needed to compute the tile's outputs. |
| **Shared memory** | Small, fast, on-chip memory shared by one thread block. Needs `__syncthreads()` for safe sharing. |
| **Coalesced access** | Neighbouring threads of a warp touching neighbouring addresses so the hardware merges them into few memory transactions. |
| **Warp** | 32 threads that execute in lock-step. |
| **Kernel launch as barrier** | Two kernels on the same stream run one after the other, so "launch, launch, launch" is the simplest *global* synchronisation. It costs a launch overhead each time (microseconds; hardware dependent). |
| **Wavefront / anti-diagonal** | Cells `(i,j)` with the same `i+j`. In DP tables where a cell depends on up/left/up-left, a whole anti-diagonal is independent. |
| **Butterfly** | The 2-input, 2-output building block of the FFT. |
| **Twiddle factor** | The complex constant `w = exp(-2*pi*i*j/len)` multiplied inside a butterfly. |
| **Counter-based RNG** | A random generator that is a pure function `value = f(seed, stream, counter)`. No state to carry. |

## 2. The design method we will apply every time

A recipe that works for almost any algorithm:

```mermaid
flowchart TD
  A[Serial algorithm] --> B{Find the dependencies:<br/>what must happen before what?}
  B -->|few / none| C[Embarrassingly parallel:<br/>1 thread per output]
  B -->|local, regular| D[Tile + halo in shared memory<br/>stencil, image, string]
  B -->|all-to-all reuse| E[Tile the REUSED operand<br/>N-body, matmul]
  B -->|layered / staged| F[One kernel (or barrier) per stage<br/>FFT, scan, sort]
  B -->|wave-shaped| G[Process one wavefront at a time<br/>LCS, edit distance, matrix chain, FW]
  B -->|reduction of random work| H[Independent streams + tree reduction<br/>Monte Carlo]
  C & D & E & F & G & H --> I[Count work, span, bytes moved]
  I --> J{Memory-bound?}
  J -->|yes| K[Cut traffic: reuse, fuse, tile]
  J -->|no| L[Cut instructions / divergence]
```

The questions to ask, in order:

1. **What is the unit of independent work?** (one cell? one pair? one butterfly? one sample?)
2. **Which data does each unit read, and is it shared with neighbouring units?** Sharing means reuse, and reuse means shared memory.
3. **What is the longest dependency chain** (span)? If it is long, can we reorder the loops to expose a wavefront or stages?
4. **How many bytes move per useful operation?** If large, restructure to move fewer.
5. **Is the problem big enough?** GPUs lose on tiny problems (launch + transfer overhead).

Keep these in mind; each section below answers them concretely.

---

## 3. Stencils and halo tiling  (`code/stencil_halo.cu`)

### 3.1 Serial baseline

A **stencil** updates each grid cell from a fixed pattern of neighbours. The 2D 5-point Jacobi heat step:

```c
for (y = 1; y < H-1; y++)
  for (x = 1; x < W-1; x++)
    out[y][x] = 0.25f * (in[y][x-1] + in[y][x+1] + in[y-1][x] + in[y+1][x]);
```
Boundary cells keep their value (a *Dirichlet* boundary). Repeat for many time steps, swapping `in`/`out`.
(Example 017, Game of Life, is the same family: a neighbour-dependent update on a 2D grid.)

### 3.2 Why it does not map directly

It *does* map: every `out[y][x]` is independent of every other (they read only `in`). One thread per cell is correct
and trivially parallel. The problem is **efficiency**: each thread issues 4 loads of neighbours, and neighbouring
threads load overlapping data, so the same value is requested by 4 different threads. Caches (L1/L2) absorb a lot
of this on modern GPUs, so the naive kernel is not terrible, but the traffic is not under your control, and in 3D or
for wide stencils the redundancy grows.

### 3.3 Design insight

> **Each input value is needed by several outputs. Load it once per block into shared memory, then let all those
> outputs read it from there.**

A block that produces a `T x T` output tile needs a `(T+2) x (T+2)` input region: the tile plus a one-cell **halo**.

### 3.4 Diagram

```
Input grid (global memory)                 Shared-memory tile for ONE block (T = 4 here)

 . . . . . . . . . . . .                       halo (loaded by edge threads)
 . +-------+-------+ . .                         h h h h
 . | blk   | blk   | . .                       h . . . . h        '.' = interior: each thread loads
 . | (0,0) | (1,0) | . .      --->            h . . . . h              its own cell
 . +-------+-------+ . .                       h . . . . h        'h' = halo: loaded by the threads
 . | blk   | blk   | . .                       h . . . . h              on the tile edge (one extra load)
 . | (0,1) | (1,1) | . .                         h h h h
 . +-------+-------+ . .                       corners NOT needed for a 5-point stencil

Thread (tx,ty) -> output cell (bx*T+tx, by*T+ty); it reads s[ty+1][tx+1] and its 4 shared neighbours.
Edge threads (tx==0, tx==T-1, ty==0, ty==T-1) each do ONE extra global load for the halo.
```

### 3.5 Work, span, traffic, and a hand trace

* **Work**: `W = 4 adds + 1 multiply` per interior cell, ~`5 H W` flops per step. **Span** per step: O(1)
  (all cells independent). Across `K` steps the span is `K` (each step needs the previous one).
* **Global loads per output** (ignoring caches):
  naive = 4 (neighbours) ; tiled = `(T^2 + 4T) / T^2 = 1 + 4/T` (interior + four halo strips; corners skipped).

| T | tiled loads/output | naive loads/output |
|---|---|---|
| 2 | 3.0 | 4 |
| 4 | 2.0 | 4 |
| 8 | 1.5 | 4 |
| 16 | 1.25 | 4 |
| 32 | 1.125 | 4 |

  The `1 + 4/T` formula is the "surface-to-volume" ratio: halo is surface, tile is volume. Bigger tiles waste less
  but use more shared memory and give fewer blocks.
* **Arithmetic intensity** is about 5 flops / 8 bytes (one 4-byte load + one 4-byte store per cell once reuse is
  perfect) = about 0.6 flop/byte. That is *far* below any GPU's compute-to-bandwidth ratio, so a stencil is
  **memory-bound**. The best you can do per step is move each cell in and out once.

**Hand trace.** Take a 4x4 grid with `in[y][x] = 10*y + x`:

```
 0  1  2  3
10 11 12 13
20 21 22 23
30 31 32 33
```
Output at (x=1, y=1): `0.25 * (in[1][0] + in[1][2] + in[0][1] + in[2][1]) = 0.25 * (10 + 12 + 1 + 21) = 44/4 = 11`.
With `T=2`, the block at (0,0) owns outputs (0..1, 0..1). Its shared tile is the 4x4 region covering x,y in -1..2
(clamped at the real boundary); only the 4 interior neighbours of each output are read from shared memory.
Notice (1,1)'s value, 11, equals its own input: a linear field is a fixed point of the Jacobi average.

### 3.6 Implementation notes

`stencil_halo.cu` contains `jacobi_naive` and `jacobi_tiled`, ping-pongs two buffers for 50 steps, and compares both
with a CPU loop. Things to notice:
* **No early `return` before `__syncthreads()`.** Threads outside the grid must still reach the barrier
  (loads are clamped so they are safe).
* The grid size 517 x 389 is not a multiple of 16 on purpose, to test edge handling.

### 3.7 Pitfalls / when NOT to use

* Shared-memory tiling gives **little gain** for a small 2D stencil on a GPU with good caches; it pays more for
  3D stencils, wide radii, or when you need register/shared reuse for multiple fields. Always measure.
* **Temporal blocking** (do several time steps per loaded tile, redundantly recomputing a shrinking halo) is the
  real next step for memory-bound stencils. The halo must then be `K` cells wide for `K` fused steps. It is
  complex; do it only when the profile says you are bandwidth-bound.
* Bank conflicts: with `float s[T+2][T+2]` and `T+2 = 18`, a 16x16 block's warp covers *two* tile rows (16 threads
  each), which sit 18 floats apart. Row offsets 0..15 and 18..33 overlap modulo 32 banks (offsets 32, 33 land on banks
  0, 1), so expect at worst a 2-way conflict on a couple of lanes; accesses *down a column* (stride 18, gcd(18,32)=2)
  are also at worst 2-way. Minor, but if you change `T`, re-check (or profile with Nsight Compute).
* Forgetting that `in` and `out` must be different buffers (in-place update gives wrong, order-dependent results).

---

## 4. FFT: Cooley-Tukey stages on the GPU  (`code/fft.cu`)

### 4.1 Serial baseline

The **Discrete Fourier Transform** of `N` samples:

```
X[k] = sum_{n=0}^{N-1} x[n] * exp(-2*pi*i * n*k / N),      k = 0..N-1
```
Direct evaluation is `N^2` complex multiply-adds. The **FFT** (Cooley-Tukey, radix-2) uses the fact that
the sum splits into even-indexed and odd-indexed samples:

```
X[k]       = E[k] + w^k * O[k]        E = DFT of even samples (size N/2)
X[k + N/2] = E[k] - w^k * O[k]        O = DFT of odd  samples (size N/2),   w = exp(-2*pi*i/N)
```
The pair `(E[k], O[k]) -> (X[k], X[k+N/2])` is one **butterfly**. Recursing gives
`T(N) = 2 T(N/2) + N/2 butterflies`, i.e. `(N/2) log2 N` butterflies in total: `O(N log N)` work.

### 4.2 Why it does not map directly

The textbook version is **recursive**, and GPU threads do not do deep recursion well. Also the recursion is
unbalanced in time: the top level has 1 big merge, the bottom has `N/2` tiny ones. There is, however, a very
regular structure hiding inside.

### 4.3 Design insight

> **Unroll the recursion bottom-up.** Start from `N` trivial 1-point DFTs. Stage 1 merges pairs into 2-point DFTs,
> stage 2 merges those into 4-point DFTs, ... stage `log2 N` yields the full DFT. **Within a stage, all `N/2`
> butterflies are independent. Between stages there is a dependency.** So: `log2 N` stages, each fully parallel.

Because we merge bottom-up, the inputs must start in **bit-reversed order** (the even/odd splitting repeatedly
sorts index bits from least significant to most significant). For `N = 8` the order of input indices is
`0,4,2,6,1,5,3,7` (binary `000,100,010,110,001,101,011,111`).

### 4.4 Diagram (N = 8)

```
 input idx:   0   4   2   6   1   5   3   7        (bit-reversed order, positions p0..p7)
 position:   p0  p1  p2  p3  p4  p5  p6  p7

 Stage 1 (len=2, half=1)   pairs at distance 1:  (0,1) (2,3) (4,5) (6,7)       4 butterflies  t=0..3
 Stage 2 (len=4, half=2)   pairs at distance 2:  (0,2) (1,3) (4,6) (5,7)       4 butterflies
 Stage 3 (len=8, half=4)   pairs at distance 4:  (0,4) (1,5) (2,6) (3,7)       4 butterflies

 one butterfly:      a[i0] ---------(+)----> a[i0] = u + v
                               \   /
                                \ /      v = a[i1] * w     w = exp(-2*pi*i * j/len)
                                / \
                     a[i1] --*w--(-)----> a[i1] = u - v
```
Thread mapping in `butterfly_stage` (`t` = thread id, `0 <= t < N/2`):

```
half  = len/2
group = t / half          which independent sub-DFT pair this butterfly belongs to
j     = t % half          position inside the half  -> also the twiddle exponent
i0    = group*len + j     i1 = i0 + half
```
Stage `len=4`, `N=8`: t=0 -> (group0, j0) -> (0,2); t=1 -> (0,j1) -> (1,3); t=2 -> (group1, j0) -> (4,6); t=3 -> (5,7). Matches the diagram.

### 4.5 Work, span, traffic, and a hand trace

* **Work**: `(N/2) log2 N` butterflies; each = 1 complex multiply (4 mul + 2 add) + 2 complex add/sub (4 add)
  = 10 flops, so `5 N log2 N` flops (the standard FFT flop count). For `N = 8`: 12 butterflies, 120 flops, versus the
  direct DFT's `N^2 = 64` complex multiply-adds (= 512 real flops with 8 per complex multiply-add). The gap grows
  fast: for `N = 2^20` the direct method needs about `10^12` complex ops, FFT about `10^7` butterflies.
* **Span**: `log2 N` stages (plus the permutation). Parallelism per stage: `N/2`.
* **Memory traffic** (one kernel per stage, global memory): each stage reads and writes all `N` complex values,
  8 bytes each: `16 N` bytes per stage, so about `16 N log2 N` bytes in total plus `16 N` for bit reversal.
  For `N = 2^20`: `16 * 2^20 * 20 = 335,544,320` bytes (about 320 MiB) of traffic to transform 8 MiB of data.
  Arithmetic intensity is `5 N log2 N / (16 N log2 N) = 0.31 flop/byte`: **memory-bound**.
* **The real design lever**: fuse several stages into one kernel working in shared memory/registers
  ("radix-2^k" passes). If a block can hold a 1024-point sub-FFT (10 stages) in shared memory, a 2^20-point FFT
  needs only 2 passes over global memory (about `2 * 16 N = 32 N` bytes, roughly 10x less than 20 passes). This is
  the central idea in production FFT libraries such as cuFFT. (The "four-step" / "six-step" FFT builds on it.)

**Hand trace, N = 4, x = [1, 2, 3, 4].**

```
bit-reversed order of indices (0,2,1,3):         a = [1, 3, 2, 4]
Stage 1 (len 2, w = 1):   (1,3) -> (1+3, 1-3) = (4, -2)
                          (2,4) -> (2+4, 2-4) = (6, -2)          a = [4, -2, 6, -2]
Stage 2 (len 4):
   j=0: w = 1:            u = a0 = 4,  v = a2*1 = 6      ->  a0 = 10,        a2 = 4-6 = -2
   j=1: w = exp(-i*pi/2) = -i:
                          u = a1 = -2, v = a3*(-i) = (-2)(-i) = 2i  -> a1 = -2+2i,  a3 = -2-2i
result  X = [10, -2+2i, -2, -2-2i]
```
Check directly: `X[1] = 1 + 2(-i) + 3(-1) + 4(i) = -2 + 2i`. OK. `fft.cu` prints this tiny case and then a 1024-point
random test against a double-precision naive DFT.

### 4.6 Implementation notes

* `bitrev_kernel` uses `__brev` (reverse all 32 bits) then shifts right by `32 - log2N`. It is out-of-place to avoid
  a read/write race between thread `i` and thread `rev(i)`.
* `butterfly_stage` is launched `log2 N` times; the launch boundary is the inter-stage barrier.
* Twiddles via `sincospif(-2*j/len)` (computes `sin(pi*x), cos(pi*x)`); a precomputed table is the usual alternative.
* Memory access: consecutive `t` map to consecutive `j` (adjacent addresses) when `half >= 32`, so loads coalesce.
  For the first few stages (`half` = 1, 2, 4...) accesses are strided and less efficient, another reason to fuse
  the early stages into one shared-memory kernel.

### 4.7 Pitfalls / when NOT to use

* **Do not write your own FFT for production**: use cuFFT. This code is for understanding.
* Needs power-of-two `N`. Other sizes need mixed-radix or Bluestein algorithms.
* Single precision accumulates error ~ `O(log N)` * epsilon; compare with a tolerance relative to the largest `|X|`.
* Small transforms (`N` below a few thousand) are launch-bound unless batched. Batch many FFTs per launch.
* Alternative formulations: Stockham (auto-sort, no bit reversal, ping-pong buffers), decimation in frequency (DIF).

---

## 5. N-body (all-pairs) and tiling the reused operand  (`code/nbody.cu`)

### 5.1 Serial baseline

`N` bodies with positions `p_i` and masses `m_j`. Acceleration on body `i`:

```
a_i = sum_{j} m_j * (p_j - p_i) / ( |p_j - p_i|^2 + eps^2 )^(3/2)
```
(`eps` is *softening*: it prevents division by zero and tames close encounters; with it, `j == i` contributes exactly 0.)

```c
for (i = 0; i < N; i++) { a[i] = 0; for (j = 0; j < N; j++) a[i] += force(p[i], p[j]); }
```
`N^2` interactions, about 20 flops each (a commonly quoted figure; see the chapter "Fast N-Body Simulation with CUDA"
in *GPU Gems 3*).

### 5.2 Why it does not map directly

Again it maps (one thread per `i`), but the naive version has every thread read all `N` bodies from global
memory: `N^2` loads of 16 bytes (a `float4`). Thread `i` and thread `i+1` read *exactly the same* `p_j` at the same time.

### 5.3 Design insight

> **Tile the operand that every thread reuses.** A block of `B` threads loads `B` bodies (`j` tile) into shared
> memory *once*; all `B` threads then each do `B` interactions with it; then move to the next tile.

Each loaded body is now used `B` times (once per thread of the block) instead of once.

### 5.4 Diagram

```
        j ->   tile 0        tile 1        tile 2   ...          (each tile = B bodies, loaded to shared mem)
     +---------------------------------------+
 i   |  B x B      B x B      B x B           |  <- block 0 (threads own i = 0..B-1)
 |   |  interact   interact   interact       |
 v   +---------------------------------------+
     |  ...                                  |  <- block 1 (threads own i = B..2B-1)
     +---------------------------------------+

 Loop in each block:  for tile in tiles:  [all threads: shared[tid] = pos[tile*B + tid]]  __syncthreads()
                                          [each thread: for k<B: acc_i += interact(p_i, shared[k])]  __syncthreads()
 Inside the k loop every thread reads the SAME shared[k] at the same time -> hardware broadcast, no bank conflict.
```

### 5.5 Work, span, traffic, and a hand trace

* **Work**: `N^2` interactions, about `20 N^2` flops. **Span**: each `a_i` is a sum of `N` terms, so
  `O(N)` serial per thread (could be `O(log N)` with a parallel reduction, which you only need if `N` is small
  relative to the number of GPU threads). Parallelism: `N` (one per body).
* **Global-memory traffic** (ignoring caches): naive `16 N^2` bytes; tiled `16 N^2 / B` bytes (+ `O(N)`).
  Example, `N = 8192`, `B = 256`: `N^2 = 67,108,864`; naive `1,073,741,824` bytes = 1 GiB; tiled `4,194,304` bytes = 4 MiB.
* **Arithmetic intensity** (tiled): per block per tile it does `B*B` interactions (`20 B^2` flops) for `16 B` bytes
  loaded, i.e. `20 B / 16` flop/byte = `1.25 B`; at `B = 128` that is 160 flop/byte: **compute-bound**.
  This is the opposite regime from stencils and FFT. After tiling, the next lever is instruction-level:
  `rsqrtf`, fused multiply-adds, loop unrolling, several bodies per thread.

**Hand trace.** Three bodies, `eps = 0`: `p0=(0,0,0)`, `m0=1`; `p1=(1,0,0)`, `m1=1`; `p2=(0,2,0)`, `m2=2`.
Acceleration of body 0:
* from body 1: `r=(1,0,0)`, `|r|^2=1`, `m1 / |r|^3 = 1` -> `(1,0,0)`.
* from body 2: `r=(0,2,0)`, `|r|^2=4`, `|r|^3=8`, `m2/8 = 0.25` -> `0.25*(0,2,0) = (0,0.5,0)`.
* from body 0 itself: `r = 0` -> 0 (with `eps>0` the denominator is nonzero and the numerator is exactly 0).
* total `a0 = (1, 0.5, 0)`.

Tiling with `N=4, B=2`: block 0 owns bodies {0,1}, block 1 owns {2,3}; tile 0 = bodies {0,1}, tile 1 = bodies {2,3}.
Naive: each of the 4 threads loads all 4 bodies = 16 body loads. Tiled: each block loads 4 bodies (2 tiles of 2), 2 blocks = 8 loads.
The saving factor is `B = 2` here, and `B` in general.

### 5.6 Implementation notes

* Padding: when `N` is not a multiple of `B`, out-of-range bodies are loaded as `(0,0,0,m=0)` so they exert no force.
  The kernel still runs `__syncthreads()` in every thread (no early return).
* `float4` (x,y,z,mass) gives one 16-byte aligned load.
* Accuracy test is a relative error versus a double-precision CPU loop.

### 5.7 Pitfalls / when NOT to use

* All-pairs is `O(N^2)`. For `N` much beyond ~10^5-10^6 you want an `O(N log N)` or `O(N)` method
  (Barnes-Hut tree, fast multipole method, particle-mesh). These are irregular and much harder on GPUs.
* Float summation order differs between CPU and GPU: compare with a tolerance, never with `==`.
* Close encounters and long time integration need a stable integrator (leapfrog / symplectic), not just a fast force kernel.
* If `B` is too large (shared memory or registers) occupancy drops; `B` = 128-256 is a common starting point (tune!).

---

## 6. Monte Carlo and random numbers  (`code/montecarlo.cu`)

### 6.1 Serial baseline

Estimate an expectation by averaging random samples. Example 1: estimate `pi` by throwing darts at the unit square:
`pi ~ 4 * (darts with x^2 + y^2 < 1) / (total darts)`. Example 2: price a European call option under geometric
Brownian motion by averaging discounted payoffs:

```
S_T = S0 * exp( (r - sigma^2/2) T + sigma * sqrt(T) * Z ),  Z ~ N(0,1)
price = exp(-rT) * E[ max(S_T - K, 0) ]
```
```c
for (s = 0; s < N; s++) sum += f(random_sample());
estimate = sum / N;
```

### 6.2 Why it does not map directly

The samples are independent, so the *algorithm* is perfectly parallel. The obstacles are all about the **random
number generator (RNG)**:

1. A classic RNG has **state** that advances sequentially (`x_{n+1} = f(x_n)`). Threads cannot share one state.
2. If each thread seeds its own copy with `seed + tid`, weak generators produce **correlated streams**, silently
   biasing the result.
3. Storing a large per-thread state (some generators have hundreds of bytes) costs memory and bandwidth.
4. The sum at the end is a **reduction**; naive `atomicAdd` on one counter from millions of threads serialises.

### 6.3 Design insight

> **Use a counter-based RNG:** `random = hash(seed, stream_id, counter)`. Every sample's random numbers are a pure
> function of *which sample it is*, so there is no state, no sequential dependence, and the result is reproducible
> and independent of how you launch (and the CPU can replay it exactly).
> **Then reduce hierarchically:** each thread accumulates privately, the block reduces in shared memory, and the
> host (or a second kernel) sums one partial per block.

Philox (from the paper *Parallel Random Numbers: As Easy as 1, 2, 3*) is the well-known counter-based family and
is available through cuRAND. This module's code uses the tiny **splitmix64** mixer (from the paper *Fast Splittable
Pseudorandom Number Generators*) because it is 6 lines and exactly reproducible on the CPU, which lets us test the
GPU result for *exact* equality. For real statistics, use cuRAND.

### 6.4 Diagram

```
 thread tid (stream)       counter k = 0,1,2,...            per-thread loop
 +--------+   hash(seed,tid,2k) , hash(seed,tid,2k+1)  -->  (x,y) -> hit? -> hits += 1
 | tid 0  | -------------------------------------------->  hits_0
 | tid 1  | -------------------------------------------->  hits_1        no shared state between threads
 | ...    |
 +--------+
        |  block reduction in shared memory (tree)           block of 8 threads, values 3,1,4,1,5,9,2,6
        v                                                    stride 4:  3+5, 1+9, 4+2, 1+6  = 8,10,6,7
   partial[blockIdx]  --> host sums all partials             stride 2:  8+6, 10+7           = 14,17
                                                             stride 1:  14+17               = 31  (= 3+1+4+1+5+9+2+6)
```

### 6.5 Work, span, error, and a hand trace

* **Work**: `O(N)` samples. **Span**: `O(samples per thread + log(block size))`. Fully parallel across threads.
* **Statistical error** shrinks as `1/sqrt(N)` regardless of dimension. For `pi`: each dart is a Bernoulli trial with
  `p = pi/4 ~ 0.7854`; estimator `4 * (hits/N)` has standard error `4 * sqrt(p(1-p)/N) = 1.642 / sqrt(N)`.
  With the program's `N = 256 blocks * 256 threads * 1000 = 65,536,000` samples: `sqrt(N) = 8096`, error ~ `2.0e-4`.
  To gain one more decimal digit you need **100x** more samples.
* **Memory traffic**: essentially none (only the partial sums are written). Arithmetic-heavy: compute-bound.

**Hand trace (4 darts):** (0.1,0.2): 0.01+0.04=0.05 < 1 in; (0.9,0.9): 1.62 out; (0.6,0.7): 0.36+0.49=0.85 in;
(0.8,0.7): 0.64+0.49=1.13 out. Hits = 2 of 4, so `pi ~ 4*2/4 = 2.0` (very noisy; error ~ `1.64/2 = 0.8`, as the formula predicts).

**Option price:** with `S0=K=100, r=5%, sigma=20%, T=1`, the closed-form Black-Scholes call price is about 10.45.
The program computes the closed form on the CPU and checks that the Monte Carlo price is within 4 standard errors
(statistical test, so a rare false FAIL is possible; try a different seed).

### 6.6 Implementation notes

* `rng64(seed, stream, counter)` = two rounds of splitmix64 mixing. Pi test uses **integer** coordinates
  (31-bit) and an integer circle test `x^2+y^2 < 2^62`, so GPU and CPU agree *exactly* (a floating-point test could differ
  on rare boundary samples because the GPU may fuse multiply-add).
* `block_sum` begins with a `__syncthreads()` so a second call cannot overwrite shared memory that slower threads are still reading.
* Box-Muller turns two uniforms into a Gaussian: `Z = sqrt(-2 ln u1) * cos(2 pi u2)`. `u1` must be in `(0,1]`, never 0.
* Doubles are used in the option sum for accuracy; consumer GPUs have low double-precision throughput (hardware dependent).

### 6.7 Pitfalls / when NOT to use

* **Never** seed many weak generators with consecutive seeds and assume independence.
* Do not use `rand()` or a hand-written LCG for anything that matters; do not trust splitmix64 for demanding statistical work.
* A float accumulator with `10^8` terms loses precision (adding small numbers to a large total). Use per-thread
  accumulation + tree reduction (as here), or double / Kahan summation.
* Monte Carlo is a poor choice for low-dimensional smooth integrals (quadrature converges much faster).
* Variance reduction (antithetic variates, control variates, quasi-random sequences) often beats brute-force sample count.

---

## 7. Dynamic programming wavefront: LCS and edit distance  (`code/lcs_wavefront.cu`)

### 7.1 Serial baseline

**Longest Common Subsequence** (LCS) of strings `a` (length `n`) and `b` (length `m`). Define `L[i][j]` = LCS length
of the first `i` characters of `a` and first `j` of `b`:

```
L[i][j] = L[i-1][j-1] + 1                   if a[i] == b[j]
        = max(L[i-1][j], L[i][j-1])         otherwise            L[0][*] = L[*][0] = 0
```
**Edit (Levenshtein) distance** has the same shape with `min` and `+1` costs and nonzero borders `E[i][0]=i`, `E[0][j]=j`:
`E[i][j] = min(E[i-1][j]+1, E[i][j-1]+1, E[i-1][j-1] + (a[i] != b[j]))`.

```c
for (i = 1; i <= n; i++) for (j = 1; j <= m; j++) L[i][j] = ...;   // O(nm) time
```

### 7.2 Why it does not map directly

Cell `(i,j)` needs `(i-1,j)`, `(i,j-1)` and `(i-1,j-1)`. In the row-by-row loop, `(i,j)` depends on its *left neighbour
computed an instant earlier*. A naive "one thread per cell" has no valid launch order; row-wise or column-wise
parallelism is blocked by the left/up chain. The loop order hides the parallelism.

### 7.3 Design insight

> **Re-slice the table along anti-diagonals.** All cells with the same `d = i + j` depend only on diagonals
> `d-1` and `d-2`. So *all cells of one anti-diagonal are independent*: compute diagonal 2, then 3, then 4, ...
> This is the **wavefront**. Parallelism per step is the diagonal's length (up to `min(n,m)`).

And since only the last **two** diagonals are needed, store **three rolling diagonal buffers** (indexed by row `i`)
instead of the whole `n x m` table: `O(n)` memory instead of `O(nm)`. (If you need the actual subsequence, you must
keep the table or use a divide-and-conquer such as Hirschberg's method.)

### 7.4 Diagram (a 4 x 4 table; numbers are the diagonal index d = i+j)

```
         j=1  j=2  j=3  j=4              wave 2:  (1,1)
 i=1      2    3    4    5               wave 3:  (1,2) (2,1)
 i=2      3    4    5    6               wave 4:  (1,3) (2,2) (3,1)
 i=3      4    5    6    7               wave 5:  (1,4) (2,3) (3,2) (4,1)      <- widest: 4 cells in parallel
 i=4      5    6    7    8               wave 6:  (2,4) (3,3) (4,2)
                                          wave 7:  (3,4) (4,3)
 Cell (i,j) reads:                        wave 8:  (4,4)
   up   (i-1,j)    from wave d-1   (buffer index i-1)
   left (i,j-1)    from wave d-1   (buffer index i)
   diag (i-1,j-1)  from wave d-2   (buffer index i-1)

 Thread mapping: one kernel launch per wave; thread k of the wave -> row i = max(1, d-m) + k.
 Buffers rotate:  (d-2, d-1, d) = (p2, p1, cur)   ->   after the wave:  p2 <- p1, p1 <- cur, cur <- old p2
```

### 7.5 Work, span, traffic, and a hand trace

* **Work**: `n*m` cells. **Span**: `n + m - 1` waves (cell-level span; each wave is one barrier). Parallelism: `nm / (n+m-1)`;
  for `n = m = 2000`: 3,999 waves, average 1,000 cells per wave. The *first and last waves are tiny*: poor utilisation at the corners.
* **Cost of launches**: a launch per wave means ~`n+m` launches. If each wave's work is tiny, launch overhead (microseconds
  each) can dominate; this is the structure's main weakness. Remedies: process the table in **tiles** (a
  block computes a 32x32 sub-table internally on its own diagonals in shared memory, and tiles themselves form a
  coarse wavefront: for a table padded to 2048x2048, 64x64 tiles of 32x32 -> only 127 tile-waves instead of 4,095 cell-waves), or use a single persistent
  kernel with a grid-wide synchronisation (cooperative groups) instead of separate launches.
* **Memory**: `3 (n+1)` ints for diagonals, versus `(n+1)(m+1)` for the full table.
* **Traffic per cell**: 3 reads (two from the previous wave, one from two waves back) + 1 write, plus 2 character reads;
  a tiled version keeps these in shared memory and registers.

**Hand trace.** `a = "ABCB"`, `b = "BDCB"` (rows = a, columns = b), LCS table by waves:

```
wave d=2: (1,1) A/B  -> max(0,0) = 0
wave d=3: (1,2) A/D  -> 0 ;  (2,1) B/B match -> L[1][0]+1 = 1
wave d=4: (1,3) A/C  -> 0 ;  (2,2) B/D -> max(L[1][2]=0, L[2][1]=1) = 1 ;  (3,1) C/B -> max(L[2][1]=1, L[3][0]=0) = 1
wave d=5: (1,4)=0 ;  (2,3) B/C -> max(L[1][3]=0, L[2][2]=1) = 1 ;  (3,2) C/D -> max(L[2][2]=1, L[3][1]=1) = 1 ;  (4,1) B/B -> 1
wave d=6: (2,4) B/B match -> L[1][3]+1 = 1 ;  (3,3) C/C match -> L[2][2]+1 = 2 ;  (4,2) B/D -> max(L[3][2]=1, L[4][1]=1) = 1
wave d=7: (3,4) C/B -> max(L[2][4]=1, L[3][3]=2) = 2 ;  (4,3) B/C -> max(L[3][3]=2, L[4][2]=1) = 2
wave d=8: (4,4) B/B match -> L[3][3]+1 = 3

Final table:        B  D  C  B
              A  0  0  0  0
              B  1  1  1  1
              C  1  1  2  2
              B  1  1  2  3        LCS length = 3  ("BCB")
```
Seven waves with widths 1,2,3,4,3,2,1 (16 cells total), average parallelism 16/7 ~ 2.3. `edit("kitten","sitting") = 3`
(substitute k->s, substitute e->i, insert g), the other self-check in the program.

**Same wavefront idea, other problems:** Smith-Waterman / Needleman-Wunsch alignment, DTW (dynamic time warping),
and many grid DPs share this dependency pattern.

### 7.6 Implementation notes

* `cell()` handles the boundary row/column *by computation* (0 for LCS, `i` or `j` for edit distance) so we never read
  stale entries from the rotating buffers.
* The valid row range on diagonal `d` is `[max(1,d-m), min(n,d-1)]` (so that `1 <= j = d-i <= m`).
* The answer sits at index `n` of the buffer holding diagonal `n+m`.

### 7.7 Pitfalls / when NOT to use

* Short strings (a few hundred characters): CPU wins; the launch overhead and transfer dominate. The GPU shines when you
  align *many pairs* (batch them: one block per pair) or very long sequences.
* Reading the previous wave with `buf[i-1]`/`buf[i]` is easy to get off by one; test with tiny strings against the CPU.
* Cell-per-thread kernels have low arithmetic intensity (a few integer ops per ~16 bytes); they are latency/launch bound, not compute bound.
* Bit-parallel LCS algorithms (processing 32 or 64 table cells per word operation) are an entirely different, often faster, design.

### 7.8 Matrix-chain multiplication (same family)  (`code/matrix_chain.cu`)

**Problem.** Multiply `M_0 ... M_{n-1}` where `M_i` is `p[i] x p[i+1]`. Parenthesisation changes the cost. DP:
`cost[i][j] = min_{i<=k<j} cost[i][k] + cost[k+1][j] + p[i] p[k+1] p[j+1]`, `cost[i][i] = 0`.

**Dependency shape.** `cost[i][j]` depends on shorter chains only. So the wavefront is by **chain length** `L = j-i+1`:
all `n-L+1` cells of one length are independent. One launch per `L`.

**Hand trace**, `p = [10,30,5,60]` (3 matrices: 10x30, 30x5, 5x60):
* `L=2`: `cost[0][1] = 10*30*5 = 1500`; `cost[1][2] = 30*5*60 = 9000`.
* `L=3`: `cost[0][2] = min( k=0: cost[0][0]+cost[1][2] + 10*30*60 = 0+9000+18000 = 27000 ,
  k=1: cost[0][1]+cost[2][2] + 10*5*60 = 1500+0+3000 = 4500 ) = 4500`. Best: `(M0 M1) M2`.

**Work**: number of `(i,k,j)` triples `= (n-1) n (n+1) / 6` (for `n=3`: 4, matches the trace; `n=512`: 22,369,536).
**Span**: `n - 1` chain-length steps. **Weakness**: wave `L` has only `n-L+1` cells but each does `L-1` work, so the
last waves have 1-2 cells doing long serial loops: GPU nearly idle. Fix: assign **one block per cell** and reduce the
`k` loop in parallel (Exercise 8). **Don't use** for small `n` (the DP is `O(n^3)` anyway and `n` is rarely large in practice; the GPU only helps for huge chains).

---

## 8. String matching  (`code/string_match.cu`)

### 8.1 Serial baseline

Find all positions where pattern `P` (length `m`) occurs in text `T` (length `n`). The **KMP** algorithm
(Knuth-Morris-Pratt) scans the text once, maintaining the length `q` of the longest pattern prefix that is a suffix
of what was read, using a precomputed failure table so it never backs up. `O(n + m)`, one pass.

### 8.2 Why it does not map directly

KMP's state `q` after position `t` depends on the state after `t-1`: a **sequential automaton**. Chopping the text
into chunks and running KMP on each seems fine, *except* a match can straddle a chunk boundary.

### 8.3 Design insight

Two designs:

1. **Test every alignment independently.** Thread `p` checks `T[p..p+m-1] == P`. Cost `O(nm)` worst-case, but
   on random text most alignments fail at the first or second character (expected character comparisons per
   alignment for a random alphabet of size `s` is about `1/(1 - 1/s)`, i.e. 1.33 for DNA with `s=4`), and it is perfectly parallel.
2. **Chunk + overlap.** Split text into chunks; each chunk also reads the next `m-1` characters (the **overlap**,
   same idea as a halo). Then no match is lost, and no match is double-counted if each chunk only *reports* matches
   *starting* inside its own range. The same overlap trick lets you run a DFA / Aho-Corasick automaton per chunk,
   which is the approach for **many patterns**.

The code implements design 1 with a shared-memory text tile (design 2's overlap).

### 8.4 Diagram

```
 text:    A B A B A C A B A C ...           pattern P = "ABAC" (m = 4), TILE = 3 (tiny for illustration)
          |--block 0--|--block 1--|
 block 0 reads text[0 .. 3+4-1-1] = text[0..5]   (TILE + m - 1 = 6 chars, 3 of them overlap into block 1's territory)
 thread p in block 0 tests alignment p = 0,1,2 using only shared memory:
   p=0: A B A B  vs  A B A C -> mismatch at k=3
   p=1: B A B A  vs  A B A C -> mismatch at k=0
   p=2: A B A C  vs  A B A C -> MATCH
```

### 8.5 Work, span, traffic

* **Work**: `O(nm)` worst, `~1.33 n` comparisons expected for random 4-letter text. **Span**: `O(m)` per alignment; all alignments parallel.
* **Global traffic**: tiled version loads `(TILE + m - 1) / TILE` bytes per text byte: `(256 + 9) / 256 = 1.035` for `m = 10`.
* **Hand trace above**: text `ABABAC`... pattern `ABAC` gives exactly one match, at position 2.
* **Divergence**: threads in a warp stop at different `k`; a warp runs as long as its slowest thread. On random text this is mild;
  on highly repetitive text (e.g. `AAAA...A` with pattern `AAAB`) every thread runs to the end (`O(nm)`).

### 8.6 Implementation notes

* Pattern in `__constant__` memory (all threads read the same address at the same time: broadcast).
* Output: a `hit[]` byte per position plus an `atomicAdd` counter. For a *list* of positions use stream compaction (example 016).
* Dynamic shared memory size = `TILE + m - 1` bytes, passed as the third launch parameter.
* Pattern length capped at 64 by the constant array; raise `MAXPAT` if needed.

### 8.7 Pitfalls / when NOT to use

* A single pattern in a text already in CPU memory: a CPU using SIMD `memchr`/Boyer-Moore-style skipping is often competitive once you add the PCIe transfer.
* The GPU is attractive for **many patterns** (Aho-Corasick), **approximate** matching (edit-distance wavefront from section 7), or text that already lives on the device.
* Large alphabets / rare first characters: prefilter by first character and let most threads exit immediately.
* Forgetting the overlap (or double-reporting at chunk boundaries) is *the* classic bug.

---

## 9. Floyd-Warshall, blocked  (`code/floyd_warshall.cu`)

### 9.1 Serial baseline

All-pairs shortest paths on `N` vertices. `d[i][j]` starts as the edge weight (`INF` if none, `d[i][i]=0`):

```c
for (k = 0; k < N; k++)           // allow vertex k as an intermediate
  for (i = 0; i < N; i++)
    for (j = 0; j < N; j++)
      d[i][j] = min(d[i][j], d[i][k] + d[k][j]);
```
`O(N^3)`. Invariant: after round `k`, `d[i][j]` is the shortest path using only intermediate vertices `0..k`.

### 9.2 Why it does not map directly

* The `k` loop is **inherently sequential**: round `k` needs round `k-1`'s complete result. (Span = `N` rounds.)
* Within a round, the `(i,j)` cells are independent, so the naive GPU port launches `N` kernels of `N^2` threads.
  That is parallel but **bandwidth-wasteful**: every cell reads row `k` and column `k` (shared by a whole row/column
  of threads) and reads+writes its own cell, for only one add and one compare. That is `~N^3` global memory operations.
* The in-place update is only safe because round `k` never changes row `k` or column `k` (since `d[k][k] = 0`).

### 9.3 Design insight

> **Block it, like matrix multiplication.** Floyd-Warshall is a `(min,+)` "matrix product" with an extra
> dependency. Process `BS` values of `k` at a time (`BS` x `BS` tiles). Per *round of tiles* `kb`:
>
> * **Phase 1**: do plain FW inside the diagonal tile `(kb,kb)` (it depends only on itself).
> * **Phase 2**: update tiles in the same tile-row and tile-column as `(kb,kb)`; they depend on the finished diagonal tile and on themselves.
> * **Phase 3**: update **every other tile** `(a,b)` as a `(min,+)` product of the finished tiles `(a,kb)` and `(kb,b)`. These are independent of each other.

Phase 3 is where nearly all tiles are, and it has *no* dependency inside the tile: each is just
`best = min_k (colTile[i][k] + rowTile[k][j])`, with `BS^3` operations for `4 BS^2` words moved (read C, colT, rowT; write C).

### 9.4 Diagram (nb = 4 tiles per side; kb = 1)

```
        tile col:  0     1     2     3
 tile row 0:      [P3]  [P2]  [P3]  [P3]        P1 = phase 1: diagonal tile (kb,kb), runs alone
 tile row 1:      [P2]  [P1]  [P2]  [P2]        P2 = phase 2: row kb and column kb  (2*(nb-1) tiles)
 tile row 2:      [P3]  [P2]  [P3]  [P3]        P3 = phase 3: everything else      ((nb-1)^2 tiles)
 tile row 3:      [P3]  [P2]  [P3]  [P3]
 Launch order per kb:  phase1<<<1>>>  ->  phase2<<<dim3(nb,2)>>>  ->  phase3<<<nb x nb>>>   (stream order = barrier)

 Phase 3 for tile (a,b):   C(a,b) = min( C(a,b) ,  colT(a,kb) (min,+) rowT(kb,b) )
                           [BSxBS]                  [BSxBS]                [BSxBS]       one thread per element of C
```

### 9.5 Work, span, traffic, and a hand trace

* **Work**: `N^3` (min,+) operations (same as serial). **Span**: `nb = N/BS` rounds, each with 3 dependent phases, and phases 1/2 have long internal chains of `BS` steps. Total `~ nb * (3 + BS-step chains)`. Naive span: `N` kernel launches.
* **Launches**: naive `N`; blocked `3 N / BS`. For `N=512, BS=32`: 512 vs 48.
* **Tile counts per round** for `nb` tiles per side: phase 1 = 1, phase 2 = `2(nb-1)`, phase 3 = `(nb-1)^2`; total `nb^2`. For `nb=8`: 1, 14, 49 of 64; phase 3 is 76.6% of tiles (for `nb = 16`, 87.9%).
* **Global traffic per `(min,+)` operation** in phase 3 (counting a tile as `BS^2` words): `4 BS^2 / BS^3 = 4/BS` words
  per operation; for `BS = 32` that is 0.125, versus about 2 or more words per operation (read own cell, write own cell,
  plus row/col reads that hit cache at best) in the naive kernel. The reuse factor is about `BS`, the same story as tiled matmul.

**Hand trace 1, plain FW (3 vertices):** edges 0->1 (4), 1->2 (1), 0->2 (10). Round `k=0`: nothing enters vertex 0, no change. Round `k=1`:
`d[0][2] = min(10, d[0][1] + d[1][2]) = min(10, 4+1) = 5`. Done: shortest 0->2 is 5.

**Hand trace 2, blocked, 4 vertices, BS = 2 (nb = 2):** directed 4-cycle `0->1->2->3->0`, all weights 1.
Tile (a,b) = rows `2a..2a+1`, columns `2b..2b+1`.
* Round `kb=0` (intermediates 0 and 1).
  Phase 1, tile (0,0): only `d[0][1]=1`; no improvement.
  Phase 2, row tile (0,1): `d[0][2] = d[0][1] + d[1][2] = 2`. Column tile (1,0): `d[3][1] = d[3][0] + d[0][1] = 2`.
  Phase 3, tile (1,1): `d[3][2] = min(colT[3][0]+rowT[0][2], colT[3][1]+rowT[1][2]) = min(1+2, 2+1) = 3`.
* Round `kb=1` (intermediates 2 and 3) finishes everything: the final matrix is `d[i][j] = (j - i) mod 4`
  (for example `d[2][0] = 2` via 2->3->0).

### 9.6 Implementation notes

* `INF = 1<<29` so `INF + INF` fits in a 32-bit int.
* In phases 1 and 2 the inner loop first *reads into a register*, `__syncthreads()`, then writes, then `__syncthreads()` again. This is defensive: with `d[k][k] = 0` row `k` and column `k` of the tile do not change in round `k`, so the race would be benign, but the pattern stays safe if you later modify the update rule. Phase 2 also launches `2*nb` blocks, of which the two with `b == kb` exit immediately.
* Phase 3 needs no barriers in its inner loop (all inputs are finished tiles), and the compiler can unroll it.
* `N` must be a multiple of `BS` (pad otherwise). Tile of 32x32 = 1024 threads per block, the hardware maximum, which can limit occupancy; 16x16 is a legitimate alternative to try.

### 9.7 Pitfalls / when NOT to use

* Only correct if there are **no negative cycles**. Negative edges alone are OK.
* `O(N^3)` work and `O(N^2)` memory: for sparse graphs, running Dijkstra / Bellman-Ford from each source (or a GPU BFS/SSSP) can be better.
* If you need only a few sources, do not compute all pairs.
* Getting the phase order wrong (running phase 3 before phase 2 finishes) gives silently wrong distances; the CPU check catches it.

---

## 10. Image-processing pipelines  (`code/image_pipeline.cu`)

### 10.1 Serial baseline

A pipeline of per-pixel and neighbourhood stages, for example: RGB to grayscale, Gaussian blur, Sobel edge detection, threshold.
Each stage loops over the whole image and writes a full intermediate image.

```
gray = 0.299 R + 0.587 G + 0.114 B
Sobel:  gx = (p02 + 2 p12 + p22) - (p00 + 2 p10 + p20)        gy = (p20 + 2 p21 + p22) - (p00 + 2 p01 + p02)
        edge = sqrt(gx^2 + gy^2)                              (p_rc = gray value at row r, column c of the 3x3 window)
```

### 10.2 Why it does not map directly (efficiently)

Each stage is trivially parallel (one thread per pixel). The cost is **memory traffic between stages**: every intermediate
image is written to and re-read from global memory, and each neighbourhood stage re-fetches overlapping pixels. Everything is memory-bound, so extra
passes are pure waste.

### 10.3 Design insight

> **Fuse stages and keep intermediates on-chip.** The block loads a haloed tile of the *input* once, computes the
> cheap stage (grayscale) into shared memory, and runs the neighbourhood stage (Sobel) straight from shared memory.
> The grayscale image never exists in global memory. Cost: the halo pixels are converted redundantly by neighbouring blocks (cheap).

Also: **separable filters.** A 2D Gaussian (or box) kernel of width `k` factors into a horizontal then a vertical 1D pass: `2k` taps per pixel instead of `k^2`
(5x5: 10 vs 25), at the price of an intermediate image (which you can keep in shared memory).

### 10.4 Diagram

```
 UNFUSED                                                 FUSED  (one launch)
 RGB --[gray_kernel]--> gray (global) --[sobel]--> out    RGB tile with 1-pixel halo ((T+2)^2 pixels)
 3 B/px read, 4 B/px write | 4 B/px read, 4 B/px write            |  each thread converts some pixels  (strided loop,
                                                                  v   covers halo and corners)
                                                           shared float g[T+2][T+2]   <-- gray lives ONLY here
                                                                  |  __syncthreads()
                                                                  v  3x3 Sobel from shared
                                                                out (global)  4 B/px write
```

### 10.5 Work, span, traffic, and a hand trace

* **Work**: per pixel ~5 flops (gray) + ~14 flops (Sobel incl. sqrt). **Span**: `O(1)`: all pixels independent, stage to stage.
* **Ideal global traffic per pixel** (assuming perfect cache reuse in the unfused version):
  unfused `3 (read RGB) + 4 (write gray) + 4 (read gray) + 4 (write out) = 15` bytes.
  Fused (`T=16`): `3 * (18/16)^2 + 4 = 3 * 1.2656 + 4 = 7.8` bytes. Ratio about 1.9x less traffic (an *upper bound* on
  the speed-up of a memory-bound pipeline; real caches blur the unfused figure, so measure).
* **Hand trace, grayscale:** pixel (R,G,B) = (100,200,50): `0.299*100 + 0.587*200 + 0.114*50 = 29.9 + 117.4 + 5.7 = 153.0`.
* **Hand trace, Sobel on a vertical edge:** 3x3 gray window
  ```
  0   0  100
  0   0  100        p00=0 p01=0 p02=100 / p10=0 p12=100 / p20=0 p21=0 p22=100
  0   0  100
  ```
  `gx = (100 + 200 + 100) - (0+0+0) = 400`; `gy = (0 + 0 + 100) - (0 + 0 + 100) = 0`; `edge = 400`.

### 10.6 Implementation notes

* Clamp-to-edge borders (`min(max(x,0),W-1)`).
* The tile loader uses a *strided loop* over `(T+2)^2` slots with `T^2` threads so the halo and corners are all filled without special cases.
* Fused and unfused outputs are compared with the CPU within `1e-2` (float rounding, FMA contraction).

### 10.7 Pitfalls / when NOT to use

* Fusion makes kernels harder to reuse and debug; fuse only memory-bound neighbours in the hot path.
* Large halos (big blur radius) make the redundant work and shared-memory demand grow; switch to separable passes.
* Histogram / equalisation stages are *not* per-pixel independent: use privatised (per-block) histograms in shared memory then merge, to avoid global atomic contention.
* For one-off or small images, copying to the GPU and back can cost more than processing on the CPU. Keep images on the device across the whole pipeline.
* Libraries (NPP, OpenCV CUDA module) already implement the standard filters.

---

## 11. Summary: the same few ideas, again and again

| Algorithm | Serial obstacle | Redesign | Span (parallel steps) | Regime |
|---|---|---|---|---|
| Stencil | none (but redundant loads) | tile + halo in shared memory | 1 per time step | memory-bound |
| FFT | recursion | bottom-up stages, bit-reversal, fuse stages | `log2 N` | memory-bound |
| N-body | all threads re-read all bodies | tile the reused operand (shared) | `N` per thread | compute-bound |
| Monte Carlo | RNG state, sequential sum | counter-based RNG + tree reduction | `O(log block)` | compute-bound |
| LCS / edit distance | left/up dependency chain | anti-diagonal wavefront, rolling buffers | `n + m - 1` | latency/launch-bound |
| Matrix chain | interval dependency | wavefront over chain length | `n - 1` | latency-bound at the tail |
| String matching | sequential automaton | test all alignments; overlap = halo | `O(m)` | divergence-bound |
| Floyd-Warshall | `k` loop is sequential | 3-phase blocked (min,+) | `~3 N/BS` phases | memory -> compute with tiling |
| Image pipeline | inter-stage traffic | kernel fusion, separable filters | 1 | memory-bound |

Recurring design vocabulary: **halo**, **reuse**, **stage**, **wavefront**, **counter-based**, **fusion**.

## 12. How to run the examples

```bash
cd curriculum/39-scientific-and-classic-algorithms/code
nvcc -O2 -std=c++14 -o stencil_halo   stencil_halo.cu     && ./stencil_halo
nvcc -O2 -std=c++14 -o fft            fft.cu              && ./fft
nvcc -O2 -std=c++14 -o nbody          nbody.cu            && ./nbody
nvcc -O2 -std=c++14 -o montecarlo     montecarlo.cu       && ./montecarlo
nvcc -O2 -std=c++14 -o lcs_wavefront  lcs_wavefront.cu    && ./lcs_wavefront
nvcc -O2 -std=c++14 -o matrix_chain   matrix_chain.cu     && ./matrix_chain
nvcc -O2 -std=c++14 -o string_match   string_match.cu     && ./string_match
nvcc -O2 -std=c++14 -o floyd_warshall floyd_warshall.cu   && ./floyd_warshall
nvcc -O2 -std=c++14 -o image_pipeline image_pipeline.cu   && ./image_pipeline
```
Add `-arch=sm_XX` for your GPU if the default target is not right. Every program prints `PASS`/`FAIL` against its CPU reference.
Remember: **these have not been compiled by the author.** Treat any compile error as a typo to fix, and a runtime `FAIL` as something
worth diagnosing with the hand-traced tiny examples in this README (that is what they are for).

## 13. Suggested reading (titles only)

* *GPU Gems 3*, chapter "Fast N-Body Simulation with CUDA".
* *Parallel Random Numbers: As Easy as 1, 2, 3* (Salmon, Moraes, Dror, Shaw).
* *Fast Splittable Pseudorandom Number Generators* (Steele, Lea, Flood).
* *Introduction to Algorithms* (Cormen, Leiserson, Rivest, Stein): FFT, Floyd-Warshall, matrix-chain, string matching, and work/span analysis.
* *Programming Massively Parallel Processors* (Kirk, Hwu): stencils, tiling, and convolution on GPUs.
* NVIDIA documentation for cuFFT, cuRAND, and the CUDA C++ Programming Guide.
