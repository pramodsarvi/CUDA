# Module 29 — Attention and Fused Kernels (softmax to FlashAttention to Flash-Decoding)

> **HONESTY NOTICE.** Everything in `code/` was written without access to a GPU or `nvcc`. **None of it has been compiled or run by the author.** Each lesson gives "expected behaviour" reasoning (what the output *should* be and why) so you can tell a correct run from a broken one. If a file fails to compile, treat that as a bug report and fix it — the logic is meant to be simple enough to debug. Numbers in this document are either exact arithmetic (shown with working) or clearly labelled *illustrative / typical ranges*. There are no measured benchmarks here. Library/API names are only the ones I am confident are real; where unsure I say "check the docs".

## Goal

After this module you can:

1. Write a correct, reasonably fast **softmax**, **RMSNorm/LayerNorm**, **RoPE** and **SwiGLU** kernel and explain why each is *memory-bound*.
2. Derive **online softmax** from scratch and use it as the key trick behind FlashAttention.
3. Explain why naive attention is slow (it is an IO problem, not a FLOP problem) and how **tiling + online softmax** removes the `N x N` matrix.
4. Read the FlashAttention-2 and FlashAttention-3 ideas and say what each changes (work partitioning; asynchrony, warp specialisation, low precision).
5. Explain **decode-time attention** (1 query token), why it is bandwidth-bound, and how **Flash-Decoding / split-KV** restores parallelism.
6. Compute **KV-cache size** for MHA, MQA, GQA and MLA and say how each changes the decode kernel.

## Prerequisites

| Need | Where |
|---|---|
| Launching kernels, thread/block/grid, global memory | repo examples [`../../001-Vector-Addition/`](../../001-Vector-Addition/), [`../../002-Matrix-Addition/`](../../002-Matrix-Addition/), [`../../003-Matrix-Vector-Multiplication/`](../../003-Matrix-Vector-Multiplication/) |
| Shared memory tiling, `__syncthreads` | [`../../005-Tiled-Matrix-Multiply/`](../../005-Tiled-Matrix-Multiply/) and [`../../014-Matrix-Transpose/`](../../014-Matrix-Transpose/) |
| Reductions, warp shuffles | [`../../004-Reduction-Sum/`](../../004-Reduction-Sum/) and [`../../012-Warp-Shuffle/`](../../012-Warp-Shuffle/) |
| Scans / compaction patterns | [`../../016-Stream-Compaction/`](../../016-Stream-Compaction/) |
| Roofline / "memory-bound vs compute-bound" | [`../20-profiling-and-roofline/`](../20-profiling-and-roofline/); recap in Lesson 1 below |
| Matrix multiplication as a GEMM | [`../23-gemm-ladder/`](../23-gemm-ladder/) / [`../24-tensor-cores/`](../24-tensor-cores/) — we treat GEMM as a black box that runs near peak |

You do **not** need tensor-core (WMMA/MMA) knowledge to follow the lessons, but Lesson 8 explains why real FlashAttention needs it.

**Time estimate:** about 18-25 hours: ~1 h reading per lesson plus ~1-2 h per code file/exercise. Lessons 1-5 (the "easy" kernels) are roughly a weekend; Lessons 6-9 are the real meat.

## Lesson list

1. Why transformer kernels are memory-bound (the cost model)
2. Softmax: 3-pass, safe, and online
3. LayerNorm and RMSNorm
4. Rotary embeddings (RoPE)
5. Fused MLP: SwiGLU and epilogue fusion
6. Naive attention and why it is an IO problem
7. FlashAttention: tiling + online softmax
8. FlashAttention-2 and -3: what changed and why
9. Decode attention and Flash-Decoding (split-KV)
10. MQA, GQA, MLA: shrinking the KV cache

Files: `code/01_softmax.cu`, `02_rmsnorm.cu`, `03_rope_swiglu.cu`, `04_attention_naive.cu`, `05_flash_attention_fwd.cu`, `06_flash_decode.cu`, `07_online_softmax_and_kv.py`. Also `exercises.md`, `cheatsheet.md`.

**Suggested order:** run `07_*.py` first (pure NumPy, no GPU) so the maths is solid before you debug CUDA.

---

## Lesson 1 — Why transformer kernels are memory-bound

### Intuition
A GPU has two budgets: **arithmetic** (FLOPs per second) and **data movement** (bytes per second from HBM, the big off-chip memory, a.k.a. global memory/DRAM). A kernel is *memory-bound* if its runtime is set by bytes moved, *compute-bound* if set by FLOPs. The ratio **arithmetic intensity = FLOPs / bytes** decides which. Almost everything in a transformer *except the big matmuls* does a handful of FLOPs per element it touches, so it is memory-bound. For those kernels the only way to get faster is to **move fewer bytes** — which means **fusing** operations so intermediates never visit HBM.

### Diagram
```
   Roofline (conceptual, not to scale)
 FLOP/s
   ^                    _______________  <- peak compute (tensor cores)
   |                  /
   |                /      compute-bound: GEMM, prefill attention (big tiles)
   |              /
   |            /   <- slope = memory bandwidth (bytes/s)
   |          /
   |   memory-bound: softmax, norms, RoPE, SwiGLU, decode attention
   +--------------------------------------------> FLOPs / byte
        ~1            ~10          ridge point (tens to a few hundred FLOP/B depending on GPU/precision)
```

### Cost model with worked numbers
**Elementwise-ish kernel**, e.g. RMSNorm on fp16 `x` of `T` tokens x `H` hidden: reads `2TH` bytes, writes `2TH` bytes, does ~3-5 FLOPs per element. Intensity ≈ 4 FLOPs / 4 bytes ≈ 1 FLOP/B. Ridge points for modern data-centre GPUs are in the tens to hundreds of FLOP/B (check the spec sheet: ridge = peak FLOP/s ÷ peak B/s), so this sits far left: **runtime ≈ bytes / bandwidth**.

Worked example (exact arithmetic): `T = 4096`, `H = 4096`, fp16. `x` is `4096*4096*2 = 33,554,432 B = 33.5 MB`. Ideal RMSNorm moves 2 x 33.5 = 67.1 MB. If your GPU had 1 TB/s (illustrative), the floor is 67.1 µs. An *unfused* version (square → mean → rsqrt → multiply → multiply by weight, as separate PyTorch ops) can easily do 5+ reads and 5+ writes → ~335 MB → 5x slower. Fusion is the entire optimisation.

**Rule:** for a memory-bound kernel, compute `bytes_ideal / bandwidth` and compare with measured time. Within ~70-90% of bandwidth is "done".

### What the hardware does
Each SM issues 32-thread warps; a global load of 32 consecutive floats is served as a few 32-byte *sectors* (coalesced). Strided accesses waste sectors. Memory-bound kernels live or die on **coalescing** and **having enough bytes in flight** (enough warps, or vectorised 16-byte loads such as `float4`).

### Code
No file; use the printed "Ideal traffic" lines in `02_rmsnorm.cu` to practise the formula.

---

## Lesson 2 — Softmax: 3-pass, safe, online

### Intuition
`softmax(x)_i = exp(x_i) / sum_j exp(x_j)`. Computed literally, `exp` overflows in fp16/fp32 for large `x` (exp(89) overflows float32; fp16 overflows near exp(11)). **Safe softmax** subtracts the row max `m`: `exp(x_i - m)`; the result is mathematically identical but stable. The cost: you need `m` *before* you can sum — three passes over the row (max, sum, write).

**Online softmax** (paper: *Online normalizer calculation for softmax*, Milakov & Gimelshein) keeps a running pair `(m, d)` while streaming; whenever the max grows, you **rescale** the old sum by `exp(m_old - m_new)`. One pass gives both `m` and `d`. This identical trick is the engine of FlashAttention.

### Diagram — the merge rule
```
 chunk A: (m_A, d_A)      chunk B: (m_B, d_B)       d_X = sum over chunk of exp(x - m_X)

 merged:  m = max(m_A, m_B)
          d = d_A * exp(m_A - m)  +  d_B * exp(m_B - m)
          ^^^^^^^^^^^^^^^^^^^^^^^^   re-express both sums relative to the NEW max

 This operation is ASSOCIATIVE and COMMUTATIVE -> usable in a warp-shuffle tree,
 across blocks, across KV splits (Lesson 9), across tiles (Lesson 7).
```

### Cost model
Per row of `C` fp32 elements (4 B each):

| Version | Global reads | Writes | Traffic |
|---|---|---|---|
| naive 3-pass (max, sum, write) | 3 (row re-read each pass, unless cached) | 1 | up to `4C*4 B` (L1/L2 may absorb re-reads for short rows) |
| online 2-pass (merge, write) | 2 | 1 | `3C*4 B` |
| row held in registers/smem (short rows) | 1 | 1 | `2C*4 B` — the floor |

Worked numbers: 4096 rows x 1000 cols fp32 = 16.4 MB per tensor. Floor = 32.8 MB; 3-pass with no cache help = 65.5 MB; so up to ~2x gap — but for `C=1000` a row is 4 KB and re-reads hit L1/L2, so the *measured* gap on real hardware is usually smaller. Don't assume — measure (exercise 2).

### What the hardware does
`__shfl_xor_sync` exchanges registers between lanes in a warp without shared memory; five butterfly steps (offsets 16,8,4,2,1) merge 32 lanes' `(m,d)`. `expf` compiles to a few instructions on the SFU (special function unit); `__expf` is faster but less precise.

### Pitfall
`-inf - (-inf) = NaN`. The code guards the case where a state is still `(-inf, 0)`. Fully-masked rows in attention hit exactly this.

### Code
`code/01_softmax.cu` (block-per-row 3-pass vs warp-per-row online), `code/07_online_softmax_and_kv.py` (`online_softmax`).
**Expected:** both kernels' "max abs err" ≈ 1e-7–1e-6. Row sums of the output ≈ 1. Warp-per-row version is expected to win for rows of a few hundred to a few thousand elements; for very long rows (tens of thousands) block-per-row is typically better because one warp has too little parallelism — try it.

---

## Lesson 3 — LayerNorm and RMSNorm

### Intuition
Both normalise each token's hidden vector so its scale is controlled.
- **LayerNorm:** `y = (x - mean) / sqrt(var + eps) * w + b` (two statistics).
- **RMSNorm** (paper: *Root Mean Square Layer Normalization*): `y = x / sqrt(mean(x^2) + eps) * w` — no mean subtraction, no bias; one statistic, cheaper, and the standard in Llama-family models.

It is a **row reduction** followed by an elementwise pass: exactly the shape of softmax.

### Diagram
```
 token t:  x[0..H-1] ----> each thread sums x^2 over its strided elements
                              |
                  warp shuffle tree (5 steps)  -> 1 value per warp
                              |
                  smem: warp partials -> warp 0 reduces -> broadcast via smem
                              |
              inv = rsqrt(sum/H + eps)
                              |
        y[i] = x[i] * inv * w[i]          (second read of x: hits L1/L2 if row fits)
```

### Cost model
Ideal traffic = read `x` + write `y` (+ tiny `w`). For `rows=2048, H=4096` fp32: `2048*4096*4 = 33.6 MB` each way → 67.1 MB (printed by the program). Every extra kernel (separate residual add, separate cast) adds ~another 67 MB. **Fuse the residual add into the norm** ("add + RMSNorm") — the main real-world win: it saves one full read and one full write of the hidden state per layer.

Numerics: use a **two-pass variance** (`sum((x-mean)^2)`) rather than `E[x^2] - E[x]^2`, which can go negative through cancellation. Accumulate in fp32 even if data is fp16/bf16. (Welford's algorithm is the single-pass alternative.)

### What the hardware does
One block per row means a block-wide reduction: warp shuffles first (cheap, register-only), then one smem round. `blockDim` should be a multiple of 32; for `H=4096` fp32, 256 threads x 16 elements each — or use `float4` loads (vectorised, 16 B/thread) to get more bytes in flight (exercise 3).

### Code
`code/02_rmsnorm.cu` — both kernels plus CPU double-precision reference. **Expected:** errors ~1e-6.

---

## Lesson 4 — Rotary embeddings (RoPE)

### Intuition
Attention needs position information. RoPE (paper: *RoFormer: Enhanced Transformer with Rotary Position Embedding*) **rotates** each pair of Q/K channels by an angle proportional to the token position. Because the dot product of two rotated vectors depends only on the *difference* of the rotation angles, `q_m · k_n` depends on relative position `m - n`. It is applied to Q and K (not V), after the projections, before attention.

### Diagram
```
 head vector of size D, split in two halves (rotate-half layout):
   [ a_0 a_1 ... a_{D/2-1} | b_0 b_1 ... b_{D/2-1} ]
      pair i = (a_i , b_i)  rotated by angle  theta_i = pos * base^(-2i/D)

   a_i' = a_i cos(theta) - b_i sin(theta)
   b_i' = b_i cos(theta) + a_i sin(theta)

 low i  -> big freq (fast rotation, local detail)
 high i -> tiny freq (slow rotation, long range)

 Interleaved layout instead pairs (x_{2i}, x_{2i+1}).  SAME maths, DIFFERENT memory layout.
 A model trained with one layout silently breaks with the other.
```

### Cost model
Per element: ~1 sincos + 4 FLOPs → trivially memory-bound: read `2` floats, write `2` floats per pair. Worked: 64 tokens x 8 heads x 128 dim fp32 = 262,144 B in, same out. The real saving is **fusing RoPE into the QKV-projection epilogue or into the attention kernel's Q/K load**, so Q/K are not re-read and re-written (a full extra round trip over the Q and K tensors). Precomputing a cos/sin table `[max_pos][D/2]` replaces `powf/cosf/sinf` with two loads; the example computes on the fly for clarity.

Precision caution: `pos * freq` for large positions loses angle precision in fp16; compute angles in fp32.

### Code
`code/03_rope_swiglu.cu`. **Expected:** error roughly 1e-5 or below (float `cosf`/`powf` with angles up to ~500 rad lose a few 1e-5 of absolute angle accuracy; the CPU reference uses double) and the printed norm-preservation check ≈ 1e-6 (a rotation does not change vector length — a great built-in sanity test).

---

## Lesson 5 — Fused MLP: SwiGLU and epilogue fusion

### Intuition
The transformer MLP of Llama-style models is `down( silu(gate(x)) * up(x) )` (paper: *GLU Variants Improve Transformer*). Three GEMMs plus an elementwise combine. Mathematically: with `x: [T, H]`, `W_gate, W_up: [H, I]`, `W_down: [I, H]`.

### Diagram — fusion levels
```
 Unfused (4+ kernels, intermediates in HBM)
   x --GEMM--> gate [T,I] -> HBM
   x --GEMM--> up   [T,I] -> HBM
   gate --silu--> g' [T,I] -> HBM
   g' * up --------> h [T,I] -> HBM
   h --GEMM--> y

 Level 1: concatenate W_gate|W_up -> ONE GEMM producing [T,2I]; then ONE swiglu kernel (code/03)
 Level 2: swiglu in the GEMM EPILOGUE (apply the function to accumulators before storing) -> h only written once
          (this is what CUTLASS epilogues / cuBLASLt epilogue options aim at; check docs for exact options)
 Level 3: interleave gate/up columns so each tile owns matching pairs -> epilogue can combine in registers
```

### Cost model
`T=4096, I=11008` (a common Llama-7B-like size), fp16. One `[T,I]` tensor = `4096*11008*2 = 90.2 MB`. Unfused elementwise part touches gate, up (read), silu write, mul read/write... roughly 6-7 tensor-sizes ≈ 600 MB of traffic; fused swiglu kernel: read 2, write 1 = 3 x 90.2 = 271 MB; epilogue fusion: the intermediate gate/up never leave the SM, only `h` is written: 90.2 MB. The GEMMs themselves: `2*T*H*I` FLOPs each = `2*4096*4096*11008 ≈ 3.7e11` (exact: 369.1 GFLOP) — compute-bound, handled by cuBLAS/CUTLASS; **your job is to not add memory-bound kernels around them**.

### What the hardware does
Accumulators of a tensor-core GEMM live in registers when the main loop ends. An epilogue applies bias/activation there, so the extra cost is a few instructions, not an HBM round trip.

### Code
`swiglu` in `code/03_rope_swiglu.cu` (Level 1). Level 2 requires CUTLASS/cuBLASLt — see the exercise stretch task, and check their docs for the current epilogue API; I won't quote signatures I'm unsure of.

---

## Lesson 6 — Naive attention and why it is an IO problem

### Intuition
For one head: `O = softmax(Q K^T / sqrt(d)) V`, with `Q,K,V: [N, d]`. Naively: compute the score matrix `S = Q K^T` (`N x N`), softmax each row, multiply by `V`. Three kernels, and `S` (then `P`) is written to and read from HBM several times. `S` grows with **N^2**; `d` is only 64-128.

### Diagram
```
 HBM:   Q,K,V  [N x d]                       Naive pipeline
        |                      +-------+     +-------+      +-------+
        v                      |       |     |       |      |       |
   kernel 1: S = QK^T --write--> S [NxN] --read--> softmax --write--> P [NxN] --read--> kernel 3: O = PV
                               (N^2 elements, written, read, written, read = ~4 N^2 moves)
```

### Cost model with worked numbers
- FLOPs (per head, forward): `QK^T`: `2 N^2 d`; `PV`: `2 N^2 d`; total **`4 N^2 d`** (softmax's `~5 N^2` is lower order for d≥64 but not free: `exp` is on the slow SFU).
- Memory for S: `N=4096`, fp16: `4096^2 * 2 = 33,554,432 B ≈ 33.6 MB` per head per sequence. 32 heads x batch 8 → `33.6e6*256 = 8.6 GB` for one layer's S. N=16384 multiplies by 16.
- Traffic: S written once, read by softmax, P written, read by PV → ≈ `4 N^2` elements ≈ 134 MB per head at N=4096 fp16, versus Q,K,V,O traffic `4*N*d*2 B = 4*4096*128*2 ≈ 4.2 MB`. Naive attention moves ~**30x** more bytes than the inputs/outputs require. FLOPs: `4*4096^2*128 ≈ 8.6 GFLOP` per head. Intensity of the whole thing = 8.6e9 / 134e6 ≈ 64 FLOP/B — but the *softmax in the middle* is ~1 FLOP/B and tends to dominate time.

### What the hardware does
`S` far exceeds L2 (tens of MB), so every stage streams through HBM. The SMs idle while waiting for bytes.

### Code
`code/04_attention_naive.cu`. **Expected:** error ~1e-6 vs CPU; prints S size (4 MB at N=1024 fp32 — grows 16x when N quadruples). Use it as the correctness oracle for Lesson 7.

---

## Lesson 7 — FlashAttention: tiling + online softmax

### Intuition
Paper: *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness* (Dao et al.). Key claim: attention is **exact**, same results, but by tiling, `S` and `P` live only in **SRAM (shared memory / registers)** and never in HBM. Obstacle: softmax needs the whole row. Fix: **online softmax** — process K/V in tiles; for each query row maintain running `m` (max), `l` (denominator), and `o` (unnormalised output). When a new tile raises the max, rescale `l` and `o` by `exp(m_old - m_new)`. Divide by `l` once at the end.

### Diagram
```
            K^T tiles (j = 0..)         for one block of query rows Q_i (kept on chip):
          +----+----+----+----+
  Q_i --> | S_i0| S_i1| S_i2| ...   for each K/V tile j:
 (resident)|    |    |    |            S = Q_i K_j^T * scale            (on chip)
          +----+----+----+----+        m_new = max(m, rowmax(S))
                                       corr  = exp(m - m_new)
   V tiles stream through too:         P = exp(S - m_new)
                                       l = l*corr + rowsum(P)
                                       o = o*corr + P V_j
   end:  O_i = o / l       ( + save logsumexp = m + log l for backward )

   HBM traffic: read Q once, read K,V once per Q block, write O once.  No N x N anywhere.
```

### The maths in four lines
Let `s_j` be the scores of a row. After tiles up to `t`: `m_t = max(m_{t-1}, max tile)`, `l_t = l_{t-1} e^{m_{t-1}-m_t} + sum e^{s-m_t}`, `o_t = o_{t-1} e^{m_{t-1}-m_t} + sum_j e^{s_j-m_t} v_j`. At the end `o_T / l_T = sum_j softmax(s)_j v_j`. Proof sketch: multiplying by `e^{m_{t-1}-m_t}` re-expresses every earlier term relative to the new max, so every term is always `e^{s_j - m_current}`. Run `07_*.py` to see this agree with the reference to ~1e-12.

### Cost model
- FLOPs: unchanged, `4 N^2 d` (and exact; the extra `exp(m-m_new)` rescales are `O(N d)` per tile, minor).
- HBM traffic: with query-tile size `B_r` and on-chip memory `M`, the paper shows `O(N^2 d^2 / M)` HBM accesses versus `O(N d + N^2)` for standard attention. Intuition: each Q block streams all K,V once; number of Q blocks = `N / B_r`; bigger on-chip tile → fewer passes.
- Worked: N=4096, d=128, fp16, Br=128 → 32 Q blocks; each reads K and V (2 x 1 MB) → 64 MB total plus Q and O (1 MB each) = ~66 MB vs ~134 MB+ naive at the same N — and with larger Br or L2 reuse of K/V across concurrently-running blocks the real figure is lower. (Illustrative arithmetic; not a measurement.)
- Memory footprint: `O(N)` instead of `O(N^2)` → lets you run N = 32k+ at all.
- **Causal masking** (query `i` sees keys `j<=i`): skip tiles entirely above the diagonal → ~2x fewer FLOPs. The example does this via `kv_end`.

### What the hardware does
Per K/V tile: load tile into smem (cooperatively, coalesced), `__syncthreads`, compute, sync again before overwriting. In the real kernel both matmuls (`QK^T`, `PV`) are **tensor-core MMA** instructions; the softmax between them runs on the CUDA cores/SFU — this "softmax in the middle" becomes the bottleneck as tensor cores get faster (see Lesson 8).

### Code
`code/05_flash_attention_fwd.cu`: **teaching version**, one thread per query row, `q[64]` and `o[64]` in registers, K/V tiles in smem. Deliberately *not* tensor-core and not tuned: its purpose is the algorithm. Expected error ~1e-6 vs CPU, includes `N=1000` (not a multiple of tile sizes) and causal masking to exercise edge cases. Do not expect it to beat a good naive version by a lot — in particular, 64 registers each for `q` and `o` plus the `s[BC]` array may spill to local memory (check `nvcc --resource-usage`); that is exercise 6.

---

## Lesson 8 — FlashAttention-2 and FlashAttention-3

### FlashAttention-2 (paper: *FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning*)
Same algorithm; better GPU mapping:
1. **Fewer non-matmul FLOPs.** Tensor cores are far faster than CUDA cores at their respective peaks, so every `exp`, rescale and divide matters. FA2 delays normalisation: keep `o` *unnormalised*, divide by `l` only once at the end, rather than rescaling by `l_new/l_old` each tile.
2. **Parallelise over the sequence dimension.** FA1 launched one block per (batch, head); with long sequence and small batch that leaves SMs idle. FA2 also splits query rows across blocks: grid ≈ (q-blocks, batch*heads). (Forward-pass analogue of why Flash-Decoding exists, Lesson 9.)
3. **Swap loops**: outer loop over Q blocks (each block keeps its Q, running stats and O on chip), inner loop over K/V.
4. **Better work partitioning inside a block:** split **Q across warps** (each warp owns rows and computes its own softmax) instead of splitting K across warps, which forced inter-warp smem reductions for the row max/sum.

### FlashAttention-3 (paper: *FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision*) — targets Hopper (H100-class)
1. **Warp specialisation:** *producer* warps issue asynchronous loads with the **TMA** (Tensor Memory Accelerator, a hardware copy engine) while *consumer* warpgroups compute — loads hide behind math.
2. **Asynchronous matmul** via Hopper's `wgmma` instructions (warpgroup-level MMA, results arrive asynchronously) so softmax of one tile can overlap the GEMM of another: **ping-pong scheduling** between two warpgroups and **intra-warpgroup pipelining** of GEMM and softmax.
3. **FP8** support with techniques to keep accuracy (the paper describes block quantisation and incoherent processing — read it for details).

### Diagram
```
 FA1/FA2 (conceptual, per SM):   [load][GEMM1][softmax][GEMM2][load][GEMM1]...   serial; tensor cores idle during softmax
 FA3   (conceptual):  warpgroup A: [GEMM1][softmax ][GEMM1]...
                      warpgroup B:       [GEMM1][softmax]...      (ping-pong: A's softmax overlaps B's GEMM)
                      producer warp:  TMA loads running ahead the whole time
```

### Cost model: why softmax matters
Illustrative ratio (check your GPU's spec sheet): an H100-class GPU has orders of magnitude more tensor-core FLOP/s than special-function (`exp`) throughput. Per score element you do 4d FLOPs of matmul (`2d` in each GEMM) but 1 `exp`. At d=128 that is 512 matmul FLOPs per exp; if tensor-core throughput is >100x the SFU throughput per SM, the `exp` consumes a *comparable* time to the matmuls despite being "one op" — hence FA3's overlap and FA2's reduction of non-matmul work. I don't quote exact throughput numbers because I'm not sure of them; look up the CUDA Programming Guide throughput table.

### What the hardware does (callout)
Tensor cores (`mma.sync` on Ampere; `wgmma` on Hopper) multiply small fixed tiles (e.g. 16x8x16) with data held in registers/smem. A correct high-performance FA kernel therefore thinks in *fragments*: which thread owns which element of the S tile, so rowmax/rowsum need only intra-warp shuffles. Writing this by hand is hard — in practice use **CUTLASS/CuTe** (the FA2/FA3 implementations are built on it), **cuDNN** SDPA, or **Triton** to get there. This is outside the code in this module; exercise 9 is a stretch pointing you there.

---

## Lesson 9 — Decode attention and Flash-Decoding

### Intuition
Inference has two phases:
- **Prefill:** process the whole prompt (`N` tokens) at once → big matmuls → compute-bound; FlashAttention (Lesson 7) is the kernel.
- **Decode:** generate **one token at a time**. The query is a single vector per head (`1 x d`); it attends to the **KV cache** of all `L` previous tokens (`L x d` each for K and V). This is a matrix-*vector* product: tiny FLOPs, huge memory read.

### Diagram
```
 PREFILL  Q [N x d]  x  K^T [d x N]   -> big square tiles, tensor cores busy
 DECODE   q [1 x d]  x  K^T [d x L]   -> every K element used for ONE multiply-add; reads whole cache per token

 Parallelism problem:  grid = batch * heads blocks.   e.g. batch 1, 32 heads -> 32 blocks on a GPU with ~100+ SMs
                                                                              (most SMs idle!)
 Flash-Decoding:  also split the L dimension:
    block (h, s) handles keys [s*CH, (s+1)*CH)  -> writes partial (m_s, l_s, o_s)
    merge kernel:  M = max m_s;  L = sum l_s e^{m_s-M};  o = sum o_s e^{m_s-M};  out = o / L
```

### Cost model with worked numbers
Per (head, token): reads `K` and `V`: `2 * L * d * bytes`; FLOPs `4 L d`. Intensity = `4Ld / (2Ld * 2 B)` (fp16) = **1 FLOP/B** — deep in memory-bound territory, so *decode attention time ≈ KV bytes / bandwidth*. With GQA group size `g` (g query heads sharing one KV head), reading K/V once serves `g` queries → **g FLOP/B**, which is why GQA both shrinks the cache and speeds decode.

Worked: Llama-7B-like (32 layers, 32 KV heads, d=128, fp16), context L = 4096: KV read per generated token = `2 * 32 layers * 32 heads * 4096 * 128 * 2 B = 2,147,483,648 B = 2.15 GB` (exactly 2 GiB). At an illustrative 1 TB/s that is ≥ 2.1 ms per token **just for the KV cache** — before weights. This is why long-context serving is bandwidth-limited and why KV compression matters.

Split count: choose `splits ≈ target_blocks / (batch*heads)` so total blocks ≈ a few waves of SMs, with chunks long enough (e.g. ≥ 128-512 keys) to amortise the merge. The merge reads `splits * (d+2)` floats per head — negligible.

### What the hardware does
Phase 1 is bandwidth-bound: you want vectorised, coalesced loads of K and V (16 B/thread) and plenty of independent loads in flight. The teaching code reads K "one key per thread" (uncoalesced across the warp: stride = D floats); the first thing to fix for speed is to assign a *warp per key* or use a transposed K layout (exercise 7). Production kernels are paged (below).

### Related: PagedAttention / continuous batching (conceptual, brief)
Serving engines (vLLM-style) store the KV cache in fixed-size **pages/blocks** addressed through a block table instead of one contiguous buffer per sequence, avoiding fragmentation. The kernel then does `K_ptr = block_table[seq][j / block_size]` indirection. Paper: *Efficient Memory Management for Large Language Model Serving with PagedAttention*. The online-softmax merging logic is unchanged.

### Code
`code/06_flash_decode.cu` (GQA + split-KV, `Hq=8, Hkv=2, L=3000` → 12 splits → 96 blocks vs 8). **Expected:** error ~1e-6. Try changing `L` to 100 (1 split), 256 (exact chunk boundary), 257 (second chunk has 1 key).

---

## Lesson 10 — MQA, GQA, MLA: shrinking the KV cache

### Intuition
Decode speed and batch size are limited by KV-cache bytes. Architectural fixes reduce the number of distinct K/V heads:
- **MHA** (multi-head): `Hkv = Hq`. Baseline.
- **MQA** (paper: *Fast Transformer Decoding: One Write-Head is All You Need*): `Hkv = 1`; all query heads share one K/V.
- **GQA** (paper: *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints*): `1 < Hkv < Hq`; query heads grouped; typical quality/size compromise.
- **MLA** (multi-head latent attention; introduced in the *DeepSeek-V2* paper): cache a **low-rank latent** per token (plus a small decoupled RoPE key part) and reconstruct per-head K/V from it. Cache width per token per layer is around `kv_lora_rank + rope_dim` — I recall 512 + 64 = 576 for DeepSeek-V2/V3, but **check the paper/config** rather than trusting me.

### Diagram
```
 query heads:   q0 q1 q2 q3 q4 q5 q6 q7
 MHA:           k0 k1 k2 k3 k4 k5 k6 k7      cache = 8 units
 GQA (Hkv=2):   [k0 ---- k0][k1 ---- k1]  (q0..q3 -> kv0, q4..q7 -> kv1)   cache = 2 units
 MQA (Hkv=1):   all q -> k0                                                cache = 1 unit
 MLA:           cache one latent c (compressed) ; K,V = up-projection(c)   cache = ~ latent width
```

### Cost model with worked numbers
KV bytes per token = `2 (K and V) * layers * Hkv * d * bytes`. Layers=32, d=128, fp16:

| Variant | Hkv | bytes/token | per 4096-token sequence |
|---|---|---|---|
| MHA | 32 | 2*32*32*128*2 = 524,288 B (0.5 MiB) | 2.0 GiB |
| GQA-8 | 8 | 131,072 B (128 KiB) | 0.5 GiB |
| MQA | 1 | 16,384 B (16 KiB) | 64 MiB |
| MLA (576 latent, shared K/V, 32 layers) | — | 32*576*2 = 36,864 B (36 KiB) | 144 MiB |

(`07_*.py` prints these. The MLA row uses the recalled width above — verify.) Serving capacity: on a GPU with e.g. 40 GB left after weights, MHA at 4k context fits ~20 sequences; GQA-8 ~80 (40 GB / 0.5 GiB, ignoring overheads).

### Kernel implications
- **GQA decode:** assign one block (or CTA tile) per **KV head** and process all `g` query heads of its group together: K/V are read once and reused `g` times from registers/smem. In effect the `1 x d` times `d x L` mat-vec becomes a `g x d` times `d x L` small matmul — which can even use tensor cores (pad `g` up to the MMA tile; e.g. g=4 or 8). The teaching code instead launches one block per query head (simple, reads K/V `g` times, hoping L2 absorbs re-reads) — exercise 8 asks you to fix that.
- **MQA:** the extreme case: one KV head.
- **MLA:** two ways to compute: (a) *decompress* latent to full K/V then run normal attention (simple, loses the bandwidth win), or (b) **absorb** the up-projections into the query/output projections so attention runs directly in latent space — K and V are then *the same cached latent*, which makes decode attention read the cache once for both. Real implementations (e.g. in FlashMLA-style kernels) do (b); implementing it is beyond this module — read the paper.

### Code
Formulas in `07_online_softmax_and_kv.py`; GQA indexing in `06_flash_decode.cu` (`kvh = h / (Hq / Hkv)`).

---

## Library cross-reference (check docs for exact APIs)
- **cuDNN** has a fused scaled-dot-product-attention (flash-style) path; **PyTorch** exposes `torch.nn.functional.scaled_dot_product_attention`, which can dispatch to FlashAttention/memory-efficient/cuDNN backends depending on version and hardware.
- **CUTLASS / CuTe** — templates for GEMM and fused epilogues; FA2/3 are built on them.
- **Triton** — Python-level kernel language, good for writing fused norm/softmax/attention quickly.
- **FlashAttention** and **FlashInfer**, **vLLM**, **TensorRT-LLM** are repos/projects with production attention kernels worth *reading* once you finish the module (search the exact project names).

## How to verify your work (since I could not)
1. Run `07_*.py` — must print three OKs.
2. Build each `.cu` (`-arch=native` needs a recent CUDA toolkit, 11.6+ I believe; otherwise use e.g. `-arch=sm_80` for your GPU); every program prints its max error versus a CPU double-precision reference. Anything over ~1e-4 for float32 is a bug.
3. `compute-sanitizer ./prog` (memcheck) after any edit; `nsys`/`ncu` (Nsight Systems/Compute) to see achieved bandwidth.
4. Compare: relative ordering of timings should follow the traffic model; if not, you've found something interesting — profile it.

## Where next
Next modules should cover tensor-core GEMM (to make Lesson 7 fast), quantisation (FP8/INT8 KV cache), and the serving stack (continuous batching, speculative decoding).
