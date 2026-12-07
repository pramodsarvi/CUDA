# Module 34 - Capstones and Career Path

> **Honesty notice.** Nothing in this module was compiled or run in the environment where it was written. Every file in `code/` is **untested here**. Each file has a header giving the build/run command and the *expected behaviour reasoning* (what should print and why). If something fails to build, treat it as a bug report to fix, not as a mystery. All performance figures are **formulas or clearly labelled illustrative ranges**, never measured results. API names used are ones I am confident exist; where unsure I say "check the docs".

## Goal

Turn everything you learned into **four portfolio-grade projects**, learn how they are **judged** (rubrics), **rehearse the questions interviewers ask**, and follow a **12-24 week study schedule** that takes you from "finished examples 001-017" to "intermediate in kernel optimisation and LLM inference".

By the end you should be able to:

1. Build a small LLM inference engine skeleton (prefill/decode, KV cache, paged allocator, continuous batching).
2. Write a GEMM kernel and report honestly "my kernel reaches X% of cuBLAS on this GPU for this shape".
3. Write a fused attention (decode) kernel using online softmax.
4. Write a quantized (int4 weight-only) decode kernel and reason about why it is faster.
5. Explain all of it in an interview using the roofline model and profiler evidence.

## Prerequisites (repo examples)

| Need | Where in this repo |
|---|---|
| Kernel launch, threads/blocks/grid, `cudaMalloc`, `cudaMemcpy` | `001-Vector-Addition`, `002-Matrix-Addition`, `003-Matrix-Vector-Multiplication` |
| Shared-memory tiling | `005-Tiled-Matrix-Multiply` |
| Timing with events, streams | `006-Timing-With-Events`, `007-Streams` |
| Reductions, scan, warp shuffles | `004-Reduction-Sum`, `009-Prefix-Scan`, `012-Warp-Shuffle` |
| Transpose + bank conflicts | `014-Matrix-Transpose` |
| Sorting / sync patterns | `015-Bitonic-Sort` |
| Stream compaction (scan use) | `016-Stream-Compaction` |
| Stencil-like / grid kernels | `017-Game-of-Life` |

Folder names above come from the repo listing; I have not re-read every example's contents, so consult `/Users/pramod/restricted/CUDA/ROADMAP.md` for details. Also assumed: the other curriculum modules in `/Users/pramod/restricted/CUDA/curriculum/` (20 profiling-and-roofline, 23 gemm-ladder, 24 tensor-cores, 25 cublas-and-cublaslt, 26 cutlass-and-cute, 29 attention-and-fused-kernels, 31 quantization, 32 inference-engines-and-serving). This module is the **last** one: it assumes you have at least skimmed them.

## Time estimate

| Track | Weeks | Hours/week | Total hours |
|---|---|---|---|
| Fast (full-time-ish) | 12 | 15-20 | ~180-240 |
| Standard (evenings/weekends) | 18 | 8-10 | ~150-180 |
| Relaxed | 24 | 5-7 | ~120-170 |

These are planning estimates, not measurements.

## Lesson list

1. How capstones work: the one rule (measure, then explain)
2. Capstone A - Mini inference engine
3. Capstone B - Your own GEMM vs cuBLAS
4. Capstone C - Fused attention kernel
5. Capstone D - Quantized decode kernel
6. Assessment rubrics
7. Interview questions with answers
8. Reading list (by title only)
9. Study schedule: 12, 18 and 24 week plans
10. Career paths and portfolio advice

---

## Lesson 1 - How capstones work: measure, then explain

**Intuition.** A capstone is not "make it work". Lots of code works. A capstone is: *state a hypothesis, change one thing, measure, explain the number with hardware reasoning*. Interviewers hire for the explanation, not the kernel.

**Diagram - the loop you run on every project**

```
        +-----------+     +-----------+     +-----------+
        | 1. BASELINE| --> | 2. PREDICT| --> | 3. CHANGE |
        | correct +  |     | roofline: |     | ONE thing |
        | timed      |     | what SHOULD|    +-----------+
        +-----------+     | it hit?   |           |
              ^           +-----------+           v
              |                              +-----------+
        +-----------+     +-----------+     | 4. MEASURE|
        | 6. WRITE  | <-- | 5. EXPLAIN| <-- | profiler  |
        | it down   |     | gap vs    |     | + timers  |
        +-----------+     | prediction|     +-----------+
                          +-----------+
```

**Cost model: the roofline.** Two limits cap any kernel:

```
time >= max( FLOPs / peak_FLOPs ,  bytes_moved / peak_bandwidth )
```

*Arithmetic intensity* (AI) = FLOPs per byte moved. The "ridge point" = peak_FLOPs / peak_bandwidth. Below the ridge the kernel is **memory-bound**; above it, **compute-bound**.

Worked example with *made-up round numbers* (substitute your GPU's spec sheet): peak 20 TFLOP/s fp32, 1 TB/s bandwidth -> ridge = 20 FLOP/byte.

| Kernel | FLOPs | Bytes | AI | Verdict |
|---|---|---|---|---|
| Vector add, n floats | n | 12n | 0.083 | memory-bound (far below 20) |
| GEMV fp16, W is NxK | 2NK | 2NK (weights dominate) | ~1 | memory-bound |
| GEMM 4096^3 fp32 | 2*4096^3 = 1.37e11 | 3*4096^2*4 = 2.0e8 (ideal) | ~680 | compute-bound |

**What the hardware does.** A GPU keeps thousands of threads in flight so that while some wait ~hundreds of cycles for HBM, others compute. When a kernel is memory-bound, adding more math is free; reducing bytes is the only lever. That single fact explains quantization, kernel fusion and KV-cache layout.

**Code.** The measurement scaffolding is in `code/capstone_b_gemm_vs_cublas.cu` (`time_ms` helper with `cudaEvent`, warm-up runs, averaged iterations). Always: warm up, time many iterations, check `cudaGetLastError()`, verify correctness against a reference *before* trusting a time.

---

## Lesson 2 - Capstone A: Mini inference engine

**Intuition.** An LLM generates text one token at a time. Token t needs the keys and values (K, V) of tokens 0..t-1. Recomputing them every step is wasteful, so we store them: the **KV cache**. Generation has two phases:

- **Prefill**: process the whole prompt in parallel (big matrix-matrix work, compute-bound).
- **Decode**: process one new token per step per request (matrix-vector work, memory-bound: every step re-reads all weights and the KV cache).

**Diagram - the engine**

```
 requests --> [ waiting queue ]
                   | admit if batch room and KV blocks free
                   v
 +--------------- scheduler (every step) ----------------+
 |  running = {r1 (decode), r2 (decode), r3 (prefill)}   |
 +------------------------+------------------------------+
                          v
        +-----------------------------------+
        |  model forward on the whole batch |
        |  attention reads KV via block table|
        +-----------------+-----------------+
                          v
                 sample next token per request
                          |
        finished? -> free its KV blocks, leave batch
        else      -> stay for next step
```

**Paged KV cache (the "block table" idea).** Instead of reserving a worst-case contiguous buffer per request, split KV memory into fixed-size blocks (e.g. 16 tokens). Each request has a block table mapping logical block index -> physical block. Like virtual memory pages.

```
 request A tokens: [0..15]->blk 7   [16..31]->blk 2   [32..40]->blk 9
 request B tokens: [0..15]->blk 4   [16..22]->blk 5
 physical pool:    0 1 2(A) 3 4(B) 5(B) 6 7(A) 8 9(A) ...  free list: 0,1,3,6,8
```

Before/after comparison:

| | Contiguous per-request reservation | Paged blocks |
|---|---|---|
| Reserve | max_seq_len up front | one block at a time |
| Waste | internal + external fragmentation can be large | at most one partial block per request |
| Concurrent requests | limited by worst-case | limited by actual tokens |

**Cost model: KV cache size.**

```
KV bytes per token = 2 (K and V) * n_layers * n_kv_heads * head_dim * bytes_per_elem
```

Worked example for an illustrative config (32 layers, 8 KV heads, head_dim 128, fp16 = 2 B):
2 * 32 * 8 * 128 * 2 = 131,072 B = 128 KiB per token. A 4096-token request = 512 MiB. 40 concurrent such requests = ~20 GiB. This is why batch size is limited by KV memory, and why GQA (fewer KV heads), KV quantization and paging matter.

**Cost model: why decode is memory-bound.** Per decode step per request, you must read all weights once (shared across the batch) plus that request's KV. With batch B, weight bytes are amortised over B tokens, so throughput rises almost linearly with B until compute or KV traffic dominates. That is why *continuous batching* (keeping the batch full) increases throughput.

Static vs continuous batching:

```
STATIC   : [r1 ####......][r2 ########][r3 ####....]   batch ends when slowest (r2) ends;
            dots = GPU slots wasted waiting
CONTINUOUS: r1 ####|r4 ####|   r2 ########|   r3 ####|r5 ####
            a finished request's slot is refilled at the very next step
```

**What the hardware does.** Decode attention for one request streams K and V for every past token from HBM once, does ~2 FLOPs per element loaded -> extremely low AI -> bandwidth-bound. Therefore the kernel to optimise is "read KV as fast as possible", not "do math fast".

**Code.** `code/capstone_a_mini_engine.py` (numpy, runs on a laptop): prefill/decode split, a `BlockPool` free list, block tables, `serve()` implementing continuous batching, and a check that cached decode equals full recompute. **Your capstone steps:**

1. Run it, read it, predict the step log before running.
2. Port the math to PyTorch on GPU (multi-layer, multi-head, GQA).
3. Replace the gather in `gather_kv` with a kernel that reads through the block table (see Lesson 4).
4. Add preemption when the pool is exhausted (recompute vs swap).
5. Add sampling (temperature, top-k) and a streaming API.
6. Benchmark tokens/s vs batch size and plot it. Explain the knee.

Expected behaviour of the provided file: the two token lists printed are identical (assert passes), then a log shows requests of different lengths leaving at different steps while waiting ones join.

---

## Lesson 3 - Capstone B: Your own GEMM vs cuBLAS

**Intuition.** GEMM (general matrix multiply) `C = A*B` is the engine of every neural network. cuBLAS is NVIDIA's tuned library. Matching it fully is hard; the capstone goal is to **climb a ladder of optimisations and report where you land**, with explanation for each rung.

**Definition.** For `C[M,N] = A[M,K] * B[K,N]`, FLOPs = 2*M*N*K (one multiply + one add per term).

**Diagram - the optimisation ladder**

```
 v0 naive            1 thread = 1 C element; every operand from global memory
   |  + shared-memory tiling (reuse each loaded value BM or BN times)
 v1 tiled + register blocking   (the kernel in code/)
   |  + vectorized float4 loads, avoid bank conflicts, pad or swizzle
 v2 vectorized
   |  + double buffering / cp.async (overlap load of tile k+1 with math on k)
 v3 pipelined
   |  + warp-level tiles, bigger block tiles (128x128 or 128x256)
 v4 warp-tiled
   |  + tensor cores (mma / WMMA / CUTLASS) with fp16/bf16/tf32
 v5 tensor-core kernel          <- only here do you get near modern peak numbers
```

**Why tiling helps - the numbers.** With a BMxBN output tile and step BK, a block loads (BM+BN)*BK values and performs BM*BN*BK FMAs. Reuse ratio = BM*BN/(BM+BN) FMAs per loaded value.

| Tile | FMAs per loaded float |
|---|---|
| 1x1 (naive) | 0.5 |
| 16x16 | 8 |
| 64x64 (this repo's v1 at block level) | 32 |
| 128x128 | 64 |

Register blocking (each thread computes 4x4 outputs) does the same trick at thread level: per k step a thread loads 4+4 values from shared memory and does 16 FMAs, ratio 2 FMA per smem load, vs 0.5 for 1x1.

**Cost model: what is "X% of cuBLAS"?**

```
percent_of_cublas = time_cublas / time_mine * 100      (same shape, dtype, math mode)
achieved GFLOP/s   = 2*M*N*K / time / 1e9
```

Worked illustration (invented numbers to show arithmetic): N=2048 -> 2*2048^3 = 1.72e10 FLOP. If cuBLAS takes 2.0 ms -> 8.6 TFLOP/s. If yours takes 5.0 ms -> 3.4 TFLOP/s -> 40% of cuBLAS.

**Fairness traps (a favourite interview topic).**
- By default `cublasSgemm` is expected to run true fp32 on CUDA cores, but TF32 tensor-core math can be switched on via `cublasSetMathMode` (or environment overrides; check the docs for your CUDA version). Comparing your CUDA-core fp32 kernel to a TF32 cuBLAS run is not apples to apples; print and record the math mode you used.
- Compare identical shapes, layouts and dtypes; warm up; lock clocks if you can; run several shapes (square, tall-skinny, odd sizes).
- Report the GPU model and clock behaviour; thermal throttling changes results.

**What the hardware does.** Each SM has a register file, shared memory (32 banks, 4 bytes wide; 32 threads reading the same bank at different addresses serialise), and CUDA cores / tensor cores. Fast GEMM = keep tensor cores fed: data path HBM -> L2 -> shared -> registers -> mma, with every stage overlapped with the next.

**Code.** `code/capstone_b_gemm_vs_cublas.cu`. Details to study in it:
- **Row-major vs column-major trick**: cuBLAS expects column-major. Row-major `C = A*B` equals column-major `C^T = B^T * A^T`, so we call `cublasSgemm(h, OP_N, OP_N, n, m, k, &alpha, B, n, A, k, &beta, C, n)`. The code does exactly that.
- `As[BK][BM]` is stored transposed so a warp reading `As[kk][ty*4+i]` touches contiguous addresses.
- Edge handling is omitted (N multiple of 64) to keep the kernel readable. Adding it is exercise 3.

**Deliverable.** A table of versions v0..vN with ms, GFLOP/s, % of cuBLAS, and one sentence + one profiler metric per jump. Also read CUTLASS and look at which rung its tile configs correspond to (lesson on CUTLASS in the other modules).

---

## Lesson 4 - Capstone C: Fused attention kernel

**Intuition.** Attention: `out = softmax(Q K^T / sqrt(d)) V`. Naively you write the score matrix to HBM, read it back to softmax, write again, read for the V product. For long sequences that traffic dominates. **Fusion** keeps scores in registers/shared memory and never writes them out. The trick enabling it: **online softmax**.

**Online softmax.** Normal softmax needs the max over all scores first (for numerical stability), which needs all scores. Online version keeps a running state per query:

```
m = running max,  l = running sum of exp(s - m),  acc = running sum of exp(s - m) * v

new score s, value v:
   m_new = max(m, s)
   corr  = exp(m - m_new)          # rescales everything accumulated so far
   l     = l*corr + exp(s - m_new)
   acc   = acc*corr + exp(s - m_new)*v
   m     = m_new
final: out = acc / l
```

Worked tiny example, scores [1, 3], values [10, 20] (scalar):
- start m=-inf,l=0,acc=0
- s=1: m=1, corr=exp(-inf)=0, l=0*0+exp(0)=1, acc=0+1*10=10
- s=3: m_new=3, corr=exp(1-3)=0.1353, l=1*0.1353+exp(0)=1.1353, acc=10*0.1353+1*20=21.353
- out = 21.353/1.1353 = 18.81.
- Check direct: softmax([1,3]) = [0.1192, 0.8808]; 0.1192*10+0.8808*20 = 18.81. Matches.

**Diagram - prefill (FlashAttention-style) vs decode**

```
PREFILL (many queries):                 DECODE (1 query per request):
 Q tile (stays on chip)                   q (128 floats)
   x  loop over K/V tiles                   x  stream ALL of K,V once
   running (m,l,acc) per row                 (bandwidth-bound)
 -> no T x T matrix in HBM                 -> parallelise over HEADS and over
                                              KEY RANGE (split-K / "flash-decoding"
                                              idea) then merge partials
```

Merging two partial results (m1,l1,acc1), (m2,l2,acc2): `M=max(m1,m2); l=l1*e^(m1-M)+l2*e^(m2-M); acc likewise`. The same rule merges warps in one block (done in the provided kernel) or blocks across the GPU.

**Cost model.** Naive attention HBM traffic per head (prefill, seq T, dim d, fp16): Q,K,V,O reads/writes ~ 4*T*d*2 B plus the score matrix write+read 2*T*T*2 B (and more for softmax output). For T=4096, d=128: QKVO = 4*4096*128*2 = 4.2 MB; scores = 2*4096^2*2 = 67 MB. The score traffic is ~16x the useful traffic; fusion removes it. (The ratio is T/(2d) for these terms: 4096/256 = 16.)

Decode lower bound: bytes = 2*T*d*bytes_elem per head per layer for K and V. For T=4096, d=128, fp16 = 2 MB per head per layer; time >= bytes / bandwidth.

**What the hardware does.** `__shfl_xor_sync` exchanges registers between lanes of a warp with no shared memory. The dot product of a 128-dim q and k is done as 32 lanes x 4 elements + 5 shuffle steps (16,8,4,2,1). `__expf` uses the fast SFU path, slightly less accurate than `expf`.

**Code.** `code/capstone_c_fused_attention.cu`: one block per head, 4 warps splitting the keys, lane-owns-4-dims layout, online softmax, smem merge, CPU double-precision reference with PASS/FAIL. **Known limitation (deliberate, exercise 5):** with H=8 blocks, most SMs sit idle. Real decode kernels also split the key range across blocks.

**Extensions.** GQA (several query heads share a KV head -> load K/V once, reuse across them); paged KV via block-table indirection; fp16/bf16 loads; causal masking for prefill; then compare with a library implementation (FlashAttention / cuDNN attention / FlashInfer: read their docs for current API).

---

## Lesson 5 - Capstone D: Quantized decode kernel

**Intuition.** Decode is memory-bound, so make the weights smaller. **Weight-only quantization** stores weights in 4 bits, loads them (4x fewer bytes than fp16), converts to float in registers, multiplies with fp16/fp32 activations. Math is unchanged; bytes shrink.

**Definition.** *Symmetric group quantization*: for each group of G weights, `scale = max|w| / 7`, `q = round(w/scale)` clamped to [-8, 7]; dequant `w ~ q*scale`. Smaller G = better accuracy, more scale storage.

**Diagram - memory layout (as in the provided kernel)**

```
byte i of a row :  [ q(2i+1) : high nibble | q(2i) : low nibble ]
row of K weights   = K/2 bytes
scales             = one per (row, group of 128)  -> K/128 per row

warp (32 lanes) reads 32 x 4 B = 128 B contiguous  = 256 weights per iteration
lane L : bytes 4L..4L+3 -> 8 weights -> unpack -> multiply with x[8] -> partial
warp shuffle-reduce -> y[row]
```

**Cost model.** Bytes per weight: fp16 = 2.0; int8 = 1.0; int4 = 0.5 + scale overhead (fp16 scale per 128 weights = 2/128 = 0.0156 B/weight -> ~0.516 B/weight).
Speedup upper bound if purely bandwidth-bound: 2.0 / 0.516 = ~3.9x. Worked example: a 4096x4096 layer = 16.8 M weights: fp16 33.5 MB; int4 ~8.7 MB. At an illustrative 1 TB/s: 33.5 us vs 8.7 us lower bounds. Real kernels land below this bound because of unpacking cost, launch overhead and imperfect coalescing; **measure and report achieved GB/s as % of peak**.

Where the dequant multiply goes: `acc += s * (sum w_int * x)` multiplies once per 8 weights instead of per weight (the provided kernel does this).

**Accuracy is a separate axis.** Quantization error changes model output quality. Methods like GPTQ and AWQ (papers in reading list) choose rounding/scales to minimise that damage. A kernel capstone should still report a simple proxy (e.g. relative error of `Wx` vs fp32; perplexity if you have a model).

**What the hardware does.** Integer shifts/masks are cheap ALU ops; for decode they hide under memory latency. For *batch > 1* (prefill, speculative decoding, large batches), AI rises and the dequant ALU work can become the bottleneck, which is why production mixed-precision GEMM kernels dequantize into tensor-core-friendly layouts and use `mma`. Design question for the write-up: at what batch size does your GEMV approach stop winning?

**Code.** `code/capstone_d_int4_decode_gemv.cu`: host quantizer, packed storage, warp-per-row kernel, CPU reference using the same quantized weights (so it tests the kernel, not the quantization). Requirements: K multiple of 256. **Your steps:** time it and compute GB/s; compare with an fp16 GEMV you write; add zero-points; add fp16 scales; try 8 rows per block with x cached in shared memory (x is re-read by every row!); extend to batch 2-8.

---

## Lesson 6 - Assessment rubrics

Score each criterion 0-4. `code/rubric_scorer.py` computes the weighted result.

| Criterion (weight) | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| Correctness & tests (25) | wrong output | works on one input | matches reference on typical sizes | + edge sizes, tolerance justified | + randomized tests, numerics discussed (fp16/softmax overflow) |
| Performance vs baseline (25) | no timing | timed, no baseline | beats naive | within a stated factor of library, shapes varied | near library on several shapes, with roofline bound shown |
| Profiling evidence (20) | none | wall-clock only | one profiler metric cited | Nsight Compute sections tied to each change | identifies bottleneck, predicts, confirms with metrics |
| Engineering quality (15) | does not build | builds with warnings | error checks, README | clean structure, parameterized sizes | CI-like script, reproducible, documented limits |
| Write-up (15) | none | list of changes | numbers table | hypothesis->change->result per step | honest negative results + what you would do next |

Levels from weighted percentage: >=85 strong intermediate; >=70 solid intermediate; >=50 advanced beginner; below 50 keep iterating. These cut-offs are my own heuristic, not an industry standard.

Project-specific "definition of done":

| Capstone | Done when |
|---|---|
| A engine | multi-layer GPU model; cached == recompute test; paged KV; continuous batching; tokens/s vs batch plot |
| B GEMM | >= 5 versions in a table; % of cuBLAS on >= 3 shapes; one Nsight Compute screenshot/notes per version |
| C attention | matches double reference; handles T not multiple of warps; key-range split; GB/s vs peak |
| D quant | PASS test; fp16 baseline; achieved GB/s; batch-size crossover discussion |

---

## Lesson 7 - Interview-style questions with answers

Short model answers. In a real interview, say them in your own words and offer a number or a profiler metric.

**Q1. What is warp divergence and why does it cost performance?**
A warp is 32 threads executing one instruction together. If threads in a warp take different branch paths, the hardware runs each path in turn with inactive threads masked off, so time ~ sum of paths. Fix: make branch conditions uniform per warp or restructure data.

**Q2. Explain shared-memory bank conflicts with an example.**
Shared memory has 32 banks of 4 bytes. A warp access is conflict-free if each thread hits a different bank (or the same word, which broadcasts). In a 32x32 float tile, reading a column means stride 32 words -> all threads hit bank 0 -> 32-way conflict. Fix: pad to 33 columns or swizzle. (Your example 014 Matrix Transpose covers this.)

**Q3. Define occupancy. Is higher always better?**
Occupancy = resident warps / max warps per SM. Higher helps hide latency but is limited by registers, shared memory and block size. Not always better: a kernel using many registers for register blocking (like GEMM) can be faster at low occupancy because of instruction-level parallelism.

**Q4. Is vector addition compute-bound or memory-bound? Prove it.**
1 add per 12 bytes (two loads, one store of 4 B). AI = 1/12 FLOP/B, far below any GPU ridge point -> memory-bound. Speed is set by bandwidth.

**Q5. Why is LLM decode memory-bound but prefill compute-bound?**
Decode processes ~1 token per request: GEMV-like, each weight loaded is used for ~1 multiply-add per batched sequence. Prefill processes many tokens at once: GEMM with large M, each weight reused M times, AI grows with M.

**Q6. What is a KV cache and how big is it?**
Stored K and V of all previous tokens per layer. Bytes/token = 2 * layers * kv_heads * head_dim * bytes/elem. (Lesson 2 worked example.)

**Q7. What is continuous batching?**
Scheduling at iteration (token-step) granularity: finished requests leave and new ones join every step instead of waiting for the entire batch. Raises GPU utilisation and throughput.

**Q8. What problem does paged KV solve?**
Fragmentation and over-reservation of KV memory. Fixed-size blocks + block tables allow near-zero waste and more concurrent requests; also enables sharing prefix blocks.

**Q9. Walk me through optimizing a GEMM.**
Naive (global memory bound) -> shared-memory tiling (reuse) -> register blocking (more FMAs per smem load) -> vectorized loads and conflict avoidance -> double buffering/cp.async -> tensor cores -> tune tile sizes, check with Nsight Compute. Lesson 3 ladder.

**Q10. Why does online softmax work?**
Because exp(s - m) can be rescaled by exp(m_old - m_new) whenever the running max changes, so partial sums stay exact. Lesson 4 worked example.

**Q11. How does FlashAttention reduce memory traffic?**
Tiles Q/K/V, keeps scores on chip, uses online softmax, never materialises the T x T matrix in HBM. FLOPs are the same; HBM bytes drop. Memory for attention becomes linear in T instead of quadratic.

**Q12. Weight-only int4 vs W8A8: when does each help?**
Weight-only shrinks weight bytes -> helps memory-bound decode at small batch; compute is still in higher precision. W8A8 (or fp8) also lowers compute precision to use faster tensor-core modes -> helps compute-bound cases (prefill, large batch). Support depends on GPU generation; check the architecture docs.

**Q13. How do you decide whether a kernel is worth optimising?**
Profile the whole application first (Nsight Systems) to find the time share; Amdahl: speeding up a 5% component by 10x cuts total time by only ~4.5% (new time = 0.95+0.005 = 0.955), i.e. a ~1.047x overall speedup.

**Q14. cuBLAS gives 20 TFLOP/s and yours 8. What do you check?**
Same shape/dtype/math mode? Then Nsight Compute: achieved occupancy, shared-memory bank conflicts, global load efficiency, stall reasons, tensor core utilisation, tail effect (too few blocks for SM count).

**Q15. What is the tail effect / wave quantization?**
Blocks run in waves across SMs. If the block count is e.g. 1.1 waves, the last partial wave leaves most SMs idle. Fix: tile sizes that fit the SM count, split-K, persistent kernels or stream-K style scheduling.

**Q16. What does `cudaDeviceSynchronize` cost and when must you avoid it?**
It blocks the CPU until all work finishes, killing CPU/GPU overlap. Avoid in the hot path; use streams/events.

**Q17. CUDA graphs: why use them in inference?**
Decode launches many tiny kernels; launch overhead (several microseconds each, order of magnitude) can rival kernel time. Graphs record the sequence and replay it with one launch. Needs static shapes/addresses (use fixed-size buffers, capture per batch-size bucket).

**Q18. Tensor parallel vs pipeline parallel for inference?**
Tensor parallel splits each layer's matrices across GPUs (needs an all-reduce per layer; wants fast interconnect, reduces latency). Pipeline parallel splits layers across GPUs (point-to-point activations; better for slower interconnect, adds bubbles).

**Q19. What is speculative decoding?**
A small draft model proposes k tokens; the big model verifies them in one parallel pass (like a short prefill) and accepts a prefix. Converts several memory-bound decode steps into one pass; output distribution is preserved with the right acceptance rule.

**Q20. Systems design: serve a 7B-70B model to many users.**
Frame: SLOs (time-to-first-token, inter-token latency), batching and scheduling, KV memory budget, quantization, prefix caching, parallelism, autoscaling, observability. Always quantify with KV bytes/token and weight bytes / bandwidth.

---

## Lesson 8 - Reading list (titles only; search for them yourself)

I deliberately give **no URLs**. Search the exact title.

**NVIDIA documentation**
- CUDA C++ Programming Guide
- CUDA C++ Best Practices Guide
- cuBLAS Library User Guide (read about `cublasGemmEx` and `cublasLt` -- check docs for current signatures)
- Nsight Compute Documentation / Nsight Systems User Guide
- PTX ISA documentation (for `mma`, `cp.async`)
- CUTLASS documentation and its examples directory

**Papers (check for the latest versions)**
- Attention Is All You Need
- FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness
- FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning
- Efficient Memory Management for Large Language Model Serving with PagedAttention
- Orca: A Distributed Serving System for Transformer-Based Generative Models
- Fast Inference from Transformers via Speculative Decoding
- GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers
- AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration
- LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale
- Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism
- Roofline: An Insightful Visual Performance Model for Multicore Architectures

**Blog-style / educational (titles as I recall them; verify)**
- "How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance" (a worklog-style post)
- "Making Deep Learning Go Brrrr From First Principles"
- "Transformer Inference Arithmetic"

**Repos (names only)**
- CUTLASS, llm.c, vLLM, SGLang, FlashInfer, TensorRT-LLM, llama.cpp, Triton (the language), nanoGPT, FlashAttention repository.

Reading strategy: for each, first read the abstract, then one figure, then implement the smallest piece yourself, *then* read the details.

---

## Lesson 9 - Study schedule

Assumes modules 20-33 of this curriculum are the reading backbone (look at the folder listing; the numbering is the suggested order). Compress or stretch by repeating weeks.

**12-week fast track**

| Weeks | Focus | Output |
|---|---|---|
| 1-2 | Memory hierarchy, profiling with Nsight, roofline | roofline notes for 3 old examples |
| 3-4 | GEMM ladder v0-v3 | Capstone B table (partial) |
| 5 | cuBLAS/cublasLt usage, benchmarking fairly | cuBLAS comparison harness |
| 6 | Tensor cores, intro CUTLASS | GEMM v4/v5 or CUTLASS run |
| 7 | Attention + online softmax | Capstone C v1 |
| 8 | Quantization basics + int4 kernel | Capstone D |
| 9-10 | Inference engine: KV cache, paging, batching | Capstone A on GPU |
| 11 | Optimise end-to-end, CUDA graphs | tokens/s plots |
| 12 | Write-ups, mock interviews, portfolio polish | 4 READMEs, interview drill |

**18-week standard**: same content, double weeks 3-4, 7, 9-10 and add one buffer week per capstone for profiling deep-dives and one week reading papers.

**24-week relaxed**:

| Weeks | Focus |
|---|---|
| 1-3 | Profiling + roofline on all earlier examples (001-017) |
| 4-8 | GEMM ladder through tensor cores, cuBLAS, cublasLt, CUTLASS |
| 9-12 | Attention: naive -> fused -> decode split-K; read the FlashAttention papers |
| 13-15 | Quantization: int8, int4, GPTQ/AWQ concepts, kernel + accuracy |
| 16-20 | Engine: scheduler, paged KV, CUDA graphs, sampling, multi-GPU concepts |
| 21-22 | Contribute: fix an issue or add a small kernel to an open-source project |
| 23-24 | Portfolio, mock interviews, applications |

(Module numbers in `curriculum/` start at 20; ignore any "01-19" assumption.) Weekly rhythm (any track): 2 sessions coding, 1 session reading (one paper or doc chapter), 1 session profiling/write-up, 1 short quiz/flashcard review of `cheatsheet.md`.

Checkpoints: end of week 4 (12-wk) or 8 (24-wk): can you explain why your v1 GEMM is slower than cuBLAS using a profiler metric? If not, repeat profiling before proceeding.

---

## Lesson 10 - Career paths and portfolio advice

| Path | What it emphasises | Your capstone focus |
|---|---|---|
| GPU kernel engineer | GEMM, attention, CUTLASS/Triton, profiling | B, C, D |
| Inference/serving engineer | batching, KV, scheduling, parallelism, observability | A, D |
| ML compiler / Triton-style | codegen, fusion, autotuning | C, B in Triton |
| Applied ML performance | end-to-end latency/cost optimisation | A, D |

Portfolio checklist:
- One repo per capstone, each with a README: problem, baseline, results table (clearly labelled with your GPU model), what you learned, what failed.
- Include the roofline calculation and one profiler screenshot or metric table per project.
- Be ready to defend every number: GPU, driver/CUDA version, clock state, shapes, dtype.
- Contribute small, real patches to an open-source inference project; reviews teach more than tutorials.
- Do not claim "faster than cuBLAS" unless you can show it across shapes with a fair setup; claiming "78% of cuBLAS on shape X, here is why the rest is missing" is more credible.

Practice for interviews: whiteboard a tiled GEMM, an online-softmax loop, and a KV-cache size calculation from memory.

---

## Files in this module

| File | Purpose |
|---|---|
| `code/capstone_a_mini_engine.py` | Engine skeleton (numpy) |
| `code/capstone_b_gemm_vs_cublas.cu` | Tiled SGEMM + cuBLAS comparison harness |
| `code/capstone_c_fused_attention.cu` | Fused decode attention, online softmax |
| `code/capstone_d_int4_decode_gemv.cu` | int4 weight-only GEMV |
| `code/rubric_scorer.py` | Rubric calculator |
| `exercises.md` | 10 graded exercises + quiz |
| `cheatsheet.md` | One-page facts |
