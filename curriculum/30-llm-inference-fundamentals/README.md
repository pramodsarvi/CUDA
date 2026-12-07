# Module 30: LLM Inference Fundamentals

> **Honesty notice.** Nothing in this module was compiled or executed against a GPU when it was written. The Python files in `code/` are plain-stdlib scripts whose arithmetic is easy to check by hand (the Python scripts were run once on a laptop CPU to catch bugs; no GPU was involved). The one CUDA file, `code/decode_gemv_bandwidth.cu`, has **never been built or run**: treat compile errors as possible, and read its header for the *expected-behaviour reasoning*. Every performance number below is either (a) a formula result, (b) a published spec-sheet-class figure used as an *illustrative* input, or (c) a clearly labelled "typical range". **None is a benchmark I measured.** Model configs (layers, KV heads, head_dim) are the publicly documented values for the Llama families; verify against the model's `config.json` before real planning.

---

## 1. Goal

By the end you will be able to answer, with arithmetic, questions like:

* Why is generating text slow *per token* but cheap *per batch*?
* How much GPU memory does one chat session cost, and how many sessions fit on one GPU?
* What is the theoretical best tokens/second for a model on a given GPU?
* What do TTFT, ITL and throughput mean, and which knob moves which?
* Why do modern engines use continuous batching and PagedAttention?
* How many GPUs do I need for X requests per second?

This is the *mental-model* module for the rest of the track: kernels, GEMM, cuBLAS/CUTLASS and attention kernels all make sense once you know **what part of a decode step is bound by what**.

## 2. Prerequisites

| You need | Where in this repo |
|---|---|
| Launching kernels, threads/blocks, memory copies | `001-Vector-Addition`, `002-Matrix-Addition` |
| Matrix-vector product (this is literally a decode step) | `003-Matrix-Vector-Multiplication` |
| Tiled matmul / why data reuse matters | `005-Tiled-Matrix-Multiply` |
| Timing kernels with events | `006-Timing-With-Events` |
| Reductions and warp shuffles (used in the GEMV kernel) | `004-Reduction-Sum`, `012-Warp-Shuffle` |
| Streams / overlap (background for engines) | `007-Streams` |

Non-CUDA prerequisites: comfort reading Python; high-school algebra; knowing what a matrix is. Everything else (transformer, KV cache, roofline) is defined here when first used.

**Time estimate:** ~6-9 hours total: reading 3-4 h, running/modifying the scripts 2 h, exercises 2-3 h.

## 3. Lesson list

1. What happens when you call an LLM (the request lifecycle and vocabulary)
2. Transformer anatomy and the FLOP/parameter cost model
3. Prefill vs decode: two different workloads
4. The KV cache and its sizing math (MHA, MQA, GQA)
5. The decode roofline: why decode is memory-bandwidth-bound
6. Batching: buying throughput with shared weight reads
7. Static vs continuous batching
8. PagedAttention: virtual memory for the KV cache
9. Latency metrics: TTFT, ITL, TPOT, throughput, goodput
10. Capacity planning: worked examples
11. Where to go next (and how this feeds the kernel modules)

Files: `code/` (scripts), `exercises.md`, `cheatsheet.md`.

---

## Lesson 1: What happens when you call an LLM

### Intuition
An LLM generates text **one token at a time**. A *token* is a chunk of text (roughly 3/4 of an English word on average for common tokenizers; this ratio varies by language and tokenizer). To produce token N+1, the model must "look at" all previous tokens. The model is *autoregressive*: its output at step N is fed back as input at step N+1.

### Diagram: lifecycle of one request

```
 prompt text ──tokenize──▶ [t1 t2 t3 ... t1000]
                                  │
                      ┌───────────▼───────────┐
                      │  PREFILL (one pass)   │  process all 1000 prompt tokens IN PARALLEL
                      │  builds KV cache      │  produces the FIRST output token
                      └───────────┬───────────┘
                                  │  ◀── time to first token (TTFT) ends here
                      ┌───────────▼───────────┐
                      │ DECODE step 1         │  1 new token in, 1 token out
                      │ DECODE step 2         │  reads weights + whole KV cache EVERY step
                      │ ...                   │
                      │ DECODE step 300       │  stops at EOS or max_tokens
                      └───────────┬───────────┘
                                  ▼
                       detokenize ──▶ response text
```

### Vocabulary (define once, use everywhere)

| Term | Meaning |
|---|---|
| Token | Integer id of a text chunk; the unit the model reads and writes |
| Parameters (weights) | The learned numbers; "8B model" = ~8 billion of them |
| Forward pass | One run of the network from input tokens to next-token probabilities |
| Prefill | Forward pass over the whole prompt |
| Decode | Repeated forward passes that each handle ONE new token per sequence |
| KV cache | Saved per-token Key/Value vectors so earlier tokens are not recomputed |
| Batch | Several sequences processed together in one forward pass |
| Context length | Prompt + generated tokens so far |

### What the hardware does
Each forward pass launches dozens of kernels per layer (GEMMs, attention, normalisation, activations). The GPU's job per decode step is mostly: **stream every weight from HBM (high-bandwidth memory, the GPU's main DRAM) into the SMs, multiply by a tiny activation, throw the weight away.** Remember this sentence; the whole module expands it.

---

## Lesson 2: Transformer anatomy and the FLOP/parameter cost model

### Intuition
A decoder-only transformer is a stack of `L` identical layers. Each layer has two parts: **attention** (tokens look at earlier tokens) and an **MLP** (a per-token feed-forward network). Almost all the parameters, and almost all the arithmetic at short contexts, live in matrix multiplications.

### Diagram: one layer and where the parameters are

```
 x (hidden size d) ─▶ RMSNorm ─▶ ┌───────────── ATTENTION ─────────────┐ ─▶ + ─▶ RMSNorm ─▶ ┌──── MLP ────┐ ─▶ + ─▶ next layer
                                 │ Wq: d × (Hq·dh)                      │                    │ W_gate: d×dff│
                                 │ Wk: d × (Hkv·dh)   ← KV cache stores │                    │ W_up  : d×dff│
                                 │ Wv: d × (Hkv·dh)   ← these outputs   │                    │ W_down: dff×d│
                                 │ softmax(QKᵀ/√dh)·V                   │                    └──────────────┘
                                 │ Wo: (Hq·dh) × d                      │
                                 └──────────────────────────────────────┘
 Whole model = embedding table + L layers + final norm + output (LM head) projection
```
(Hq = number of query heads, Hkv = number of key/value heads, dh = head dimension, dff = MLP inner width. The gated "SwiGLU" MLP used by Llama-style models has 3 matrices; older GPT-style MLPs have 2.)

### Cost model

**Rule 1: parameters.** Per layer ≈ attention (`d·Hq·dh + 2·d·Hkv·dh + Hq·dh·d`) + MLP (`3·d·dff`), times `L`, plus embeddings/LM head.

**Rule 2: FLOPs per token (matmul part).** Each parameter participates in one multiply and one add per token:

```
FLOPs per token ≈ 2 × N_params          (N_params = parameters used in matmuls)
```
*(A FLOP here is one floating-point add or multiply; the "2" is multiply + add. This ignores the attention score computation, which adds roughly `4 · L · Hq·dh · S` FLOPs per token at context S; it matters only at long contexts.)*

**Worked numbers (formula results):**

| Model | N_params | FLOPs/token (2N) | Weights @FP16 (2 B/param) | @FP8/INT8 | @4-bit |
|---|---|---|---|---|---|
| Llama-3-8B | ~8.03 B | ~16.1 GFLOP | ~16.1 GB | ~8.0 GB | ~4.0 GB |
| Llama-3-70B | ~70.6 B | ~141 GFLOP | ~141 GB | ~70.6 GB | ~35 GB |

(Quantised sizes ignore scale/zero-point metadata, which adds a few percent. Real engines also keep some layers in higher precision.)

**Rule 3: a full prompt.** Prefill of `P` tokens costs ≈ `2·N·P` FLOPs. 1000-token prompt on the 8B model: `16.1e9 × 1000 = 16.1 TFLOP`.

> **Units note.** GB here = 10⁹ bytes (decimal, as GPU spec sheets use). GiB = 2³⁰ bytes. KiB = 1024 bytes. Mixing them is a classic ~7% error.

### Code
`code/kv_cache_calculator.py` holds the architecture table (layers, heads, head_dim, params). Read it now; you will extend it in Exercise 1.

---

## Lesson 3: Prefill vs decode, two different workloads

### Intuition
Think of reading a book. **Prefill** is skimming the whole chapter at once: lots of words, processed in bulk, your brain (compute) is the limit. **Decode** is writing one word at a time while re-consulting the book each time: you do almost no thinking per word, but you keep flipping pages (memory traffic).

### Diagram: the same weights, two shapes of matrix multiply

```
PREFILL  (P = 1000 prompt tokens)          DECODE (B = 1 sequence)
  activations X : [1000 × d]                 activations x : [1 × d]
  weights      W : [d × n]                   weights      W : [d × n]
  GEMM [1000×d]·[d×n]                        GEMV [1×d]·[d×n]
  each weight is reused 1000×                each weight used ONCE then discarded
  FLOPs : 2·1000·d·n                         FLOPs : 2·d·n
  bytes : ≈ d·n·2  (weights, once)           bytes : d·n·2  (the same weights!)
  intensity ≈ 1000 FLOP/byte ⇒ COMPUTE-bound intensity ≈ 1 FLOP/byte ⇒ MEMORY-bound
```

### Math: arithmetic intensity
*Arithmetic intensity* = FLOPs performed ÷ bytes moved from memory. For `[M×d]·[d×n]` in FP16, with weight bytes dominating: `intensity ≈ 2·M·d·n / (2·d·n) = M` FLOP/byte, where `M` is the number of tokens processed together. **Intensity equals the number of tokens sharing one weight read.** This one fact explains prefill, decode and batching.

| Phase | Tokens per weight read (M) | Intensity (FLOP/B) | Typical bound |
|---|---|---|---|
| Prefill, 1000-token prompt | 1000 | ~1000 | compute |
| Decode, batch 1 | 1 | ~1 | memory bandwidth |
| Decode, batch 64 | 64 | ~64 | still memory (see Lesson 5 ridge) |
| Decode, batch 512 | 512 | ~512 (weights only) | above the ridge on weights alone, but KV bytes (no sharing) pull real intensity far lower; `roofline_decode.py` stays memory-bound even at B=512, ctx 2048 |

### What the hardware does
* **Prefill** keeps tensor cores busy: big GEMMs, high utilisation (this is the world of modules on GEMM/cuBLAS/CUTLASS in this track).
* **Decode** GEMVs / skinny GEMMs leave tensor cores mostly idle, waiting for HBM. The attention part of decode also streams the whole KV cache.

### Consequence for metrics
* Prefill dominates **TTFT** (time to first token).
* Decode dominates **ITL** (inter-token latency) and the total time of long answers.

---

## Lesson 4: The KV cache and its sizing math

### Intuition
Attention needs, for every earlier token, a *Key* vector (to decide relevance) and a *Value* vector (the content to mix). These depend only on that token and earlier ones, never on later ones, so once computed they never change. Recomputing them every step would cost `O(S)` extra forward work per token; instead we **cache** them. The price: memory that grows linearly with context and with the number of concurrent sequences.

### Diagram

```
 Layer 0   K: [t1][t2][t3]...[tS]   (each entry: Hkv × dh numbers)
           V: [t1][t2][t3]...[tS]
 Layer 1   K: ...                    one K and one V per token PER LAYER
  ...
 Layer L-1 K: ...
 New token at decode step: compute its q,k,v → APPEND k,v → attend q against ALL cached K,V
```

### The formula

```
KV bytes per token = 2 (K and V) × L × Hkv × dh × bytes_per_element
KV bytes per sequence = per-token × context_length
KV total             = per-sequence × concurrent sequences
```

### Worked numbers (formula results; FP16 cache, 2 bytes)

| Model | L | Hkv | dh | KV per token | per 4096-token sequence |
|---|---|---|---|---|---|
| Llama-2-7B (MHA, Hkv=32) | 32 | 32 | 128 | 2·32·32·128·2 = 524,288 B = **512 KiB** | ≈ 2.15 GB |
| Llama-3-8B (GQA, Hkv=8) | 32 | 8 | 128 | 2·32·8·128·2 = 131,072 B = **128 KiB** | ≈ 0.54 GB |
| Llama-3-70B (GQA, Hkv=8) | 80 | 8 | 128 | 2·80·8·128·2 = 327,680 B = **320 KiB** | ≈ 1.34 GB |

(Verify by running `python3 code/kv_cache_calculator.py`.)

### MHA vs MQA vs GQA

```
 MHA (multi-head):     Q heads: 32   KV heads: 32   ── each query head has its own K,V     cache ×1
 GQA (grouped-query):  Q heads: 32   KV heads:  8   ── 4 query heads share one K,V        cache ×1/4
 MQA (multi-query):    Q heads: 32   KV heads:  1   ── all share one K,V                  cache ×1/32
```
GQA/MQA exist almost entirely to shrink the KV cache (and the per-step bytes read from it). Papers: *Fast Transformer Decoding: One Write-Head is All You Need* (MQA) and *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints*.

### Worked example: how many users fit?

80 GB GPU, Llama-3-8B FP16 weights, 90% of memory usable, ~2 GB left for activations/workspace (a guess; real engines profile this):

```
usable          = 0.90 × 80 GB          = 72.0 GB
minus weights   = 72.0 − 16.06          = 55.9 GB
minus workspace = 55.9 − 2              ≈ 53.9 GB for KV
per 4096 seq    = 0.537 GB
sequences       = 53.9 / 0.537          ≈ 100 concurrent 4k-token sequences
```
Same GPU with Llama-2-7B (MHA): `(72 − 13.5 − 2)/2.15 ≈ 26` sequences. **GQA alone gives ~4× the concurrency.**

### Levers to shrink KV
| Lever | Effect | Cost |
|---|---|---|
| GQA/MQA (architecture choice) | ÷ (Hq/Hkv) | must be trained in |
| FP8/INT8 KV cache | ÷2 | small accuracy risk; check engine support |
| Paging (Lesson 8) | removes waste, not the data | engineering |
| Sliding-window / eviction | caps context cost | model quality tradeoff |
| Prefix sharing | shares identical prompts' KV | needs matching prefixes |

### What the hardware does
KV tensors live in HBM. Every decode step the attention kernel streams **all** cached K and V for the sequence once: `S × per-token-bytes` read per sequence per step, and (unlike weights) this traffic is **not shared across sequences in the batch** because every sequence has its own cache.

---

## Lesson 5: The decode roofline

### Intuition
A **roofline** says: a kernel is limited either by how fast the chip can compute (peak FLOP/s) or by how fast it can move data (peak bytes/s). Whichever limit is hit first is the bottleneck. Decode, at small batch, hits the memory limit by two orders of magnitude.

### Diagram

```
 achievable FLOP/s
   ▲                         ___________________  ← compute roof (peak FLOP/s)
   │                       /
   │                     /   ← slope = memory bandwidth (bytes/s)
   │                   /
   │                 /
   │      decode ●  /        ridge point = peak_FLOPs / peak_bandwidth  (FLOP/byte)
   │      (B=1)   /
   └────────────/─────────────────────▶ arithmetic intensity (FLOP/byte)
        ~1                 ridge ≈ 300 (H100-class FP16 dense, illustrative)
```

### The decode-step time bound
For batch size `B`, context `S`:

```
bytes per step ≈ weight_bytes + B × S × kv_bytes_per_token
t_memory       = bytes / BW
t_compute      = B × 2N / peak_FLOPs
t_step         ≳ max(t_memory, t_compute)
```

### Worked example 1: batch 1, the famous ceiling
Llama-3-8B FP16 on a GPU with ~3.35 TB/s peak HBM bandwidth and ~989 TFLOP/s peak dense FP16 (H100-SXM-class spec-sheet numbers, used here as illustrative inputs):

```
ridge   = 989e12 / 3.35e12                     ≈ 295 FLOP/byte
t_mem   = 16.06e9 B / 3.35e12 B/s              = 4.8 ms
t_cmp   = 16.1e9 FLOP / 989e12 FLOP/s          = 0.016 ms     (300× smaller)
=> t_step ≈ 4.8 ms  => ≤ ~208 tokens/s for ONE sequence  (upper bound)
```
Real engines typically reach some fraction of that (a "typical range" of 50-80% of peak bandwidth is common for well-tuned memory-bound kernels; do not treat it as a promise). Attention to the KV cache and kernel launch overheads add more.

### Worked example 2: how quantisation helps
Halve the bytes (FP8 weights): `8.03 GB / 3.35e12 = 2.4 ms` ⇒ upper bound ≈ 2× tokens/s at batch 1. Decode speedup from weight quantisation comes from **moving fewer bytes**, not from faster maths.

### Worked example 3: batching moves you up the roofline
Run `python3 code/roofline_decode.py` (ctx 2048, Llama-3-8B FP16, H100-like numbers). Expected formula output, which I verified by running the script on a CPU:

| B | bytes/step | step time (model) | total tok/s | tok/s per sequence |
|---|---|---|---|---|
| 1 | 16.3 GB | 4.9 ms | ~205 | ~205 |
| 16 | 20.4 GB | 6.1 ms | ~2,630 | ~165 |
| 64 | 33.2 GB | 9.9 ms | ~6,450 | ~101 |
| 256 | 84.8 GB | 25.3 ms | ~10,100 | ~40 |

(These are model outputs, *not* measurements; the KV term makes bytes grow with B, which is why returns diminish. At B=256, 2048-token context the KV cache would be ~69 GB, which does not even fit next to the weights in 80 GB: the memory capacity limit hits before the compute roof. The script does not enforce capacity; Lesson 10 does.)

### The "memory-bound" hands-on: `code/decode_gemv_bandwidth.cu`
It times a device-to-device copy (a practical bandwidth ceiling) and an FP16 GEMV `y = W·x` (one warp per row, `__half2` loads, FP32 accumulate, `__shfl_down_sync` reduction; patterns from examples 003, 004 and 012). Expected behaviour: GEMV achieves GB/s in the same ballpark as the copy but typically below it, and its GFLOP/s is a tiny fraction of the GPU's peak, **proof the kernel is bandwidth-limited**. Note the copy counts read+write traffic (2× bytes) while GEMV counts only reads.

Build/run: `nvcc -O3 -arch=native -o decode_gemv_bandwidth code/decode_gemv_bandwidth.cu && ./decode_gemv_bandwidth 8192 8192`. (If your nvcc rejects `-arch=native`, use `-arch=sm_XY` for your GPU; check the nvcc docs.)

---

## Lesson 6: Batching: buying throughput with shared weight reads

### Intuition
At batch 1 you pay the full weight-read cost (16 GB of traffic) to produce **one** token. At batch 64 you pay almost the same weight cost to produce **64** tokens. Weights are shared; KV caches are not.

### Diagram: before / after

```
 BATCH = 1                                  BATCH = 4
 step: read W (16 GB) ─▶ 1 token            step: read W (16 GB) ──▶ 4 tokens (one per sequence)
       read KV(seq A)                             read KV(A), KV(B), KV(C), KV(D)  (4 separate reads)
 cost ≈ 16 + 0.27 GB                        cost ≈ 16 + 4×0.27 GB   → 4× the tokens for ~+6% bytes
```
(0.27 GB ≈ 2048-token Llama-3-8B cache at 128 KiB/token.)

### Why not infinite batch?
1. **KV memory capacity**: the cache must fit (Lesson 4).
2. **Latency**: the step time grows with `B` (KV bytes ∝ B; and past the ridge, compute ∝ B). Each user sees ITL = step time.
3. **Ridge point**: beyond intensity ≈ ridge, you are compute-bound and gain nothing more.

### The tradeoff curve (qualitative)

```
 throughput (total tok/s)                 ITL per user
   ▲        ______________                  ▲                 /
   │      /     flattens                    │               /
   │    /       (compute/KV-bound)          │            _/
   │  /                                      │_________/   (slow rise, then steep)
   └──────────────▶ batch size              └──────────────▶ batch size
 Pick B where throughput is good but ITL still meets your SLO.
```

---

## Lesson 7: Static vs continuous batching

### Intuition
*Static (request-level) batching*: collect N requests, run until all finish, return. Problem: output lengths differ wildly, so short requests finish early and their slots sit idle ("bubbles") while the longest one continues; new requests wait for the whole batch to end.

*Continuous (iteration-level) batching*: scheduling decisions are made **every decode step**. When a sequence finishes, its slot is refilled immediately by a waiting request. This was described in the paper *Orca: A Distributed Serving System for Transformer-Based Generative Models* (it called it iteration-level scheduling) and is now standard in serving engines.

### Diagram: before / after (each row = a batch slot, time →, `█` = useful decode, `·` = wasted)

```
STATIC, batch of 4 (lengths 3, 8, 2, 5)          CONTINUOUS (same 4 slots, queue: E,F,G)
 A ███······                                      A ███EEEEEEE...
 B ████████                                       B ████████FFFF
 C ██······                                       C ██GGGGGGGGG..
 D █████···                                       D █████.......
   ^ must wait for B (8 steps)                       ^ slot refilled the very next step
 utilisation = (3+8+2+5)/(4×8) = 56%              utilisation → near 100% while queue is non-empty
```

### Subtlety: prefill interference
A new request joining requires a prefill, which is a big compute-heavy chunk of work that stalls everyone's decode step for that iteration (ITL spike). Engines mitigate this with **chunked prefill**: split a long prompt into chunks (e.g. a few hundred to a few thousand tokens) and interleave each chunk with ongoing decode steps, trading a slightly later TTFT for smoother ITL. Another approach is **prefill/decode disaggregation**: separate GPU pools for each phase, with KV transferred between them. Both are design options; consult your engine's docs for exact knobs.

### Code: `code/continuous_batching_sim.py`
A toy simulator (time = decode steps; prefill charged as a few steps). Heavy-tailed output lengths, Poisson arrivals. When I ran it on a CPU (seed 0, defaults) it printed roughly: static ≈ 3.4 tokens/step and 22% slot utilisation vs continuous ≈ 8.9 tokens/step and 62%, with median latency falling from ~2900 to ~420 steps. That is a **toy-model** result illustrating the *direction*, not a real engine number.

---

## Lesson 8: PagedAttention: virtual memory for the KV cache

### Intuition
Before paging, an engine had to guess each request's final length, so it **reserved a contiguous max-length slab** per request. Three kinds of waste: *reservation* (space for tokens never generated), *internal fragmentation* (slab larger than needed), and *external fragmentation* (free gaps too small to use). The paper *Efficient Memory Management for Large Language Model Serving with PagedAttention* (the vLLM paper) borrowed the OS idea of **paging**: carve KV memory into fixed-size **blocks** (e.g. 16 tokens), give each sequence a **block table** (logical block → physical block), and allocate on demand.

### Diagram

```
 NAIVE: contiguous reservation (max_len = 2048)          PAGED: block size 16 tokens
 seq A (actual 100):  [██████··········································] 95% wasted   Physical blocks:  [0][1][2][3][4][5][6][7]...
 seq B (actual 500):  [██████████████████████··························]                    A's table: L0→P7, L1→P2, ... (non-contiguous OK)
 seq C (actual 40):   [██·············································]                    B's table: L0→P0, L1→P5, ...
 → few sequences fit                                                                         free list: P1, P3, P4 ...
                                                                                             waste ≤ 15 tokens per sequence (last block)
```

### The kernel consequence
The attention kernel can no longer assume K and V are contiguous: for each token position it must look up `block_table[pos / block_size]` to find the physical block, then index within it. That extra indirection is why PagedAttention required custom attention kernels (this is a good entry point into attention-kernel work in later modules).

### Bonus: sharing
Two requests with the same system prompt can point their block tables at the **same physical blocks** (reference-counted). A block that is shared must be copied before one owner writes into it (**copy-on-write**). Parallel sampling / beam search benefit similarly.

### Worked numbers
Capacity 16,384 token-slots (1024 blocks × 16). With reservation at max_len = 2048: 8 sequences. With paging and a realistic skew of lengths (script uses a lognormal; median ~245 tokens): ~47 sequences when I ran it, ~2% internal fragmentation. And 50 forks of a 160-token prompt use 10 blocks instead of 510. (Toy numbers from `code/paged_kv_allocator.py`, illustrating the mechanism.)

### What happens when blocks run out?
Engines must **preempt**: either swap some sequence's blocks to host memory, or drop them and **recompute** the KV later (re-prefill). Both cost latency; this is why admission control (Lesson 10) matters.

---

## Lesson 9: Latency metrics

### Definitions (memorise)

| Metric | Definition | Dominated by | User feel |
|---|---|---|---|
| **TTFT** (time to first token) | request arrival → first output token | queueing + prefill (+ network) | "how long until it starts typing" |
| **ITL** (inter-token latency) | gap between consecutive output tokens | decode step time | smoothness of streaming |
| **TPOT** (time per output token) | (E2E latency − TTFT) / (output tokens − 1); the average ITL | decode | often used interchangeably with ITL; know which one your tool reports |
| **E2E latency** | arrival → last token | TTFT + (N−1)·ITL | total wait |
| **Throughput** | total tokens/s (or requests/s) across all users | batch size, hardware | cost efficiency |
| **Goodput** | throughput of requests that met their SLO | everything | what you really sell |
| **Percentiles** (p50/p95/p99) | the value below which that % of requests fall | tails: queueing, prefill stalls | worst-case experience |

**Formula:** `E2E ≈ TTFT + (output_tokens − 1) × ITL`.

Worked: TTFT 0.4 s, ITL 25 ms, 300 output tokens ⇒ `0.4 + 299×0.025 = 7.9 s`. Streaming reading speed is often cited around ~5-10 tokens/s for human reading (varies), so ITL below ~100 ms already feels fast for chat; agentic/batch workloads care about E2E and throughput instead.

### The fundamental tradeoff

```
         higher batch size / more concurrency
  throughput  ▲ (cost per token ▼)          ITL ▲ (worse per-user speed)     TTFT ▲ (queueing)
```
Always quote metrics **with** the load level (concurrency or QPS), input/output lengths and percentile. "1000 tok/s" is meaningless without them.

### Little's Law (your planning friend)
`concurrency = arrival_rate × time_in_system`. If 20 requests/s arrive and each takes 8 s end to end, you must hold **160 sequences** in flight (and 160 KV caches).

### Measuring honestly
Count tokens with the model's tokenizer (not words); separate warm-up; use realistic length distributions (heavy-tailed); measure with open-loop arrivals (requests arrive on a schedule regardless of completions) as well as closed-loop (N clients each wait for completion), because closed-loop hides queueing delay.

---

## Lesson 10: Capacity planning, worked examples

### Procedure

```
 1. Fit?        weights + KV(concurrency × avg context) + workspace ≤ GPU memory (× TP GPUs)
 2. Decode      pick B so step time ≤ ITL SLO  → decode tok/s per GPU = B / t_step
 3. Prefill     tok/s per GPU ≈ MFU × peak_FLOPs / (2N)       (MFU = fraction of peak achieved)
 4. Demand      decode GPU-sec/s = QPS × out_tokens / decode_tok/s ;  prefill likewise
 5. Headroom    divide by target utilisation (e.g. 0.6-0.7) for bursts; load-test to validate
```

### Example A: chat service on Llama-3-8B, FP16, 80 GB H100-class GPUs
Workload: 20 req/s, 1000 input tokens, 300 output tokens, ITL SLO 50 ms. Assumptions (illustrative, tune them!): 65% of peak bandwidth achieved in decode, 40% MFU in prefill, 90% of memory usable.

```
avg cached ctx while decoding   = 1000 + 300/2 = 1150 tokens
KV budget                       = 72 − 16.06 − 2 ≈ 53.9 GB ; per seq 1150×131,072 B = 0.151 GB
memory-limited concurrency      ≈ 357 sequences/GPU
decode step at B≈357            : bytes ≈ 16.06 + 357×0.151 ≈ 69.9 GB ; BW_eff = 0.65×3.35e12 = 2.18e12
                                  t_step ≈ 32 ms  (≤ 50 ms SLO OK)  → ~11,100 decode tok/s/GPU
prefill tok/s/GPU               = 0.40 × 989e12 / 16.06e9 ≈ 24,600
demand: decode  20×300 = 6,000 tok/s  → 0.54 GPU
        prefill 20×1000 = 20,000 tok/s → 0.81 GPU
total ≈ 1.35 GPU-equivalents → /0.7 headroom ≈ 1.9 → provision 2 GPUs
```
Insight: **prefill, not decode, dominates here** because prompts are long relative to outputs. Caching shared prefixes would cut the prefill term. (`python3 code/capacity_planner.py` reproduces this.)
Caveat: Little's law check: 20 req/s × (say) 8 s in system = 160 concurrent, far below 357, so memory is not binding; the model is optimistic about batch efficiency, which is why you load-test.

### Example B: Llama-3-70B FP16 across tensor-parallel GPUs
*Tensor parallelism (TP)* splits each weight matrix across GPUs; each GPU does a slice and they exchange partial results with an all-reduce after (roughly) each attention block and each MLP block.

```
weights 141 GB  → TP=2 gives 70.6 GB/GPU : leaves ~1.4 GB of the 72 GB budget → unusable.
TP=4 : 35.3 GB weights/GPU ; KV 320 KiB/token spread over GPUs (8 KV heads / 4 = 2 per GPU)
       free per GPU ≈ 72 − 35.3 − 2 = 34.7 GB → total KV ≈ 139 GB → ~ 139e9/327,680 ≈ 424k tokens
       ≈ 100 sequences of 4096 tokens
batch-1 upper bound: 35.3e9 / 3.35e12 = 10.5 ms/step → ≲ 95 tok/s per sequence
                     (plus all-reduce time per layer: depends on interconnect; real value lower)
FP8 weights: halve bytes → TP=2 becomes feasible (35 GB/GPU, same 10.5 ms bound as FP16 at TP=4); FP8 at TP=4 would be ~5.3 ms (≲190 tok/s), before all-reduce cost.
```

### Example C: "do I need a bigger GPU or more GPUs?"
* TTFT too high and GPU compute-saturated ⇒ more prefill capacity (more GPUs, chunked prefill, disaggregation, prefix caching, quantised compute).
* ITL too high ⇒ lower batch/concurrency cap, quantise weights/KV (fewer bytes), faster-bandwidth GPU, or TP (splits bytes across GPUs' bandwidth).
* Throughput fine but out-of-memory/preemptions ⇒ KV is the limit: GQA models, FP8 KV, more memory.

### Admission control
When load exceeds capacity, queue (TTFT grows without bound) or reject early (HTTP 429-style). Decide deliberately.

---

## Lesson 11: Where to go next

How this module connects to the rest of the track (names are topics, check the other modules' folders for exact content):
* **GEMM / cuBLAS / CUTLASS modules**: prefill is GEMM-bound; decode's skinny GEMMs are why small-M GEMM tuning and split-K matter.
* **Attention kernels (FlashAttention-style)**: prefill attention is compute/IO-bound; decode attention is a bandwidth problem over the KV cache; paged variants add indirection.
* **Quantisation**: reduces bytes ⇒ speeds decode directly.
* **Profiling (Nsight Systems/Compute)**: verify that your decode kernels hit the bandwidth numbers predicted here.
* Also useful repo example: `011-Unified-Memory` (host/device memory movement, related to KV swapping).

### Papers and references (exact titles; look them up)
* *Attention Is All You Need*
* *Fast Transformer Decoding: One Write-Head is All You Need* (MQA)
* *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints*
* *Orca: A Distributed Serving System for Transformer-Based Generative Models*
* *Efficient Memory Management for Large Language Model Serving with PagedAttention*
* *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*
* Engine documentation: the vLLM, SGLang and TensorRT-LLM project docs (find on their official sites; I deliberately give no URLs).
* GPU spec: NVIDIA's published datasheets for your GPU (peak bandwidth, peak FLOPs; note FLOPs with/without sparsity!).

### API-name caution
The only CUDA runtime calls used are standard (`cudaMalloc`, `cudaMemcpy`, `cudaMemcpyAsync`, `cudaEventCreate/Record/Synchronize/ElapsedTime`, `cudaGetErrorString`, `__shfl_down_sync`, `__half22float2`). If any fails to compile on your toolkit, check the CUDA Runtime API docs rather than trusting me.

---

## Files in this module

| File | Purpose |
|---|---|
| `code/kv_cache_calculator.py` | KV and weight memory math for 3 model configs |
| `code/roofline_decode.py` | Decode step time vs batch size under a roofline model |
| `code/continuous_batching_sim.py` | Static vs continuous batching toy simulator |
| `code/paged_kv_allocator.py` | Block-table allocator with ref-counted prefix sharing |
| `code/capacity_planner.py` | GPU count estimate from QPS and SLO |
| `code/decode_gemv_bandwidth.cu` | Memory-bound GEMV bandwidth demo (untested CUDA) |
| `exercises.md` | 10 graded exercises + quiz |
| `cheatsheet.md` | One-page facts |
