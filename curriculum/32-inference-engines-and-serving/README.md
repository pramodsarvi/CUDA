# Module 32: Inference Engines and Serving

> **Honesty note.** Nothing in this module was compiled or run on a GPU while writing it. The pure-Python files in `code/` were executed on a CPU for syntax and logic checks only. `mask_logits.cu` and `load_test.py` are untested here (the `.cu` needs `nvcc`, the load tester needs a live server). Each lesson says what you should expect to see. All hardware numbers are **illustrative** or come from formulas with inputs you set. Engine flags and APIs change quickly; where a name is not certain it is marked "check the docs".

## Goal
By the end you can explain and reason about how an LLM is served at scale. That covers the KV cache, continuous batching, paged memory, prefix caching, chunked prefill, speculative decoding, constrained output, and honest benchmarking. You will also know how vLLM, SGLang, TensorRT-LLM, llama.cpp and Triton/Dynamo differ, and which to pick.

## Prerequisites
- Repo examples `001`-`017`. Most useful: `001` (kernel launch), `014-Matrix-Transpose` (memory-bound kernels, coalescing), `016-Stream-Compaction` (scan and gather patterns), `015-Bitonic-Sort` (top-k and sampling relatives).
- Basic Python. Having seen a transformer diagram helps, but Lesson 1 recaps what you need.
- Earlier curriculum modules on GEMM and attention kernels help. This module treats them as black boxes: "the kernel costs X bytes and Y FLOPs".
- A GPU is optional. Lessons 1-9 run on CPU except that Lesson 7's `mask_logits.cu` needs `nvcc` and a GPU, and Lesson 9's `load_test.py` needs a running server.

## Time estimate
About 25-35 hours: reading 10 h, code 8 h, exercises 10 h, optional engine installs and benchmarks 5+ h.

## Lesson list
1. What inference is: prefill vs decode, and the KV cache
2. Cost models: compute-bound vs memory-bound, the roofline for serving
3. Batching: static, dynamic, continuous (in-flight)
4. PagedAttention and KV memory management
5. Prefix caching (hash chains and radix trees)
6. Scheduler design and chunked prefill
7. Structured output and constrained decoding
8. Speculative decoding: draft model, Medusa, EAGLE
9. Benchmarking methodology and load testing
10. The engine landscape: vLLM, SGLang, TensorRT-LLM, llama.cpp, Triton Inference Server, Dynamo
11. Putting it together: a capacity-planning recipe

Code files: `kv_cache_math.py` (L1-2), `paged_allocator.py` (L4-5), `scheduler_sim.py` (L3, L6), `json_fsm_mask.py` + `mask_logits.cu` (L7), `speculative_sim.py` (L8), `load_test.py` (L9).

---

## Lesson 1: Prefill, decode and the KV cache

### Intuition
An LLM generates text one token at a time. Each new token depends on all earlier tokens. Re-reading the whole text through the entire network for every new token would be wasteful. Inside each attention layer, every earlier token contributes a **key (K)** vector and a **value (V)** vector. These never change once computed (the model is causal: a token only looks backward). So we **cache** them: the **KV cache**.

Serving therefore has two phases:
- **Prefill**: process the whole prompt at once. Many tokens in parallel, so big matrix-matrix multiplies (GEMMs).
- **Decode**: produce one token per step per request. Each step reads all weights and the whole KV cache for one new token. Matrix-vector-like, tiny arithmetic per byte moved.

```
 Prompt: "Explain CUDA warps"          Output tokens generated one by one
 +--------------------------+        +-----+  +-----+  +-----+
 | PREFILL (parallel)       |  --->  | t1  |->| t2  |->| t3  | ...  DECODE (serial)
 | all prompt tokens at once|        +-----+  +-----+  +-----+
 | writes K,V for each token|          each step: read weights + read KV cache,
 +--------------------------+                     append 1 new K,V
   time to first token (TTFT)           time per output token (TPOT / ITL)
```

### Vocabulary (defined when first used)
| Term | Meaning |
|---|---|
| Token | A chunk of text (word piece) the model reads/writes. |
| TTFT | Time To First Token: request arrival to first output token. Dominated by queueing + prefill. |
| TPOT / ITL | Time Per Output Token / Inter-Token Latency: gap between successive tokens. Dominated by decode step time. |
| GQA | Grouped-Query Attention: many query heads share fewer K/V heads, shrinking the KV cache. |
| Throughput | Total tokens per second across all users. |
| Goodput | Throughput of requests that met their latency targets (SLOs). |

### Cost model: KV cache size
```
KV bytes per token = 2 (K and V) x layers x kv_heads x head_dim x bytes_per_element
```
Worked example, a Llama-3-8B-like config (32 layers, 8 KV heads, head_dim 128, fp16 = 2 bytes; check the model's `config.json`):

`2 x 32 x 8 x 128 x 2 = 131,072 bytes = 128 KiB per token.`

A 4,096-token conversation = 512 MiB. 100 such conversations = 50 GiB. The weights are only about 16 GB (8B params x 2 bytes), so **at scale the KV cache, not the weights, fills GPU memory**. Without GQA (say 32 KV heads) it would be 4x larger.

> **What the hardware does:** each decode step, every SM streams K and V of every cached token from HBM (the GPU's main memory) through the attention kernel. The tensor cores sit mostly idle waiting for memory.

Run `python3 code/kv_cache_math.py` to see sizes and bounds for your own GPU numbers.

---

## Lesson 2: Compute-bound vs memory-bound (the serving roofline)

### Intuition
A GPU can do FLOPs at a peak rate and move bytes at a peak bandwidth. The ratio is the **ridge point** (FLOPs per byte). A kernel whose **arithmetic intensity** (FLOPs per byte moved) is below the ridge is **memory-bound**; above it, **compute-bound**. You met this with the transpose kernel (`014`).

```
 perf
  ^            ____________ compute roof (peak FLOPs)
  |          /
  |        /   <- memory roof: slope = bandwidth
  |      /
  |    /   decode (batch 1)        prefill (long prompt)
  |  /        *                          *
  +--------------------------------------------> arithmetic intensity (FLOP/byte)
```

### The math for a linear layer
Weight matrix W of shape [d_in, d_out], batch of B tokens, 2-byte weights:
- FLOPs = 2 x B x d_in x d_out
- Bytes read (weights dominate when B is small) = 2 x d_in x d_out
- Intensity ~ **B FLOPs per byte** (for fp16). Quantizing weights to 1 byte doubles it.

Illustrative GPU: 1000 TFLOP/s fp16, 2 TB/s => ridge ~ 500 FLOP/byte. So decode with B=1..64 is deep in memory-bound territory; you need hundreds of tokens per step to saturate compute. **This is the entire reason batching matters.**

### Decode step lower bound
`step_time >= (weight_bytes + sum over sequences of KV bytes) / bandwidth`.
Example (inputs: 16 GB weights, 2 TB/s): batch-1 floor = 16 / 2000 = 8 ms/token = 125 tok/s per user at best. Batch 32 at 4k context adds 32 x 4096 x 128 KiB = 16 GiB of KV reads, so the floor roughly doubles to ~16.6 ms while serving 32 users: about 1,900 tok/s aggregate (the script prints it). Real kernels do not reach the roof; treat these as upper bounds.

### Implications
| Phase | Bound by | Tuning lever |
|---|---|---|
| Prefill | compute (FLOPs) | fast GEMMs, FP8, tensor parallel, chunking |
| Decode | memory bandwidth | bigger batch, quantized weights/KV, speculative decoding, GQA/MLA |
| Whole system | memory capacity (KV) | paging, prefix sharing, KV quantization, offload |

---

## Lesson 3: Batching, from static to continuous

### Intuition
Because decode is memory-bound, running many requests in the same step is nearly free: the weights are read once for all of them. The question is how to form the batch.

```
STATIC batching (wait for the slowest):
 req A |#########|........ idle
 req B |####|............. idle        GPU slots wasted after short requests finish
 req C |###############|
        ^ batch starts together, ends together

CONTINUOUS (iteration-level) batching:
 req A |#########|  req D joins here --> |#####|
 req B |####|  req E joins -> |#########|
 req C |###############|
        the batch is re-formed EVERY decode step
```
Continuous batching (from the Orca paper, "Orca: A Distributed Serving System for Transformer-Based Generative Models") schedules at **iteration** granularity: after each step finished requests leave and waiting ones join. All modern engines do this.

### Cost model
With mean output length L and variance, static batching wastes about `1 - E[L]/E[max L in batch]` of slots. If lengths vary 10x inside a batch, utilization can fall below 30 percent (formula only; measure your own workload). Continuous batching removes most of that waste.

### What mixing looks like in one step
One forward pass takes a flat list of tokens: 1 token per running decode request, plus some prompt tokens from requests in prefill. Attention kernels use per-request lengths and block tables ("varlen" attention); the GEMMs just see one tall matrix of tokens. This flattening is why chunked prefill (Lesson 6) is natural.

Code: `scheduler_sim.py` models this loop.

---

## Lesson 4: PagedAttention and KV memory management

### Intuition
Early servers reserved one contiguous slab per request for the maximum possible length. Most was never used (**internal fragmentation**), and gaps between slabs were unusable (**external fragmentation**). The vLLM paper, "Efficient Memory Management for Large Language Model Serving with PagedAttention", applies the OS idea of **virtual memory paging**: split KV into fixed-size **blocks** (e.g. 16 tokens) kept anywhere in memory, with a per-request **block table** mapping logical position to physical block.

```
 Logical KV of request R1 (tokens 0..47):  [blk0][blk1][blk2]
 Block table R1:                            [ 7 ]  [ 2 ]  [ 9 ]
                                              |      |      |
 Physical GPU memory pool:  0 1 [2] 3 4 5 6 [7] 8 [9] 10 ...
                             other requests use the rest
 Contiguous alloc: reserve max_len up front -> big unused tail
 Paged alloc:      grab a new block only when the last one fills -> waste < 1 block/request
```

### Cost model
Waste per request: contiguous = (max_len - actual_len) tokens; paged <= block_size - 1 tokens. For max_len 4096, actual 700, block 16: 3,396 vs at most 15 tokens wasted. At 128 KiB per token that is ~425 MiB vs under 2 MiB per request, which directly becomes more concurrent requests.

Cost of paging: the attention kernel must follow block tables (indirect loads). Block size trades fragmentation against kernel efficiency and metadata. Smaller blocks waste less; bigger blocks give more contiguous loads. Typical engine defaults sit around 16 or 32 tokens (check your engine's docs).

### Other mechanics
- **Copy-on-write** when several continuations share a block (beam search, parallel sampling).
- **Preemption**: if blocks run out, the scheduler pauses a request and either **recomputes** its KV later or **swaps** it to CPU memory.
- **KV quantization** (e.g. FP8 KV) shrinks per-token bytes; accuracy impact depends on the model and must be measured.

Code: `paged_allocator.py` implements a block manager with refcounts and LRU eviction.

---

## Lesson 5: Prefix caching

### Intuition
Many requests start with the same tokens: a system prompt, few-shot examples, a document, or the previous chat turns. The KV for an identical prefix is identical (same tokens, same positions), so compute it once and reuse. This turns prefill for the shared part into zero compute.

```
 Req1: [SYSTEM PROMPT ........][user A]      ---+
 Req2: [SYSTEM PROMPT ........][user B]         |  shared blocks computed once,
 Req3: [SYSTEM PROMPT ........][user C]      ---+  refcount = 3
                  ^-- cache hit: skip prefill for these blocks
```

### Two designs
| Design | Idea | Used by (check current docs) |
|---|---|---|
| **Hash-chained blocks** | Hash of block i = hash(hash of block i-1, tokens in block i). Look up each full block in a hash table. | vLLM automatic prefix caching |
| **Radix tree** | Tree over token sequences; walk the tree to find the longest matching prefix; evict leaves LRU. | SGLang "RadixAttention" (paper: "SGLang: Efficient Execution of Structured Language Model Programs") |

Only **full blocks** can be hash-shared, so a prefix is reusable at block granularity. The hash must include the parent so the same tokens at different positions or after different history do not collide. Real engines may also include extras in the hash (LoRA id, multimodal input ids).

### Cost model
If a fraction h of prompt tokens hits the cache, prefill compute falls to about (1-h). Example: 2,000-token system prompt + 100-token question: h = 2000/2100 = 95 percent, so prefill FLOPs drop roughly 20x for that request and TTFT drops in proportion (queueing aside). The price is memory: cached blocks occupy KV space until evicted, competing with running requests.

### Pitfalls
- Any difference early in the prompt (timestamps, request ids!) destroys the hit rate. Put stable text first, variable text last.
- Cache-aware routing: with many replicas, send same-prefix requests to the same replica or the cache is split.
- Security: cache timing can leak whether a prefix was seen; multi-tenant deployments may isolate caches per tenant.

Code: `paged_allocator.py` self-test shows two prompts sharing 3 blocks, and a hit after both finished.

---

## Lesson 6: Scheduler design and chunked prefill

### The scheduler's job
Each iteration it picks which requests run, and how many tokens each contributes, under limits:
- **token budget** per step (e.g. `max_num_batched_tokens` in vLLM; check name in your version),
- **max concurrent sequences**,
- **free KV blocks**.

Policy sketch (similar in spirit across engines):
```
each step:
  1. keep all running decode requests (1 token each); if KV blocks short -> preempt newest
  2. remaining budget -> admit waiting requests / continue partial prefills
  3. build flat token batch + block tables, launch one forward pass
  4. sample, append, retire finished requests, free their blocks
```
Ordering policies: FCFS (fair, head-of-line blocking), shortest-job-first (better mean latency, can starve), priority/SLO-aware.

### The problem chunked prefill solves
A long prompt (say 8,000 tokens) prefilled in one step makes that step very slow. Every running decode stream stalls, so users see a latency spike (ITL jitter).

```
Without chunking:  step: [ 8000 prefill tokens + 16 decodes ] -> ~hundreds of ms stall
With chunking (budget 512): 
  step1 [496 prefill + 16 decodes] step2 [496 + 16] ... ~16 steps, each short
  decodes keep ticking every step
```
Trade-off: the long prompt's own TTFT rises (more steps, each also carrying decodes), but everyone else's ITL stays smooth, and the GPU stays busy mixing compute-bound prefill tokens with memory-bound decodes (a good fit for the roofline: prefill uses compute while decode waits on memory).

### Cost model (what `scheduler_sim.py` uses)
`step_time = FIXED + PER_TOKEN x tokens_in_step` with illustrative FIXED = 8 ms and PER_TOKEN = 0.05 ms. Unchunked: 8 + 0.05 x 8016 = ~409 ms stall. Chunked at 512: ~34 ms steps. Expected script output: ITL max about 409 ms vs about 34 ms, long-prompt TTFT about 409 ms vs about 550 ms. These constants are made up to show shape, not to predict any GPU.

### Alternative: disaggregated prefill/decode
Run prefill and decode on separate GPU pools and transfer the KV cache between them, so each can be tuned independently (different batch sizes, parallelism). It removes interference but adds KV transfer cost and complexity. NVIDIA Dynamo and several open engines pursue this; consult their docs for current status.

---

## Lesson 7: Structured output and constrained decoding

### Intuition
To force JSON or a grammar, do not hope the model complies. At every step, compute which tokens are **legal** given what has been generated so far, and set all other logits to minus infinity before sampling. Then invalid output is impossible by construction.

```
 logits (vocab 128k) ----> [ x MASK from grammar state ] ----> softmax ----> sample
                              ^ allowed? bit per token
 grammar state machine: after '{"ok":' only 't' or 'f' tokens are legal
```

### Machinery
1. Compile the schema/regex/grammar into an automaton (FSM for regex, pushdown automaton for context-free grammar such as full JSON).
2. Because tokens are multi-character, precompute for each automaton state which vocabulary tokens keep the output valid. This is the expensive part, so engines cache or compile it ahead (libraries such as Outlines, XGrammar and llguidance do this; check their docs for current APIs).
3. Each step: look up the state's mask (a bitmask of vocab/32 words), apply to logits on GPU, sample, advance the automaton on the CPU.

### Cost model
Mask applied to V = 128,256 logits per request: one bit read per vocab entry plus a fp32 logit write is on the order of 0.5 MB of traffic per request per step, tiny next to a decode step. The real risk is **CPU-side mask computation latency** and overlapping it with the GPU forward pass. Constraining can also change output quality: the model may be forced down low-probability paths, and bad schemas can make it ramble inside legal strings.

### Code
- `json_fsm_mask.py`: char-level toy FSM; random "logits" always produce `{"ok":true}` or `{"ok":false}`.
- `mask_logits.cu`: GPU kernel applying a packed bitmask. Build with `nvcc -O2 -o mask_logits mask_logits.cu`. Expected output `PASS`. Grid is (ceil(V/256), batch); one thread per vocab entry; 32 tokens share one 32-bit mask word. Compare with `016-Stream-Compaction` where a predicate also decides which elements survive.

---

## Lesson 8: Speculative decoding

### Intuition
Decode is memory-bound: verifying 5 tokens in one forward pass costs almost the same as generating 1 (weights are read once either way). So guess several future tokens cheaply, then have the big **target** model check all guesses in one pass. Accept the matching prefix and keep going. With the proper acceptance rule the output distribution is **exactly** the target model's (papers: "Fast Inference from Transformers via Speculative Decoding" and "Accelerating Large Language Model Decoding with Speculative Sampling").

```
 draft model proposes gamma=4:   d1 d2 d3 d4          (cheap, sequential)
 target scores all in ONE pass:  p(d1) p(d2) p(d3) p(d4) + bonus position
 accept d1 d2 (ok), d3 rejected -> resample from residual -> emit d1 d2 d3'
 => 3 tokens for ~1 target pass
```

### Acceptance rule (per drafted token x)
Accept with probability min(1, p(x)/q(x)), where p is the target and q the draft probability. On rejection, sample from normalized max(0, p - q). `speculative_sim.py` checks that output frequencies match p.

### Cost model
With acceptance probability alpha per token (assumed independent) and gamma drafted tokens:
```
E[tokens per target pass] = (1 - alpha^(gamma+1)) / (1 - alpha)
speedup ~ E[tokens] / (gamma*c + 1)     c = draft step cost / target step cost
```
Worked: alpha = 0.7, gamma = 4: E = (1 - 0.7^5)/0.3 = 2.77 tokens/pass. With c = 0.05: cost 1.2, speedup about 2.3x (script agrees). With alpha = 0.5 the benefit saturates near 2 tokens/pass no matter how big gamma is. Important caveat: the gain assumes spare compute at the verification step. At large batch sizes decode becomes compute-bound and speculation can *hurt* throughput. It is a **latency** tool for low/medium load.

### Variants
| Method | Draft source | Notes |
|---|---|---|
| Draft model | Small separate LM from the same family | Needs a compatible tokenizer; extra memory. |
| n-gram / prompt lookup | Copy continuations from the prompt | No model; great for summarization, code edits, RAG. |
| Medusa | Extra lightweight heads on the target's last hidden state predict tokens at offsets +1, +2, ... | Needs head training; verifies a **tree** of candidates (paper: "Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads"). |
| EAGLE | A small autoregressive head that predicts the next *hidden feature* (then token), conditioned on the target's features | The paper reports higher acceptance than Medusa-style heads; see "EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty" and its successors. Engines support it to varying degrees; check docs. |

Tree verification: instead of one chain, verify several candidates arranged as a tree using a **tree attention mask**, so one pass can accept the longest valid branch.

---

## Lesson 9: Benchmarking methodology and load testing

### Metrics
| Metric | Definition | Watch for |
|---|---|---|
| TTFT | arrival -> first token | queueing under load |
| TPOT / ITL | mean/individual gap between tokens | stalls from prefill interference |
| E2E latency | arrival -> last token | = TTFT + (n-1) x TPOT roughly |
| Throughput | output tokens/s across all requests | misleading alone |
| Goodput | requests/s meeting SLOs | what users feel |
| Percentiles | p50/p95/p99 | means hide tails |

### Rules of honest benchmarking
1. **Open-loop arrivals.** Closed-loop (N clients each wait for a reply) slows its own arrivals when the server is slow and hides overload ("coordinated omission"). Send requests on a schedule (Poisson at rate lambda) independent of responses. `load_test.py` does this.
2. **Sweep the rate** and plot latency vs throughput. The knee of the curve is the capacity; one number at one load means little.
3. **Realistic length distributions** for input and output; fixed lengths flatter the engine. Use recorded traces if you can.
4. **Warm up** (CUDA graphs, caches, JIT) and discard it; run long enough for steady state.
5. **Control prefix reuse**: random prompts defeat prefix caching; identical prompts make it look magical. Report which you used.
6. **Same everything else**: model, precision, GPU count, max context, sampling params, output length (force it with `ignore_eos`-style options where an engine supports them; check names).
7. **Measure client-side** and log errors/timeouts. Count failed requests against goodput.
8. Report GPU model, driver, engine version, flags, and the commit/seed.
9. Check quality: a faster quantized or speculative config must be validated on an eval, not just speed.

### Little's law sanity check
`concurrency = arrival_rate x latency`. If lambda = 4 req/s and mean E2E = 5 s, about 20 requests are in flight, so you need KV memory for 20 sequences. Use it to cross-check any run.

### Worked SLO example
SLO: TTFT <= 1 s and TPOT <= 50 ms. A request with TTFT 0.8 s and mean TPOT 60 ms **fails**. Goodput counts only passing requests, so an engine with higher raw tokens/s can have lower goodput.

### Using `load_test.py`
```
python3 load_test.py --url <your-server>/v1/completions --model <name> \
   --rate 4 --duration 30 --prompt-tokens 512 --max-tokens 128
```
The URL path and JSON fields follow the OpenAI-compatible API that vLLM and SGLang expose; verify yours. Existing tools to know by name (check their docs): the benchmarking scripts shipped with vLLM and SGLang, NVIDIA GenAI-Perf, and llama.cpp's `llama-bench` (which measures raw prompt/generation speed, not serving).

---

## Lesson 10: The engine landscape

| Engine | Strengths | Typical use | Learn by |
|---|---|---|---|
| **vLLM** | PagedAttention, continuous batching, prefix caching, broad model/hardware support, OpenAI-compatible server | General-purpose GPU serving | Read the scheduler and block manager sources |
| **SGLang** | RadixAttention, fast structured generation, frontend language for multi-call programs, strong on shared-prefix workloads | Agents, structured output, prefix-heavy loads | Read the radix cache code |
| **TensorRT-LLM** | NVIDIA-optimized kernels, FP8/FP4 on supporting GPUs, engine compilation, in-flight batching | Max performance on NVIDIA hardware with a build step | NVIDIA docs, example scripts |
| **llama.cpp** | C/C++, GGUF quantized formats, CPU/Apple Silicon/CUDA/Vulkan, minimal dependencies, partial GPU offload | Local, edge, laptops | Build it, run `llama-cli` / `llama-server` |
| **Triton Inference Server** | Model-serving framework: multiple backends, dynamic batching, ensembles, metrics. LLMs via the TensorRT-LLM or vLLM backends | Multi-model production serving | NVIDIA docs |
| **NVIDIA Dynamo** | Distributed LLM serving layer: disaggregated prefill/decode, KV-aware routing, KV offload tiers | Multi-node large deployments | NVIDIA docs/repo (check current state) |

Note: "Triton Inference Server" is unrelated to OpenAI's "Triton" GPU kernel language despite the name.

### Selection flow
```
Need to run on laptop/CPU/edge?  -> llama.cpp
Single/multi GPU, flexible, fast iteration?  -> vLLM or SGLang
Shared-prefix agents / heavy structured output?  -> SGLang (benchmark vs vLLM)
Squeeze NVIDIA hardware, accept build step?  -> TensorRT-LLM
Many models, enterprise ops, metrics, ensembles?  -> Triton (+ backend)
Multi-node, disaggregation, KV-aware routing?  -> Dynamo (or engine-native features)
```
These strengths shift version to version. Treat the table as a map for where to look, and benchmark your workload.

### Parallelism you will meet
- **Tensor parallel (TP)**: split each layer's matrices across GPUs; needs fast all-reduce (NVLink). Lowers per-token latency, helps fit big models.
- **Pipeline parallel (PP)**: split layers into stages; more throughput, bubbles.
- **Expert parallel (EP)**: for mixture-of-experts models.
- **Data parallel / replicas**: copies behind a router; scales throughput.

---

## Lesson 11: Capacity-planning recipe

1. Pick model + precision. Weights = params x bytes.
2. Compute KV per token (Lesson 1). Free KV memory = GPU memory x utilization fraction - weights - activations/overhead.
3. Max cached tokens = free KV / KV per token. Divide by mean sequence length for concurrency ceiling.
4. Decode floor per step from bandwidth (Lesson 2). Step time x output length ~ E2E latency per request at that batch size.
5. Throughput per GPU ~ batch / step time. Compare against required requests/s x output tokens.
6. Validate with an open-loop sweep (Lesson 9), then tune: chunk budget, max sequences, prefix caching, speculation (if low load), quantization (verify quality).
7. Add replicas/TP as needed; add a router with prefix affinity.

Worked: 80 GB GPU, 8B fp16, 0.9 utilization: 72 - 16 = 56 GB for KV => about 427k tokens (matches script) => about 104 concurrent 4k sequences. If you need 300 concurrent, you need 3 GPUs, or FP8 KV (about 2x), or shorter contexts.

---

## Where to go next
Read engine source after finishing this module: block manager, scheduler loop, sampler. Then write a toy end-to-end engine that composes `paged_allocator.py` and `scheduler_sim.py` with a tiny model. Related modules cover attention kernels, GEMM and quantization.

## Papers and references (by exact title; look them up)
- "Orca: A Distributed Serving System for Transformer-Based Generative Models"
- "Efficient Memory Management for Large Language Model Serving with PagedAttention"
- "SGLang: Efficient Execution of Structured Language Model Programs"
- "Fast Inference from Transformers via Speculative Decoding"
- "Accelerating Large Language Model Decoding with Speculative Sampling"
- "Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads"
- "EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty"
- "Sarathi-Serve" / chunked prefill: search "Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve"
- "DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving"
