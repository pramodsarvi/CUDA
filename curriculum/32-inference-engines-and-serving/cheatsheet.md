# Cheatsheet: Inference Engines and Serving

**Phases:** prefill = parallel over prompt, compute-bound, sets TTFT. Decode = 1 token/step/request, memory-bound, sets TPOT/ITL.

**KV bytes/token** = 2 x layers x kv_heads x head_dim x dtype_bytes. (Llama-3-8B-like fp16: 128 KiB.)

**Decode step floor** = (weight bytes + KV bytes read) / HBM bandwidth. Linear-layer intensity ~ B FLOP/byte (fp16), ridge ~ hundreds -> batch hard.

**Continuous batching:** re-form batch every iteration (Orca). **Paged KV:** fixed blocks + block table; waste < 1 block/request (vLLM paper).

**Prefix caching:** hash(parent_hash, block_tokens) for full blocks (vLLM-style) or radix tree (SGLang). Stable text first, variable last. Only full blocks shareable in hash design.

**Chunked prefill:** per-step token budget; decodes first, remaining budget to prefill chunks. Smooth ITL, higher long-prompt TTFT.

**Disaggregation:** separate prefill and decode pools, transfer KV. Removes interference, adds transfer cost.

**Structured output:** automaton state -> token mask -> logits = -inf where illegal -> sample. Cost is CPU mask computation, not the GPU apply.

**Speculative decoding:** accept w.p. min(1, p/q); on reject sample from norm(max(0,p-q)); lossless.
E[tokens/pass] = (1 - a^(g+1))/(1 - a); speedup ~ E / (g*c + 1). Helps at low/medium load; can hurt when compute-bound.
Variants: draft model, n-gram lookup, Medusa heads (tree), EAGLE (feature-level draft).

**Benchmarking:** open-loop Poisson arrivals; sweep rate; realistic lengths; warm up; report p50/p95/p99 TTFT and TPOT, goodput under SLO; disclose prefix reuse, hardware, versions, flags. Little: concurrency = rate x latency.

**Engines:** vLLM (general, paged), SGLang (radix, structured, agents), TensorRT-LLM (NVIDIA max perf, build step), llama.cpp (local/edge, GGUF), Triton Inference Server (multi-model framework with backends), Dynamo (distributed, disaggregation, KV-aware routing).

**Parallelism:** TP (latency, needs NVLink), PP (throughput, bubbles), EP (MoE), replicas (scale-out).

**Honesty reminder:** numbers in this module are formulas or illustrative; measure your own.
