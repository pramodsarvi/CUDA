# Exercises: Module 32 (code is untested on GPU; CPU scripts were sanity-run)

## 1. Warm-up: size the KV cache
Edit `code/kv_cache_math.py` to add a model with 40 layers, 40 KV heads (no GQA), head_dim 128. Compute KV bytes per token and compare with the 8B-like config.
**Expected:** 2x40x40x128x2 = 819,200 bytes (~800 KiB/token), ~6.25x larger than 128 KiB. **Hint:** the formula is in Lesson 1.

## 2. Warm-up: decode floor
Using bandwidth 1 TB/s and a 14 GB weight set, what is the batch-1 tokens/s upper bound? What changes with 4-bit weights (about a quarter of the bytes)?
**Expected:** 14 ms/token -> ~71 tok/s; with 4-bit about 3.5 GB -> 3.5 ms -> ~286 tok/s (ignoring KV and dequant overhead).

## 3. Core: break and fix prefix caching
In `paged_allocator.py`, add a third request whose prompt differs from the system prompt only in its first token. Predict hits/misses, then verify. Then change the hash to ignore `parent` and show which wrong sharing can occur.
**Expected:** with the parent chain the whole prefix misses; without it, blocks with equal tokens but different history would be wrongly shared. **Hint:** feed two prompts that have the same second block but different first blocks.

## 4. Core: eviction
Create a manager with 6 blocks, run three different 8-token prompts (block size 4) with release between each, then re-run the first prompt. Predict whether it hits.
**Expected:** it depends on LRU: 3 prompts x 2 blocks fill the pool, so the first prompt still hits if nothing needed eviction. Add a fourth and watch the oldest evicted. Add print statements for evictions.

## 5. Core: scheduler sweep
In `scheduler_sim.py`, sweep `budget` over 128, 256, 512, 1024, 2048 and print ITL p99 and long-prompt TTFT. Plot or tabulate.
**Expected:** a monotone trade-off: bigger budget -> larger ITL spikes, lower long-prompt TTFT. **Stretch within this:** add a second long prompt arriving at step 8 and compare FCFS vs shortest-remaining-first for prefill chunks.

## 6. Core: speculative decoding economics
Using `speculative_sim.py`, find for alpha in {0.6, 0.8} and c in {0.02, 0.1, 0.3} the best gamma in 1..10. Explain why the best gamma shrinks as c grows.
**Expected:** larger c makes each extra draft token expensive, so optimum gamma drops; low alpha saturates early. **Hint:** speedup = E[tokens]/(gamma*c+1).

## 7. Stretch: structured output
Extend `json_fsm_mask.py` to a grammar `{"n": <digit>}` where digit is 0-9 and add a second key. Show that sampled output is always valid, then measure how often an *unconstrained* random sampler gets valid text.
**Expected:** constrained 100 percent; unconstrained essentially 0 percent over a character vocab.

## 8. Stretch: GPU mask kernel
Build `code/mask_logits.cu`. Then (a) time it with CUDA events for B in {1, 32, 256}, (b) compute achieved GB/s against your GPU's peak, (c) try `uint4` vectorized loads of the mask.
**Expected:** memory-bound; achieved bandwidth rises with B because small launches are latency-dominated. Report numbers from your own GPU; none are given here.

## 9. Stretch: real benchmark (needs a GPU and an engine)
Serve a small model with vLLM or SGLang (follow current docs). Run `load_test.py` at rates 1, 2, 4, 8, 16 req/s. Plot p99 TTFT and goodput vs rate. Find the knee. Repeat with prefix-sharing prompts (modify the generator) and chunked prefill on/off.
**Expected:** latency flat then sharply rising past capacity; goodput peaks then collapses. Verify Little's law at each rate.

## 10. Stretch: capacity plan
Design a deployment for 200 concurrent users, mean 3k-token context, 8B-like model, 80 GB GPUs. Give GPU count under fp16 KV and under FP8 KV, and state assumptions.
**Expected:** 3k tokens x 128 KiB = 384 MiB/user -> 75 GiB for 200 users; ~56 GB free per GPU -> 2 GPUs with fp16 KV (75 GiB is ~80 GB, vs ~56 GB free per GPU), 1 GPU with 8-bit KV (~37.5 GB) but then check decode step time and throughput targets.

---

## Self-check quiz
1. What are the two phases of LLM inference, and which is memory-bound at small batch?
2. Why does batching decode requests increase throughput almost for free?
3. Formula for KV bytes per token?
4. What problem does paging solve, and what is the maximum waste per request?
5. Why must a prefix-cache block hash include the parent hash?
6. What does chunked prefill trade away to gain what?
7. Why can speculative decoding hurt at high load?
8. Expected tokens per target pass for alpha=0.5, gamma=2?
9. Why is open-loop load generation preferred?
10. Difference between throughput and goodput?

### Answers
1. Prefill (compute-bound) and decode (memory-bound at small batch).
2. Weights are read from HBM once per step regardless of batch size, so each added sequence adds mainly its own KV reads.
3. 2 x layers x kv_heads x head_dim x bytes per element.
4. Fragmentation from contiguous max-length reservations; under one block (block_size - 1 tokens) per request.
5. Same tokens after different history produce different KV; the chain ensures only identical full prefixes match.
6. It slows the long prompt's own TTFT to keep other users' inter-token latency smooth and the GPU busy.
7. At large batch the verification pass is compute-bound, so extra drafted tokens cost real compute and rejected ones are wasted.
8. (1 - 0.5^3)/(1 - 0.5) = 1.75.
9. Closed-loop clients slow down when the server does, hiding queueing and overload (coordinated omission).
10. Throughput counts all tokens; goodput counts only requests that met their latency SLOs.
