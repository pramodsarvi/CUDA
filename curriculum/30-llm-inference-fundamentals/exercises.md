# Exercises: Module 30, LLM Inference Fundamentals

Code is untested on GPUs; Python scripts only use the standard library. Numbers you get from scripts are model outputs, not measurements.

## Warm-up

### Exercise 1: KV by hand (warm-up)
Mistral-7B-like config (check the real `config.json` yourself; assume here): 32 layers, 8 KV heads, head_dim 128. Compute KV bytes/token in FP16 and FP8, and the KV size of one 32,768-token sequence.
**Expected:** FP16 = 2·32·8·128·2 = 131,072 B (128 KiB); FP8 = 64 KiB; 32,768 tokens FP16 = 4.29 GB (4 GiB exactly).
**Hint:** the formula is in README Lesson 4. Then add the config to `MODELS` in `code/kv_cache_calculator.py` and confirm.

### Exercise 2: Batch-1 ceiling (warm-up)
A GPU has 2.0 TB/s bandwidth. Upper bound on single-sequence tokens/s for a 13B model in FP16 and in 4-bit?
**Expected:** 26 GB/2.0e12 = 13 ms → ~77 tok/s; 6.5 GB → 3.25 ms → ~308 tok/s (4-bit ignoring scale overhead, so slightly less).
**Hint:** tokens/s = BW / weight_bytes.

### Exercise 3: Intensity (warm-up)
For a weight matrix 4096×4096 FP16 and M tokens in the batch, write FLOPs, bytes (weights only) and intensity. At what M does intensity pass a ridge of 295?
**Expected:** FLOPs = 2·M·4096², bytes = 2·4096², intensity = M; M ≈ 295 (so roughly 300 tokens sharing one read to become compute-bound, ignoring KV and overheads).

## Core

### Exercise 4: Run and read the roofline (core)
Run `roofline_decode.py` with `--ctx 8192`, then `--ctx 512`. Describe how the per-sequence tok/s at B=64 changes and why.
**Expected:** longer context ⇒ larger KV term ⇒ lower tok/s at large B; at ctx 512 the curve stays near the weight-bound regime longer.
**Hint:** compare columns `bytes(GB)`; KV share = B·ctx·128 KiB. Note when bytes exceed 80 GB: that batch is infeasible on one GPU.

### Exercise 5: Measure the memory-bound kernel (core, needs a GPU)
Build `decode_gemv_bandwidth.cu`; run sizes 1024², 4096², 16384². Record GB/s. Then compute `weights_bytes / measured GB/s` for an 8 GB weight set to predict decode ms/token.
**Expected:** (reasoning, not a promise) small sizes underutilise the GPU and show lower GB/s; large sizes approach the copy bandwidth ballpark. GFLOP/s is a small fraction of peak.
**Hint:** if numbers look strange, check you are using Release flags (`-O3`) and that the GPU is not shared. Fix compile errors yourself; the file has never been built.

### Exercise 6: Little's law and memory (core)
Traffic: 12 req/s, each lives 10 s in the system, average context 1500 tokens, Llama-3-8B FP16 KV. How many concurrent sequences and how many GB of KV? Does it fit on an 80 GB GPU with weights (use 90% usable, 2 GB workspace)?
**Expected:** 120 sequences × 1500 × 131,072 B = 23.6 GB; free budget ≈ 53.9 GB ⇒ fits.

### Exercise 7: Reproduce the scheduling gain (core)
Run `continuous_batching_sim.py` with `--max-batch 4`, `8`, `32` and `--arrival-rate 0.1`, `0.5`. Tabulate utilisation. When does continuous batching stop helping?
**Expected:** (the default rate 0.25/step overloads small batches, so latencies there are queue-dominated; use a large `--max-batch` or low rate to see light load) at very low arrival rate there is little queueing, so both policies look similar; at high load continuous wins on utilisation and tail latency.
**Hint:** the gap is driven by variance in output length.

## Stretch

### Exercise 8: Add chunked prefill to the simulator (stretch)
Modify `run()` so a prefill is split into chunks of 512 tokens and one chunk is processed per step *alongside* the decode of running sequences, instead of stalling the loop. Compare ITL p99 and TTFT p50 before/after.
**Expected:** ITL tail improves (no giant stall) while TTFT for long prompts rises somewhat.
**Hint:** keep a `prefill_left` field on each request; a request enters `running` only when it reaches 0. Define ITL tracking by recording each step time per request.

### Exercise 9: Copy-on-write in the paged allocator (stretch)
Extend `paged_kv_allocator.py`: when a forked sequence appends a token into a partially full shared last block, allocate a new block, "copy" it (count the copied tokens), decrement the old block's refcount. Add asserts that no block with ref > 1 is ever written.
**Expected:** all asserts pass; leak check at end returns every block.
**Hint:** the check is `alloc.ref[table[-1]] > 1 and seq.len % block_size != 0` before appending.

### Exercise 10 (optional stretch): Plan a deployment
Using `capacity_planner.py`, plan GPUs for 50 req/s, 4000 in / 200 out, 40 ms ITL SLO. Then change `--mfu` to 0.25 and `--bw-eff` to 0.5 and see how sensitive the answer is. Write 5 sentences on which assumption you trust least and how you would measure it.

---

## Self-check quiz (answers at the bottom)

1. Why is batch-1 decode memory-bound? (one sentence)
2. Write the KV-cache bytes per token formula.
3. Llama-3-8B has 32 query heads and 8 KV heads. By what factor does GQA shrink the cache versus MHA with the same head_dim?
4. Which phase mainly determines TTFT, and which determines ITL?
5. Define arithmetic intensity, and say what it equals for a weight matrix used by M tokens at once (weights dominating bytes).
6. Why does FP8 weight quantisation speed up batch-1 decode even though tensor cores do the same-size matmul?
7. What does continuous batching change relative to static batching?
8. Name the three kinds of waste that PagedAttention addresses.
9. Given TTFT = 0.5 s, ITL = 30 ms, 201 output tokens, what is E2E?
10. 40 req/s arrive and each stays 5 s: how many sequences are in flight?

### Answers
1. Each step reads all weights (and KV) once for only ~1 token of math per weight: ~1 FLOP/byte versus a ridge of hundreds, so bandwidth limits it.
2. 2 × layers × kv_heads × head_dim × bytes_per_element.
3. 4× smaller (32/8).
4. Prefill (plus queueing) determines TTFT; decode step time determines ITL.
5. FLOPs ÷ bytes moved; it equals M FLOP/byte (2·M·d·n over 2·d·n).
6. Fewer bytes to read from HBM; decode time ≈ bytes ÷ bandwidth.
7. Scheduling happens every iteration: finished sequences leave and new ones join immediately, rather than waiting for the whole batch to finish.
8. Reservation (unused max-length space), internal fragmentation, external fragmentation.
9. 0.5 + 200 × 0.030 = 6.5 s.
10. 40 × 5 = 200 sequences (Little's law).
