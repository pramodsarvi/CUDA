# Cheatsheet: LLM Inference Fundamentals

(Hardware numbers are illustrative spec-sheet-class values; check your GPU's datasheet. Nothing here is a measured benchmark.)

## Core formulas
| Quantity | Formula |
|---|---|
| FLOPs per token (matmuls) | ≈ 2 × N_params |
| Prefill FLOPs | ≈ 2 × N × prompt_tokens |
| Weight bytes | N × bytes/param (FP16 2, FP8/INT8 1, 4-bit ~0.5+) |
| KV bytes/token | 2 × L × Hkv × dh × bytes |
| Arithmetic intensity | FLOPs / bytes ≈ tokens sharing one weight read (M) |
| Ridge point | peak FLOP/s ÷ peak bytes/s (H100-class FP16 ≈ 300) |
| Decode step | t ≈ max( (W + B·S·kv)/BW , B·2N/peak ) |
| Batch-1 ceiling | tok/s ≈ BW / weight_bytes |
| E2E latency | TTFT + (out_tokens − 1) × ITL |
| Little's law | concurrency = arrival rate × time in system |
| Prefill tok/s | ≈ MFU × peak_FLOPs / 2N |

## Reference numbers
| Model | Params | Weights FP16 | KV/token FP16 |
|---|---|---|---|
| Llama-2-7B (MHA) | 6.7 B | 13.5 GB | 512 KiB |
| Llama-3-8B (GQA 8) | 8.0 B | 16.1 GB | 128 KiB |
| Llama-3-70B (GQA 8) | 70.6 B | 141 GB | 320 KiB |

Worked: 8B FP16, 3.35 TB/s ⇒ 4.8 ms/step ⇒ ≤ ~208 tok/s at batch 1.

## Mental model
* Prefill = big GEMMs, compute-bound, sets TTFT.
* Decode = skinny GEMV-like, memory-bound, sets ITL.
* Weights are read once per step and shared by the batch; KV is per-sequence.
* Batching raises throughput nearly free until KV bytes, the ridge, or the ITL SLO bite.
* Fewer bytes (quantisation, GQA, FP8 KV) ⇒ faster decode.

## Techniques
| Technique | Fixes |
|---|---|
| Continuous batching | idle slots / head-of-line blocking of static batches |
| PagedAttention | KV reservation + fragmentation waste; enables sharing |
| Prefix caching | repeated prompts (saves prefill + KV) |
| Chunked prefill | decode stalls caused by long prefills |
| Disaggregated prefill/decode | interference between phases |
| Tensor parallelism | model too big for 1 GPU; splits bytes per GPU |
| GQA/MQA, FP8 KV | KV size |

## Metrics
TTFT = arrival → first token. ITL = gap between tokens (TPOT = average). Throughput = total tokens/s. Goodput = throughput meeting the SLO. Always report with load level, lengths and percentile.

## Planning recipe
1. Fit memory (weights + KV × concurrency + workspace). 2. Choose B for ITL SLO. 3. Compute decode and prefill GPU-seconds per second. 4. Divide by ~0.6-0.7 utilisation. 5. Load-test.

## Pitfalls
GB vs GiB; spec FLOPs "with sparsity" are 2×; closed-loop benchmarks hide queueing; averaging latency hides tails; forgetting KV in the fit check; assuming peak bandwidth is achieved.
