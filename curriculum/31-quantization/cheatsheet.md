# Module 31 Cheatsheet - Quantization

(The .cu files are untested (never compiled); Python files were run once on CPU; numbers below are exact arithmetic or labelled rules of thumb.)

## Core formulas
- Quantize: q = clip(round(x/s)); dequantize: x ~ s*q. Symmetric INT8: s = amax/127, range -127..127.
- Affine: x ~ s*(q - z). Error per element <= s/2 (before clipping).
- INT8 GEMM: Y = sx[m] * sw[n] * (sum_k xq*wq), accumulate INT32, rescale once.
- Arithmetic intensity (decode GEMM, batch B, w bytes/weight): I = 2B/w. FP16, B=1 -> 1 FLOP/B.
- Decode time lower bound ~ weight_bytes / memory_bandwidth.
- KV bytes = 2 * layers * kv_heads * head_dim * seq * batch * bytes/elem.

## Formats
| format | bits | max | notes |
|---|---|---|---|
| FP16 | 16 | 65504 | |
| BF16 | 16 | ~3.4e38 | 7 mantissa bits |
| FP8 E4M3 | 8 | 448 | weights/activations |
| FP8 E5M2 | 8 | 57344 | wide range, gradients |
| FP4 E2M1 | 4 | 6 | magnitudes 0 .5 1 1.5 2 3 4 6 |
| MXFP4 | 4.25 | | block 32, E8M0 (power-of-two) scale |
| NVFP4 | ~4.5 | | block 16, E4M3 scale + FP32 per-tensor |
| INT4 g128 | 4.125 | | FP16 scale per 128 |

## Granularity
per-tensor < per-channel < per-group/block in accuracy; opposite in simplicity. Scales that vary along k cannot sit outside the integer dot product.

## Methods
- RTN: round each weight; fine at 8-bit, risky at 4-bit.
- SmoothQuant: s_j = max|X_j|^a / max|W_j|^(1-a); X/s, W*s; fold 1/s into previous norm. For W8A8.
- AWQ: scale salient channels (by activation magnitude, alpha searched) then group-INT4; weight-only.
- GPTQ: column-by-column rounding with Hessian-based error compensation.
- KV: K per-channel, V per-token (typical); FP8 KV is the safe first step.

## Kernel patterns
- Decode (small batch): memory-bound; read packed weights, dequant in registers, FP16 FMA/MMA. Chase DRAM bandwidth.
- Prefill (large batch): compute-bound; use native INT8/FP8/FP4 MMA or dequant-to-FP16 MMA with reuse.
- `__dp4a(a,b,c)`: 4 int8 MACs per instruction (sm_61+).
- Offline weight repacking to MMA fragment layout is how fast W4 kernels avoid shared-memory shuffles.
- amax -> scale -> convert is the activation-quant pipeline (fuse into neighbouring kernels).

## Evaluation
Layer error -> KL & top-1 flip -> perplexity -> task benchmarks -> behaviour tests. Same tokens/settings for baseline. Calibrate on representative data, evaluate on held-out. Keep sensitive layers (embeddings, lm_head, some first/last layers) high precision.

## Decision rule of thumb (verify per workload)
Small batch/latency: W4A16. Big batch on FP8 hardware: W8A8 FP8. FP4 hardware: NVFP4 with careful eval. Long context: quantize KV. Always benchmark with the production kernel.

## Names to look up in docs (not guaranteed exact versions)
cuBLASLt (`cublasLtMatmul`), CUTLASS, TensorRT-LLM, Transformer Engine, `cuda_fp8.h` (`__nv_fp8_e4m3`), `__dp4a`, Marlin, AutoAWQ, AutoGPTQ/GPTQModel, bitsandbytes, llama.cpp GGUF.
