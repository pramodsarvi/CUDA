# Module 31 - Quantization for Inference

> **Honesty notice.** Nothing in this module was compiled or run when it was written (the authoring environment had no GPU and no `nvcc`). The `.cu` files are **untested: never compiled or run**. The six Python files were run once by a reviewer with numpy on a CPU (they execute and the expected orderings held for the default seeds, after fixing two bugs); they are otherwise unverified. Each file's header states the *expected behaviour* and the reasoning behind it, so you can tell a correct run from a broken one. Numbers in this README are either (a) exact arithmetic you can verify by hand, or (b) clearly labelled *illustrative* ranges. There are no benchmark results. Where I am not certain of an API name or signature I say so; check the official docs (CUDA Math API, cuBLASLt, CUTLASS, TensorRT-LLM) before relying on it.

## Goal

By the end you can:

1. Explain what quantization does to a number, a tensor, a GEMM and a whole model, and *why* it speeds up LLM inference (it is mostly about **bytes moved**, secondarily about tensor-core throughput).
2. Hand-compute INT8, FP8, FP4 (E2M1), MXFP4 and NVFP4 quantization of a small block.
3. Choose between W8A8, W4A16 (weight-only), FP8, and FP4 for a workload, using a roofline argument.
4. Understand SmoothQuant, AWQ, GPTQ, and KV-cache quantization well enough to implement toy versions.
5. Write a dequant-GEMV kernel and an INT8 `dp4a` GEMM, and know what real kernels (Marlin, CUTLASS mixed-input, cuBLASLt FP8) add on top.
6. Evaluate accuracy honestly (perplexity, KL, flip-rate, task evals) and avoid the standard measurement traps.

## Prerequisites

| Need | Where |
|---|---|
| Kernels, threads, blocks, memory copies | repo examples `001`-`003` |
| Reductions and warp shuffles (used for amax, dot products) | repo reductions / scan examples (`004`-`010` range, see ROADMAP.md) |
| Shared-memory tiled matmul (the baseline all quantized GEMMs improve on) | the Matrix Multiplication example in the repo |
| Python + numpy | this module's exercises |
| Other curriculum modules | GEMM / tensor-core / roofline modules in this `curriculum/` folder (module names are chosen by their authors; check the folder). This module re-explains the little roofline it needs. |

**Time estimate:** 14-20 hours. Lessons 1-3 (~5 h, Python only, no GPU needed), lessons 4-6 (~5 h), lessons 7-9 (~4 h), exercises (~4-6 h). A GPU with compute capability >= 6.1 runs the `dp4a` and GEMV files; the FP8 file wants CUDA 11.8+ (hardware FP8 on sm_89 / sm_90).

## Lesson list

1. Why quantize? The memory-bandwidth argument
2. Integer quantization: scale, zero-point, granularity
3. Floating-point low-precision: FP16/BF16, FP8 (E4M3/E5M2), FP4 (E2M1)
4. Block-scaled formats: MXFP4, MXFP8, NVFP4
5. Outliers and activation quantization: SmoothQuant
6. Weight-only quantization: RTN, AWQ, GPTQ
7. Dequant-GEMM kernels: what the hardware does
8. KV-cache quantization
9. Calibration and accuracy evaluation
10. Putting it together: a decision table and a deployment checklist

Code files (all in `code/`): `01_int8_basics.py`, `02_float_formats.py`, `03_smoothquant_awq.py`, `04_gptq_toy.py`, `05_kv_cache_quant.py`, `06_eval_perplexity_harness.py`, `07_int8_gemm_dp4a.cu`, `08_w4a16_dequant_gemv.cu`, `09_fp8_cast_kernel.cu`.

---

## Lesson 1 - Why quantize? The memory-bandwidth argument

**Vocabulary.** *Quantization* = storing/computing numbers with fewer bits than the original (usually FP16/BF16 -> 8 or 4 bits). *Weights* = learned matrices, fixed at inference. *Activations* = intermediate tensors that change per input. *Decode* = generating one token at a time. *Prefill* = processing the whole prompt in parallel.

**Intuition.** Generating one token needs every weight of the model to be read from GPU memory once, but each weight is used for only a couple of arithmetic operations (one multiply-add per sequence in the batch). The GPU's arithmetic units sit idle waiting for memory. Make each weight smaller and you read fewer bytes, so tokens come out faster - even if you still do the math in higher precision after unpacking.

```
DECODE, batch = 1, one linear layer  y = W x         (W: N x K)

  HBM (GPU DRAM)                                     SM (compute)
  +-----------------------------+   bytes/s (BW)    +----------------+
  | W  : N*K * (bits/8) bytes   | ================> | N*K multiply-  |
  | x  : K elements             |  <-- bottleneck   | adds (2*N*K    |
  +-----------------------------+                   | FLOPs)         |
                                                    +----------------+
  time ~= bytes / BW     (compute time is far smaller)

  FP16 weights : 2   bytes/weight   -> 1 FLOP per byte
  INT8 / FP8   : 1   byte/weight    -> 2 FLOP per byte  (2x less time)
  INT4 / FP4   : 0.5 byte/weight    -> 4 FLOP per byte  (~4x less, before scale overhead)
```

**Cost model (roofline).** *Arithmetic intensity* I = FLOPs / bytes moved. A kernel is memory-bound when I < (peak FLOP/s) / (memory bytes/s), called the *ridge point*. For a GEMM with batch B (B sequences decoded together) and w bytes per weight, FLOPs per weight = 2B, bytes per weight = w, so

    I = 2B / w   (ignoring activation traffic, which is small when B << N, K)

Worked numbers (exact arithmetic):

| weights | w (bytes) | I at B=1 | I at B=16 | I at B=64 |
|---|---|---|---|---|
| FP16 | 2 | 1 | 16 | 64 |
| INT8/FP8 | 1 | 2 | 32 | 128 |
| INT4 (g128, FP16 scale: 4.125 bits = 0.5156 B) | 0.5156 | 3.9 | 62 | 248 |

Modern data-center GPUs have ridge points in the hundreds of FLOP/byte for dense FP16 tensor-core math (look up your GPU's spec sheet: peak TFLOP/s divided by TB/s). So every row above at small B is memory-bound, and fewer bytes means proportionally less time. At large B (big prefill, large batches) you cross the ridge and become compute-bound; there the win comes from *faster tensor-core formats* (INT8/FP8/FP4 run at higher peak rates than FP16 on hardware that supports them) rather than from bytes.

**Worked example: model weights.** A 7-billion-parameter model:

| format | bits/weight (effective) | weight size |
|---|---|---|
| FP16/BF16 | 16 | 7e9 * 2 B = 14 GB |
| INT8/FP8 | 8 (+ tiny scales) | ~7 GB |
| INT4 g128 | 4.125 | 7e9 * 0.5156 = ~3.6 GB |

Decode time per token lower bound = weight bytes / bandwidth. *Illustrative* with a hypothetical 1000 GB/s memory: 14 ms vs 7 ms vs 3.6 ms. Real systems lose some of this to attention, KV-cache reads, kernel launch gaps and dequant overhead, so treat these as ceilings on the speed-up, not predictions.

**Second benefit: capacity.** Smaller weights and KV cache leave room for larger batches, which raises throughput (more tokens per weight read). Often this matters more than the per-token latency gain.

**What the hardware does.** Tensor cores consume fixed-size tiles of specific data types (e.g. FP16, BF16, INT8, FP8 and, on newest parts, FP4 variants - which exact types exist depends on architecture generation; check NVIDIA's documentation for your GPU). A type the hardware does not support natively must be *converted* (dequantized) in registers into a type it does, costing ALU work but *not* extra memory traffic.

---

## Lesson 2 - Integer quantization: scale, zero-point, granularity

**Intuition.** Pick a small set of evenly spaced "ruler marks" and snap each number to the nearest mark. The spacing is the *scale*. Bigger range to cover => coarser marks => bigger error.

```
float axis:   -2.54 ................ 0 ................ +2.54
                |                   |                    |
int8 axis:    -127                  0                  +127
               <-- scale = amax / 127 = 0.02 per step -->

quantize:    q = clip( round(x / scale), -127, 127 )
dequantize:  x_hat = q * scale             error per element <= scale / 2
```

**Symmetric vs asymmetric.**

| | symmetric | asymmetric (affine) |
|---|---|---|
| formula | x ~ s * q | x ~ s * (q - z) |
| range | -127..127 (skip -128 to stay symmetric) | uses full -128..127 or 0..255 |
| cost in GEMM | none | extra correction terms (zero-points produce cross terms) |
| use | weights, most activations | skewed data like post-ReLU / post-GELU |

**Hand example.** x = [0.5, -1.2, 2.54]. amax = 2.54 so s = 2.54/127 = 0.02. q = [25, -60, 127]. Dequantized: [0.50, -1.20, 2.54]. Now x = [0.5, -1.2, 2.54, 0.011]: the fourth value gives 0.011/0.02 = 0.55 -> q=1 -> x_hat = 0.02, an error of ~82% for that element. Small values lose relative precision when the scale is set by large values. That is the whole problem of quantization in one sentence.

**Granularity** (how many numbers share one scale):

```
per-tensor      one scale for the whole matrix       [########################]
per-channel     one scale per output row             [######## ] [###  ] [#### ]  <- rows
per-token       one scale per activation row (computed at runtime = "dynamic")
per-group (g)   one scale per g consecutive weights  [g][g][g][g] ...  (g = 32, 64, 128)
```

Finer granularity = lower error, more scale storage and more kernel complexity. Group size 128 with an FP16 scale costs 16/128 = 0.125 extra bits per weight (hence "4.125 bits").

**INT8 GEMM math.** Y[m,n] = sum_k x[m,k] w[n,k]. With x ~ sx[m] * xq and w ~ sw[n] * wq:

    Y[m,n] ~ sx[m] * sw[n] * ( sum_k xq[m,k] * wq[n,k] )

The inner sum is a pure integer dot product accumulated in INT32 (an INT8 x INT8 product fits in 16 bits; summing K of them needs 32 bits). You rescale once at the end - an outer product of scales. This is why per-token activation scales and per-channel weight scales are "free": they sit outside the k-sum. A scale that varies *along k* (per-input-channel activation scales) would sit inside the sum and break the integer pipeline - which is exactly why SmoothQuant (Lesson 5) migrates scales into the weights instead.

**What the hardware does.** INT8 tensor-core MMA takes INT8 tiles and accumulates into INT32. On GPUs without tensor cores (or for simple code) `__dp4a(a, b, c)` computes c + a0*b0 + a1*b1 + a2*b2 + a3*b3 for four packed int8 values per 32-bit operand, 4 MACs per instruction (compute capability >= 6.1).

**Code:** `code/01_int8_basics.py` (per-tensor vs per-channel vs per-group, the outlier experiment, an INT8 GEMM emulation) and `code/07_int8_gemm_dp4a.cu` (a naive `__dp4a` GEMM with the final rescale).

*Expected behaviour of 01:* error ordering per-tensor > per-channel >= per-group on rows with different ranges; injecting one outlier of 60 inflates per-tensor error sharply while per-group error rises only slightly because only one group of 64 is affected.

---

## Lesson 3 - Floating-point low precision: FP16/BF16, FP8, FP4

**Intuition.** Integers have *uniform* spacing; floats have *relative* spacing (more resolution near zero, coarser far away). A float = sign, exponent bits (range), mantissa bits (precision within each power of two).

```
value = (-1)^s * 2^(e - bias) * (1 + m / 2^M)      (normal numbers)
        subnormals (e = 0): no implicit 1, extends toward zero

          S | EEEE | MMM     E4M3  (FP8)   range up to 448,   3 mantissa bits
          S | EEEEE | MM     E5M2  (FP8)   range up to 57344, 2 mantissa bits
          S | EE | M         E2M1  (FP4)   magnitudes 0,.5,1,1.5,2,3,4,6
```

| format | bits | exp / mant | max finite | typical role |
|---|---|---|---|---|
| FP16 | 16 | 5 / 10 | 65504 | default inference; small range |
| BF16 | 16 | 8 / 7 | ~3.4e38 | training, safe range |
| FP8 E4M3 | 8 | 4 / 3 | 448 | weights and activations (forward) |
| FP8 E5M2 | 8 | 5 / 2 | 57344 | gradients (training), rarely inference |
| FP4 E2M1 | 4 | 2 / 1 | 6 | weights/activations with block scales |

E4M3 as used on NVIDIA GPUs ("fn" style) has no infinities and a single NaN pattern, which is why its max is 448 rather than 240. E5M2 follows IEEE conventions (has inf/NaN). Verify details in the NVIDIA/OCP FP8 documentation ("FP8 Formats for Deep Learning" is the paper title).

**Why scales are still needed.** FP8 E4M3 covers about 2^-9 to 448 (about 5 decades) - tensors with larger or much smaller values need a *per-tensor scale* so the data fills the range: scale = 448 / amax, q = fp8(x * scale). Same bookkeeping as INT8, but the grid is non-uniform, so small values keep better relative precision than INT8 gives them. That is why FP8 is much more forgiving with outliers than INT8.

**FP4 E2M1 grid, all of it.**

```
 -6 -4 -3 -2 -1.5 -1 -0.5 0 0.5 1 1.5 2 3 4 6      (15 distinct values; +0/-0 share value 0)
```

With only 8 magnitudes, FP4 is useless without a scale per small block (Lesson 4).

**Worked rounding.** Block amax = 3.0, scale = 3.0/6 = 0.5. Value 1.2 -> 1.2/0.5 = 2.4; nearest grid magnitudes are 2 and 3; 2.4 is closer to 2 -> stored 2 -> dequantized 2*0.5 = 1.0. Error 0.2 (17% relative). That is the typical FP4 reality: large per-element error, which is why block size, scale format and calibration matter.

**Code:** `code/02_float_formats.py` enumerates grids and simulates MXFP4 / NVFP4; `code/09_fp8_cast_kernel.cu` does a per-tensor E4M3 quantize on the GPU using `<cuda_fp8.h>` (`__nv_fp8_e4m3`). *Expected:* E4M3 round-trip relative error well under ~7% for values away from zero (3 mantissa bits => spacing up to 12.5% of the value => rounding error up to ~6.25%).

**Dynamic vs static scaling.** *Static*: scale fixed from calibration (cheap at runtime, can clip on new data). *Dynamic*: compute amax every forward pass (robust, costs a reduction kernel - often fused into the preceding op). *Delayed scaling* (used in training libraries) uses a history of past amax values. Details vary by library; see the documentation of Transformer Engine / TensorRT-LLM.

---

## Lesson 4 - Block-scaled formats: MXFP4, MXFP8, NVFP4

**Intuition.** A single per-tensor scale is too crude for 4 bits. Instead, give every small block of elements its own scale. The block then adapts to local magnitude, so an outlier only damages its own neighbours.

```
MXFP4 (OCP Microscaling spec)                 NVFP4 (NVIDIA)
 block = 32 elements                           block = 16 elements
 +-----+--------------------------------+      +-----+----------------------+
 |scale| e2m1 x32                       |      |scale| e2m1 x16            |
 | E8M0|                                |      | E4M3|                      |
 +-----+--------------------------------+      +-----+----------------------+
 E8M0 = 8-bit exponent only = power of 2       + one FP32 per-tensor scale
 effective bits = 4 + 8/32 = 4.25              effective bits = 4 + 8/16 = 4.5 (+ negligible)
```

| | MXFP4 | NVFP4 |
|---|---|---|
| element | E2M1 | E2M1 |
| block size | 32 | 16 |
| block-scale format | E8M0 (powers of two only) | E4M3 (fractional values) |
| second-level scale | none | FP32 per tensor |
| bits/element | 4.25 | 4.5 |

Why the NVFP4 choices help: smaller blocks isolate outliers better; an E4M3 scale can be *any* value with 3-bit mantissa precision, so the block's max element can land exactly near 6 on the grid, whereas an E8M0 power-of-two scale wastes up to a factor of 2 of headroom. The cost is slightly more scale storage. The per-tensor FP32 scale exists because E4M3's range (max 448) is too small to hold arbitrary block scales for tensors with a huge dynamic range; it renormalizes them first.

**Worked MXFP4 example.** Block amax = 3.5. Required scale so that amax/scale <= 6: 3.5/6 = 0.583. Round *up* to a power of two: 1.0. So scale 1.0; value 3.5 maps to 3.5 -> nearest grid {3, 4}: tie-ish, pick one; stored e.g. 4 -> dequantized 4.0. (The OCP spec's reference recipe instead derives the exponent from floor(log2(amax)) and lets the top element clip; the code here rounds up so nothing clips. Check the spec for the exact rule.) We did not use the top of the grid (6) at all: the power-of-two restriction wasted headroom. An E4M3 scale of 0.583 (stored as the nearest E4M3 value) would map 3.5 to ~6 and subsequent values spread over the full grid - finer effective resolution.

**MXFP8**: same idea with 8-bit elements (E4M3 or E5M2), block of 32, E8M0 scale. Scale granularity matters on tensor-core hardware that applies block scales *inside* the MMA instruction (newer architectures expose "block-scaled" MMA); on older hardware the scales have to be applied in software.

**Hardware caveat.** Native FP4 tensor-core math exists only on the newest NVIDIA architecture generation (Blackwell family); on older GPUs you can store FP4 and dequantize in software, getting bandwidth benefits but not FP4 compute. Check the compute-capability tables and the PTX ISA documentation for exact instruction names (I am deliberately not quoting PTX mnemonics from memory).

**Quantizing activations to FP4 at runtime** requires a fast kernel that finds each block's amax, computes the scale, rounds, and packs two values per byte - usually fused into the previous layer's epilogue. See TensorRT-LLM and Transformer Engine docs for what they support; names and flags change between releases.

**Code:** `code/02_float_formats.py` -> compare `quant_mxfp4` and `quant_nvfp4` (expected: NVFP4 error <= MXFP4 on the same data in most seeds; both well below per-tensor FP4).

---

## Lesson 5 - Outliers and activation quantization: SmoothQuant

**Intuition.** LLM activations have a few *channels* (columns of X) that are enormous for every token, while weights are tame. Quantizing X per-token INT8 then crushes the normal channels to near zero because the scale is set by the outlier channel. SmoothQuant applies an exactly equivalent rescale: divide each input channel of X by s_j and multiply the matching weight column by s_j. The product is unchanged; the difficulty is shared between X and W.

```
Before:   X  = [ small small  HUGE small ]       W = [ w w w w ]
After :   X' = [ small small  med  small ]       W' = [ w w W w ]   (column 3 scaled up by s_3)
          X'W'^T = X W^T  exactly (in real numbers)

           activation range per channel (log scale)
 before:   |   .  .  .  . ################## .  |      one channel dominates
 after :   |   .  .  . ####### .  .             |      flattened
```

**Formula.** s_j = max|X_j|^a / max|W_j|^(1-a), with a in [0,1] (a = 0.5 balances; larger a pushes more into the weights). X' = X diag(s)^-1, W' = W diag(s). The division by s can be *folded into the previous operator* (typically a LayerNorm/RMSNorm scale), so it costs nothing at runtime. (Paper: "SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models".)

**Why it fits the GEMM.** After smoothing, X' can use per-token or per-tensor scales (outside the k-sum), preserving the pure-INT8 inner loop from Lesson 2.

**Code:** `code/03_smoothquant_awq.py`, first half. Expected: W8A8 error without smoothing is much larger than with a in 0.3-0.7 on the synthetic outlier data.

**Other outlier tools** (names only, read the papers): LLM.int8() mixed-precision decomposition (keeps outlier channels in FP16), rotation-based methods that spread outliers by orthogonal transforms (Hadamard rotations; e.g. QuaRot, SpinQuant), and FP8's natural robustness.

---

## Lesson 6 - Weight-only quantization: RTN, AWQ, GPTQ

**Intuition.** For decode, weights dominate traffic, activations are tiny. So keep activations in FP16 and store only weights in 4 bits (**W4A16**). At runtime, unpack and convert to FP16 inside the kernel, then use FP16 tensor-core MMA. Gains: ~4x less weight traffic; costs: dequant ALU work and no integer-math speed-up.

```
 HBM:  [4-bit packed W][scales per group]            registers:
        |                    |                       +---------------------------+
        v  (0.5 B/weight)    v                       | q (4b) -> int -> *scale -> |
   load tile  ----------> unpack nibbles ----------> | FP16 w  --> tensor-core MMA|
                                                     +---------------------------+
```

**Three ways to choose the 4-bit values:**

1. **RTN (round-to-nearest)**: per-group scale, round each weight independently. Cheap, and decent at 8 bits; noticeably worse at 4 bits and lower, especially for small models.
2. **AWQ ("AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration")**: a small fraction of weight channels are *salient* because they multiply large activations. Scale those channels up before quantization (and scale X down by the same factor), so they suffer less relative rounding error. s_j = (mean|X_j|)^alpha, alpha grid-searched on calibration data to minimize layer-output error. No weight updates, no backprop; hardware-friendly because the result is still plain group-wise INT4.
3. **GPTQ ("GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers")**: minimizes layer output error ||XW^T - XWq^T||^2 by quantizing weights one column at a time and *updating the remaining columns* to compensate, using the inverse Hessian H = X^T X (Optimal Brain Surgeon style). Needs calibration activations and some GPU minutes for large models; real implementations use Cholesky factorization and column blocks.

```
GPTQ column loop (conceptual)
  for j in columns:
      q_j   = round(w_j / scale) * scale
      err   = (w_j - q_j) / Hinv[j,j]
      w_{j+1:} -= err * Hinv[j, j+1:]      # push the error onto columns not yet quantized
```

**Comparison.**

| method | needs calibration data | modifies weights beyond rounding | cost | typical strength |
|---|---|---|---|---|
| RTN | no | no | seconds | OK at 8-bit, risky at 4-bit |
| AWQ | yes (small) | scales only (folded) | minutes | robust, simple kernels |
| GPTQ | yes | yes (compensation) | longer | strong at 4-bit and 3-bit |

(Relative strengths vary by model and bit-width; evaluate on your model.)

**Worked storage example (exact).** Group 128, INT4 + FP16 scale + optional INT4 zero-point: 4 + 16/128 + 4/128 = 4.156 bits/weight without scale sharing tricks; symmetric (no zero-point) = 4.125.

**Code:** `code/03_smoothquant_awq.py` second half (AWQ-like search), `code/04_gptq_toy.py`. The toy has two modes: `exact=False` reuses the fixed full inverse Hessian (an approximation that can lose to RTN, as it did in a local run), and `exact=True` (default) uses the Cholesky factor of H^-1, the form real GPTQ uses, which beat RTN in that run. Exercise 6 investigates over many seeds. Read the GPTQ paper's Cholesky reformulation for the correct, stable form.

---

## Lesson 7 - Dequant-GEMM kernels: what the hardware does

**Two regimes, two kernel designs.**

```
 batch (M) small (decode)                     batch (M) large (prefill / big batch)
 ------------------------                     -------------------------------------
 GEMV-like, MEMORY-bound                      GEMM, COMPUTE-bound
 goal: saturate DRAM bandwidth                goal: saturate tensor cores
 weights: 4-bit packed, dequant on the fly    weights: dequant to FP16/FP8 in registers,
 compute on CUDA cores is fine                feed MMA; or use native INT8/FP8/FP4 MMA
 e.g. code/08                                 e.g. CUTLASS mixed-input GEMM, Marlin-style
```

**Anatomy of a W4A16 tensor-core kernel** (what production kernels do; a conceptual outline):

1. Load packed INT4 weight tiles from global memory with wide (128-bit) loads, via `cp.async` into shared memory in a multi-stage pipeline (you saw async copies and pipelining in the GEMM modules).
2. Pre-arrange ("repack") weights offline so each thread's registers receive exactly the fragment layout the MMA instruction wants - avoiding shared-memory shuffles at runtime. This is why quantized checkpoints have kernel-specific *weight layouts*.
3. Dequantize in registers with bit tricks (e.g. OR-ing nibbles into the mantissa of a half-precision constant, then subtract a bias) instead of slow int->float conversions.
4. Apply group scales (often multiplying the accumulator per k-group, or pre-scaling the dequantized weight).
5. Issue FP16/BF16 `mma` instructions, accumulate in FP32, then write the epilogue (bias, activation, output cast).

**Cost model for the dequant overhead.** Per weight: ~1 unpack + 1 convert + 1 multiply = a few ALU ops. Per weight bytes saved: 1.5 B vs FP16. Decode is bandwidth-bound, so ALU slack hides the dequant. At large M, the *same* dequant is reused across M rows only if the kernel tiles so dequantized weights are used for many MMAs; otherwise dequant becomes the bottleneck. That is why W4A16 kernels give big wins at small batch and diminishing returns at large batch (illustrative: often near-parity or worse than FP16/FP8 once compute-bound).

**What libraries give you** (names; check docs for versions/signatures):

| library | quant support (general, verify on current docs) |
|---|---|
| cuBLASLt | low-precision GEMMs incl. FP8 and INT8 with scale pointers, configured via `cublasLtMatmul` descriptors and matrix-layout/attribute setters; read the cuBLASLt chapter of the cuBLAS docs for FP8 and scaling attributes |
| CUTLASS | templated GEMMs for INT8/FP8, mixed-input (e.g. INT4 weights x FP16 activations) examples, block-scaled GEMMs on newer architectures |
| TensorRT-LLM | end-to-end quantized LLM serving: FP8, INT8 SmoothQuant, INT4 AWQ/GPTQ, FP4 on supported GPUs |
| Transformer Engine | FP8 (and newer low-precision) layers, scaling recipes |
| Marlin | an open-source W4A16 kernel family known for near-ideal speed-ups at moderate batch (check the project for current details) |

**Code walk-through.**

* `code/08_w4a16_dequant_gemv.cu`: one warp per output row; each lane reads one byte (two weights), dequantizes `(nibble - 8) * scale`, multiplies by x, then a `__shfl_down_sync` reduction. Reads 0.5 B/weight. Naive: one-byte loads leave bandwidth on the table; **Exercise 5** vectorizes it (16-byte loads, 32 weights per load).
* `code/07_int8_gemm_dp4a.cu`: shows INT32 accumulation and the outer-product rescale; untiled, so it is slow - the point is correctness of the numeric pipeline. **Exercise 4** tiles it.
* `code/09_fp8_cast_kernel.cu`: amax reduction -> scale -> convert; the pattern for activation quantization. Uses an integer `atomicMax` trick valid for non-negative floats.

*Expected behaviour of all three:* each prints `max abs err` at floating-point rounding level versus its CPU reference (07 should match essentially exactly because the integer sums are identical; 08 and 09 differ only by float summation order / conversion).

---

## Lesson 8 - KV-cache quantization

**Intuition.** In attention, each generated token needs all previous tokens' keys (K) and values (V). Those are cached per layer: this *KV cache* grows with sequence length and batch size and can exceed the weights' size.

**Exact formula.**

    KV bytes = 2 (K and V) * layers * kv_heads * head_dim * seq_len * batch * bytes_per_element

Worked (exact): 32 layers, 8 KV heads (grouped-query attention), head_dim 128, FP16:
per token = 2*32*8*128*2 B = 131,072 B = 128 KiB. For 4096 tokens: 512 MiB per sequence; 64 sequences: 32 GiB. With 32 KV heads (multi-head attention, no grouping) multiply by 4. INT8/FP8 halves these; INT4 quarters them (plus scales).

```
 KV cache (per layer)       K : [tokens x head_dim]  outlier CHANNELS (a few columns huge)
                            V : [tokens x head_dim]  roughly uniform per token
 quantization layout that tends to work (several papers):
   K -> scale per channel (shared down the token axis)    <- matches how K's outliers are shaped
   V -> scale per token                                   <- matches V's statistics
 FP8 KV is the easy first step: a per-tensor/per-head scale, minimal accuracy risk (verify).
```

**Why attention reads matter.** Decode attention is memory-bound on the KV cache just as the linear layers are on weights; at long contexts KV reads dominate, so a smaller KV format speeds up attention itself, and the attention kernel dequantizes on the fly (see FlashAttention/FlashInfer-style kernels in the inference-engine modules).

**The per-channel streaming catch.** Per-channel K scales need statistics over many tokens, but during decode you only get one new token at a time. Solutions in the literature: keep the most recent group of tokens in full precision and quantize in groups once they fill; or use a fixed calibrated per-channel scale. The code demonstrates the *error* benefit only, not the streaming mechanics.

**Code:** `code/05_kv_cache_quant.py` prints exact KV sizes and compares per-token vs per-channel K quantization error. *Expected:* with outlier channels in K, per-channel is clearly better; both INT8 variants are small error, INT4 shows a larger gap.

---

## Lesson 9 - Calibration and accuracy evaluation

**Calibration** = running a small, representative dataset through the model to measure activation ranges (static scales), choose AWQ scales, or form the GPTQ Hessian.

| choice | guidance |
|---|---|
| data | a few hundred sequences resembling deployment data (chat vs code vs multilingual). Wrong domain -> clipped or wasted scales. |
| range estimator | max (outlier-sensitive), percentile (e.g. 99.9th), MSE-optimal clip, or entropy/KL (TensorRT-style). Clipping a few outliers can lower total error. |
| size | typically small (order of hundreds of samples); more rarely helps much. Test it. |
| leakage | do not calibrate on your evaluation set. |

**Clipping trade-off (exact).** Rounding error variance ~ scale^2/12. Clipping at c < amax shrinks the scale (less rounding error everywhere) but adds error on clipped outliers. The optimum depends on the tail; Exercise 7 has you find it.

**Evaluation ladder (cheapest first):**

```
 1. Layer-level:  relative output error ||Y - Yq|| / ||Y||     (seconds)       <- code 01-05
 2. Distribution: KL(P_ref || P_quant) of next-token probs,
                  top-1 flip rate                              (minutes)       <- code 06
 3. Perplexity on held-out text (same tokens, same context
    length, baseline vs quantized)                             (minutes)       <- code 06
 4. Task benchmarks: multiple-choice, reasoning, code, long-context,
    your own product evals; sample enough (noise!)             (hours)
 5. Behavioural tests: safety/refusal, formatting, tool-call JSON validity, multilingual
```

**Traps.**

* Perplexity can look fine while reasoning, long-context retrieval, or instruction following degrades. Never ship on perplexity alone.
* Compare baseline and quantized under identical prompts, tokens, sampling settings and seeds. Small benchmark deltas are often within noise: use confidence intervals or bootstrap.
* Fake-quant (simulated in FP16) tells you accuracy; it says nothing about speed, and the real kernel may round slightly differently. Re-evaluate with the production kernel.
* First/last layers and embeddings are often kept in higher precision; check what your tool does by default.
* Quantized *generation* can differ in long chains because small logit shifts compound - evaluate end-to-end outputs, not only single-step metrics.

**Code:** `code/06_eval_perplexity_harness.py` - a toy self-contained run (no model needed) and an optional Hugging Face path using `AutoModelForCausalLM.from_pretrained` and `AutoTokenizer.from_pretrained`. Replace the placeholder text with real held-out data before trusting any number.

---

## Lesson 10 - Putting it together

**Decision table** (rules of thumb to *test*, not laws):

| situation | first thing to try | why |
|---|---|---|
| Latency-bound, small batch, memory-limited | W4A16 (AWQ/GPTQ) or FP8 weights | traffic is the bottleneck |
| Throughput-bound, large batch, Hopper/Ada-class or newer | FP8 weights + activations (W8A8) | uses FP8 tensor cores; low accuracy risk |
| Newest hardware with FP4 tensor cores | NVFP4 / MXFP4 weights (+ activations) | 2x compute and 2x fewer bytes vs FP8, with more accuracy care |
| Older GPU with INT8 tensor cores, no FP8 | SmoothQuant W8A8 | INT8 MMA and halved traffic |
| Long contexts / many concurrent users | KV-cache FP8 (then INT4 with care) | KV dominates memory |
| Accuracy-critical model | keep sensitive layers (embeddings, lm_head, early/late layers, attention output) high precision; evaluate per-layer sensitivity | errors concentrate |

**Deployment checklist.**

1. Baseline: record FP16/BF16 quality and speed on *your* workload.
2. Pick format by hardware support (compute capability) and bottleneck (memory vs compute).
3. Calibrate on representative data; keep a held-out set.
4. Quantize; evaluate the ladder in Lesson 9.
5. Benchmark with the production kernel at your real batch sizes and sequence lengths (include prefill and decode separately).
6. Find the sensitive layers; mix precisions if needed.
7. Monitor in production (output length, refusal rate, task metrics) - quantization regressions can be subtle.

**Where to go next:** inference-engine modules (batching, paged KV cache, speculative decoding), GEMM and tensor-core modules (CUTLASS/cuBLASLt internals), profiling modules (Nsight Compute: check achieved DRAM bandwidth of your dequant kernel vs the GPU's peak).

---

## Reading list (exact titles; find them via search)

* "SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models"
* "AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration"
* "GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers"
* "LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale"
* "FP8 Formats for Deep Learning"
* "OCP Microscaling Formats (MX) Specification"
* "Microscaling Data Formats for Deep Learning"
* NVIDIA docs: CUDA Math API (cuda_fp8.h / cuda_fp16.h), cuBLAS (cuBLASLt), CUTLASS documentation, TensorRT-LLM documentation, Transformer Engine documentation, PTX ISA.
* Repos by name: CUTLASS, TensorRT-LLM, Transformer Engine, AutoAWQ, AutoGPTQ / GPTQModel, Marlin, llama.cpp (its GGUF k-quant formats are another practical family), bitsandbytes.

## File map

```
31-quantization/
  README.md        (this file)
  exercises.md     graded exercises + quiz
  cheatsheet.md    one-page recap
  code/
    01_int8_basics.py            Lesson 2
    02_float_formats.py          Lessons 3-4
    03_smoothquant_awq.py        Lessons 5-6
    04_gptq_toy.py               Lesson 6
    05_kv_cache_quant.py         Lesson 8
    06_eval_perplexity_harness.py Lesson 9
    07_int8_gemm_dp4a.cu         Lessons 2, 7
    08_w4a16_dequant_gemv.cu     Lessons 6-7
    09_fp8_cast_kernel.cu        Lessons 3, 7
```
