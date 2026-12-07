# Module 24 - Tensor Cores

> **HONESTY NOTICE.** Nothing in this module was compiled or run when it was written (no GPU/nvcc was available). Every file in `code/` is **untested here**. Each program carries its own "expected behaviour" reasoning so you can tell if your run is right. Numbers quoted are either formulas, or clearly labelled "typical/published" figures that you should verify against your GPU's datasheet. API names are ones I am confident exist; where I am less sure I say so - check the CUDA C++ Programming Guide and the PTX ISA document (exact titles) before relying on them.

## Goal

After this module you can:
1. Explain *why* tensor cores exist and compute when a kernel can benefit from them.
2. Pick a precision (FP16/BF16/TF32/FP8/FP4/INT8) and explain what is lost and what protects accuracy.
3. Write a GEMM tile with the **WMMA** API, then drop to **`mma.sync` PTX** and **`ldmatrix`** and know which thread holds which element.
4. Describe, conceptually, what Hopper (**wgmma, TMA**) and Blackwell (**tcgen05, tensor memory**) changed and why libraries (cuBLAS, CUTLASS) are written the way they are.

## Prerequisites (repo examples)
- 001-003 (kernels, threads/blocks, memory) - indexing and launches.
- 005-Tiled-Matrix-Multiply and 014-Matrix-Transpose - tiling, shared memory, bank conflicts.
- 006-Timing-With-Events (cudaEvent timing) and 012-Warp-Shuffle (warp-level thinking).
- Curriculum modules 21 (memory optimisation) and 23 (GEMM ladder) are the natural companions.
- You should know what a warp (32 threads executing together) and shared memory are. They are re-defined below anyway.

## Time estimate
6-10 hours: 2 h reading, 3 h running/reading the code, 3-5 h exercises. Needs an NVIDIA GPU, compute capability >= 7.0 for WMMA, >= 8.0 for the PTX/ldmatrix/BF16 files.

## Lesson list
1. Why tensor cores exist (the energy and instruction-overhead argument)
2. Number formats: FP32, TF32, FP16, BF16, FP8, FP4, INT8
3. Mixed precision: low-precision inputs, high-precision accumulation
4. The hardware model: a warp-level matrix multiply-accumulate (MMA)
5. WMMA API (C++)
6. Fragment layouts and `mma.sync` PTX
7. `ldmatrix` and shared memory feeding tensor cores
8. From one tile to a real GEMM: what the baseline lacks
9. Hopper: `wgmma`, TMA, warp groups (conceptual)
10. Blackwell: `tcgen05`, tensor memory, FP4/FP6 (conceptual)
11. Which API do I use? (cuBLAS / CUTLASS / Triton / WMMA / PTX)

Code map: `code/query_tensorcore.cu` (L4), `wmma_basic.cu` (L5), `wmma_gemm.cu` (L5/L8), `mma_ptx.cu` (L6), `ldmatrix_demo.cu` (L7), `precision_explorer.py` (L2/L3).

---

## Lesson 1 - Why tensor cores exist

### Intuition
A normal GPU "CUDA core" does one scalar fused multiply-add (FMA: `d = a*b + c`) per instruction per thread. Most of the energy of that FMA is not the arithmetic - it is fetching the instruction, decoding it, and reading/writing the register file. Deep learning is dominated by matrix multiplication, where the *same* operands are reused many times. So hardware designers built a unit that does a **whole small matrix multiply in one instruction**: the instruction/register overhead is paid once for hundreds or thousands of FMAs.

### Diagram
```
CUDA-core FMA path (one instruction -> 1 FMA per thread, 32 per warp)
  fetch/decode -> read 3 regs -> [ FMA ] -> write 1 reg        => 32 FMAs

Tensor-core path (one mma instruction per warp, e.g. m16n8k16)
  fetch/decode -> read A,B,C fragments -> [ 16x8x16 dot-product array ] -> write D
                                                                 => 16*8*16 = 2048 FMAs
  overhead amortised over 64x more math than the 32 FMAs above
```

### Cost model with worked numbers
- FMAs in an `m x n x k` MMA = m*n*k. FLOPs = 2*m*n*k (one multiply + one add).
- `m16n8k16`: 16*8*16 = 2048 FMAs = 4096 FLOPs per instruction per warp.
- Published spec examples (verify on NVIDIA's datasheets; these are what I recall): A100 FP32 (CUDA cores) 19.5 TFLOP/s vs FP16/BF16 tensor dense 312 TFLOP/s -> **16x**. A100 TF32 tensor dense 156 TFLOP/s. H100 SXM FP16 dense is roughly 3x A100's (published figure near 989 TFLOP/s dense; sparsity figures are 2x larger and are *not* what you get on dense matrices - beware headline numbers that include 2:4 sparsity).
- Arithmetic intensity (FLOPs per byte moved) needed to be compute-bound = peak FLOP/s / memory bytes/s. Example with *round illustrative* values: 300 TFLOP/s and 1.5 TB/s -> 200 FLOP/byte. A tiled GEMM tile of BMxBN with FP16 inputs has intensity ~ BM*BN/(BM+BN) FLOP/byte per K-step (2*BM*BN*BK FLOPs over 2*(BM+BN)*BK bytes), so 128x128 gives 64 FLOP/B from global memory alone - which is why tensor-core kernels *must* use shared memory/registers heavily and why Hopper added TMA and larger tiles (L9).

> **What the hardware does:** a tensor core is a small fixed-function array of multipliers and an adder tree. It receives A, B, C tiles from registers (Volta-Ampere) and produces D. You do not program its inner workings; you issue an MMA instruction and the warp's 32 threads each supply a slice of the operands.

### Code
Run `code/query_tensorcore.cu` to see your GPU's generation. Expected: a line per GPU with compute capability and a feature list (reasoning: pure property queries).

---

## Lesson 2 - Number formats

### Intuition
A floating-point number = sign, exponent (range), mantissa (precision). Cutting bits saves memory bandwidth, cache, and silicon area; the trade is range vs precision. Neural nets tolerate low *precision* well (noise-like errors average out) but tolerate low *range* badly (overflow/underflow destroys training).

### Table
| Format | Bits | Sign/Exp/Mant | Approx. max finite | Notes |
|---|---|---|---|---|
| FP32 | 32 | 1/8/23 | 3.4e38 | Reference; CUDA cores |
| TF32 | stored in 32-bit, 19 used | 1/8/10 | 3.4e38 | FP32 range, FP16 precision. Ampere+. Inputs rounded, FP32 storage |
| FP16 | 16 | 1/5/10 | 65504 | Precise, narrow range -> loss scaling in training |
| BF16 | 16 | 1/8/7 | 3.4e38 | FP32 range, coarse precision; no loss scaling usually |
| FP8 E4M3 | 8 | 1/4/3 | 448 | Precision-leaning; weights/activations (Ada/Hopper+) |
| FP8 E5M2 | 8 | 1/5/2 | 57344 | Range-leaning; gradients |
| FP4 (e.g. E2M1) | 4 | 1/2/1 | 6 | Blackwell-era; needs per-block scale factors (microscaling style) - check docs for exact variants (e.g. NVFP4, MXFP4) |
| INT8 | 8 | integer -128..127 | 127 | Needs scale factors (quantisation); INT32 accumulate |

Relative precision (machine epsilon, ~2^-mantissa_bits): FP16 ~ 1e-3 (2^-10 ~ 9.8e-4), BF16 ~ 8e-3 (2^-7), TF32 same as FP16, FP8 E4M3 ~ 0.125 (2^-3).

### Diagram - bit layouts
```
FP32 : S EEEEEEEE MMMMMMMMMMMMMMMMMMMMMMM
TF32 : S EEEEEEEE MMMMMMMMMM            (low 13 mantissa bits ignored)
BF16 : S EEEEEEEE MMMMMMM               <- top 16 bits of an FP32!
FP16 : S EEEEE    MMMMMMMMMM
E4M3 : S EEEE MMM
E5M2 : S EEEEE MM
```
Worked example: BF16 is literally the top 16 bits of FP32, so FP32->BF16 is truncation (or rounding) of 16 bits; FP16 needs real exponent re-biasing, which is why FP32 values over 65504 become `inf` in FP16 but not BF16.

### Code
`python3 code/precision_explorer.py` prints how 1/3, pi, 1000.1, 70000, 1e-8 look in each format. Expected (by reasoning): 70000 -> `inf` in FP16 only; 1e-8 -> 0 in FP16 (underflow; smallest subnormal ~6e-8) but nonzero in BF16/TF32. Rounding is round-to-nearest in my emulation; E4M3 uses nearest-grid lookup so ties may differ from hardware.

---

## Lesson 3 - Mixed precision: low in, high accumulate

### Intuition
Summing 4096 products in FP16: once the running sum is ~100, adding a 0.001-sized product is below FP16's resolution (spacing near 100 is 2^-4 = 0.0625) and is lost. So tensor cores take FP16/BF16/FP8 **inputs** but **accumulate in FP32** (or INT32 for INT8). Error comes mostly from rounding inputs once, not from thousands of additions.

### Before/after
```
All-FP16 accumulate:  s = fp16(s + a_i*b_i)    error grows ~ with N, stalls large sums
Mixed:                s_fp32 += fp32(a_i*b_i)  (a_i,b_i are FP16)   error ~ input rounding only
```
### Cost model
Memory bytes for a 4096x4096 matrix: FP32 64 MiB, FP16/BF16 32 MiB, FP8 16 MiB, FP4 8 MiB (plus scale factors). Bandwidth-bound kernels (decode-phase LLM inference reading weights) speed up roughly in proportion to bytes shrunk; compute-bound kernels gain from higher tensor throughput per format (typically ~2x per halving of width on hardware that supports it).

### Hardware callout
Note: FP8 on Hopper has been reported to accumulate with limited internal precision in some modes; libraries compensate with periodic higher-precision promotion. Treat as "check docs / DeepSeek-V3 paper and CUTLASS notes" rather than a rule.

### Code
The second half of `precision_explorer.py` does the dot-product experiment. Expected: error with FP16 accumulate is much larger than with FP32 accumulate for every input format. (Magnitudes depend on the random seed; none quoted.)

---

## Lesson 4 - Hardware model

### Intuition
A tensor-core MMA is a **warp-wide** operation: all 32 threads participate, each holding a slice of A, B, C (a *fragment*) in registers. D = A*B + C for fixed tile shapes.

### Tables
| Generation (sm) | Example instruction shape (FP16) | Issued by | Operands from |
|---|---|---|---|
| Volta (70) | m8n8k4 (quad-pair) | warp (legacy) | registers |
| Turing (75) | m16n8k8, INT8/INT4 | warp | registers |
| Ampere (80/86) | m16n8k16 (+BF16, TF32 m16n8k8) | warp (`mma.sync`) | registers; `cp.async` + `ldmatrix` feed |
| Ada (89) | adds FP8 | warp | registers |
| Hopper (90a) | wgmma m64nNk16 (N up to 256) | **warp group** (4 warps, async) | A: regs or smem, B: smem; D in regs |
| Blackwell (100) | tcgen05.mma, single-thread issue | one thread | A,B smem (A maybe tensor memory), D in **tensor memory** |

(Shapes from memory of the PTX ISA; verify the exact legal shape/type combos in the PTX ISA "mma" and "wgmma" sections.)

### Diagram - warp, fragment, tile
```
        warp (32 threads)                     output tile D (16 x 8)
  lane0 lane1 ... lane31   each lane holds   +--------------------+
   |     |         |       4 floats of D --> | 128 values = 32x4  |
   v     v         v                         +--------------------+
  [ one mma.sync instruction: all lanes cooperate ]
```
Worked: D tile 16x8 = 128 FP32 values / 32 lanes = 4 per lane (matches `c[4]` in `mma_ptx.cu`). A tile 16x16 FP16 = 256 halves / 32 = 8 per lane = 4 32-bit registers. B tile 16x8 = 128 halves / 32 = 4 per lane = 2 registers.

### Code
`query_tensorcore.cu` - see L1.

---

## Lesson 5 - WMMA API

### Intuition
WMMA ("Warp Matrix Multiply Accumulate") is the portable C++ layer (`#include <mma.h>`, namespace `nvcuda::wmma`). You declare *fragments*, load them from memory, call `mma_sync`, store. The compiler picks the registers and instruction. You cannot know which element sits in which thread - fragments are opaque (except that you may apply the same elementwise op to all `fragment.x[i]` for accumulators, e.g. scaling).

### API (real names)
`wmma::fragment<Use, M, N, K, T, Layout>` with Use in `matrix_a`, `matrix_b`, `accumulator`; `wmma::fill_fragment`, `wmma::load_matrix_sync(frag, ptr, ldm [, layout])`, `wmma::mma_sync(d, a, b, c)`, `wmma::store_matrix_sync(ptr, frag, ldm, layout)`. Layouts: `wmma::row_major`, `wmma::col_major`, `wmma::mem_row_major`, `wmma::mem_col_major`. Common FP16 shape: 16x16x16 (also 32x8x16, 8x32x16). TF32 uses 16x16x8 with `wmma::precision::tf32` fragment type and `wmma::__float_to_tf32` (check the Programming Guide section on "Warp Matrix Functions" for the full table of supported types/shapes).

### Diagram
```
 A (MxK, FP16)      B (KxN, FP16)           C (MxN, FP32)
 +----+              +----+                 +--+
 |tile| rows tileM   |tile| cols tileN      |  |  <- one warp computes one 16x16 tile
 +----+  ---------->  +----+  ------------> +--+
   loop k += 16:  load a(tileM,k), load b(k,tileN), mma_sync(acc,a,b,acc)
```
### Cost model
Tile 16x16x16 = 4096 FMAs per `mma_sync` (WMMA may split it into two m16n8k16 hardware ops on Ampere - an implementation detail). For GEMM M=N=K=1024: tiles = 64*64 = 4096 warps; K-steps = 64; total `mma_sync` calls = 262,144; FLOPs = 2*1024^3 = 2.15e9.

### Pitfalls
- All 32 threads of the warp must reach each `*_sync` call (no divergence around it).
- `ldm` must be a multiple of 8 for 16-bit types (16 bytes) - it is a hardware alignment requirement; pointers must be 256-bit (32-byte) aligned per the guide (verify).
- Dimensions here must be multiples of 16; real code pads or predicates.

### Code
`wmma_basic.cu`: 1 warp, 1 tile, small-integer data so results are exact: expected max error 0 (or ~1e-6 at worst). `wmma_gemm.cu`: baseline GEMM. Expected: PASS; speed well below peak because every warp re-reads A,B from global memory (no reuse across warps, no shared memory). Reasoning: each warp loads 2 tiles of 512 B per K-step for 4096 FMAs.

---

## Lesson 6 - Fragment layouts and mma.sync PTX

### Intuition
PTX (Parallel Thread Execution) is NVIDIA's virtual assembly. `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` means: warp-synchronous, tile 16x8x16, A row-major, B column-major, FP32 accumulator and D, FP16 A and B. Using it means *you* load fragments in the exact layout, which lets you reorder data (e.g. load straight from shared memory with `ldmatrix`) and fuse dequantisation in registers - the reason CUTLASS and FlashAttention use it.

### Layout (m16n8k16, FP16) - lane = threadIdx.x % 32, `g = lane/4`, `t = lane%4`
```
A (16 x 16): 4 registers, each holds 2 consecutive-column halves
  a0: (row g   , cols 2t,2t+1)      a1: (row g+8 , cols 2t,2t+1)
  a2: (row g   , cols 2t+8,2t+9)    a3: (row g+8 , cols 2t+8,2t+9)

B (16 x 8): 2 registers, each holds 2 consecutive-ROW halves of column g
  b0: (rows 2t,2t+1 , col g)        b1: (rows 2t+8,2t+9 , col g)

C/D (16 x 8, FP32): 4 registers
  c0:(g,2t) c1:(g,2t+1) c2:(g+8,2t) c3:(g+8,2t+1)
```
Picture of A's ownership for the top-left 8x8 block (cell = lane): row g is owned by lanes 4g..4g+3; lane 4g+t owns columns 2t,2t+1.
```
        col: 0 1 | 2 3 | 4 5 | 6 7
 row 0      L0   | L1  | L2  | L3
 row 1      L4   | L5  | L6  | L7
 ...
 row 7      L28  | L29 | L30 | L31
```
Note: the order a1/a2 (rows+8 before cols+8) is how the PTX ISA numbers the `.f16x2` registers as I recall it; `mma_ptx.cu` uses that order and `ldmatrix_demo.cu` cross-checks it with hardware-defined ldmatrix output. **If either test reports FAIL on your GPU, consult the PTX ISA section "Matrix Fragments for mma.m16n8k16 with floating point type" - that is the authority, not this text.**

### Cost model
One instruction: 16*8*16 = 2048 FMAs. A100 per-SM tensor FP16 rate (published peak 312 TFLOP/s, 108 SMs, ~1.41 GHz boost): 312e12 / (108 * 1.41e9) ~= 2049 FLOPs/clock/SM... i.e. ~1024 FMAs/clk/SM, i.e. one m16n8k16 every ~2 clocks per SM across its 4 tensor cores (each doing ~one per 8 clocks). (Back-of-envelope; confirm against the architecture whitepaper.)

### Code
`mma_ptx.cu`: one warp, builds fragments by formula, inline `asm volatile`, writes D by formula. Expected: `PASS max err 0`. Reasoning: inputs are small integers; products/sums exact in FP32.

---

## Lesson 7 - ldmatrix and shared memory

### Intuition
Building fragments from global memory element-by-element (as `mma_ptx.cu` does for clarity) is slow: each lane reads scattered 2-byte pairs. Real kernels stage tiles in shared memory (fast on-chip scratchpad shared by a block) and use **`ldmatrix`**: one instruction where the 32 lanes provide row addresses (8 lanes per 8x8 matrix of 16-bit elements) and hardware *distributes* the data so each lane receives exactly the pieces the MMA wants.

### Diagram (`.x4`: four 8x8 matrices)
```
shared memory tile 16x16 halves            lane addresses supplied
  cols 0-7   cols 8-15                      lanes 0-7  -> matrix0 rows (rows 0-7 , cols 0-7 )
 +--------+--------+  rows 0-7              lanes 8-15 -> matrix1 rows (rows 8-15, cols 0-7 )
 |  M0    |  M2    |                        lanes 16-23-> matrix2 rows (rows 0-7 , cols 8-15)
 +--------+--------+  rows 8-15             lanes 24-31-> matrix3 rows (rows 8-15, cols 8-15)
 |  M1    |  M3    |                        result regs r0..r3 = a0..a3 of the MMA A fragment
 +--------+--------+
```
Variants: `.x1/.x2/.x4` (1/2/4 matrices) and `.trans` (transposed delivery - used to get B in the "col" layout from row-major shared memory).

### Bank conflicts
Shared memory has 32 banks of 4 bytes. An ldmatrix 8x8 phase reads 8 rows x 16 B = 128 B, which is conflict-free only if the 8 rows land on 8 disjoint groups of 4 banks. With a 16-half (32 B) row stride, row i starts at bank (8*i) % 32, so rows i and i+4 hit the same banks: a 2-way conflict. Padding each row by 8 halves (row stride 48 B -> bank offset 12*i % 32 gives starts 0,12,24,4,16,28,8,20, each covering 4 banks, all disjoint) removes it; XOR swizzling achieves the same without wasting space. Verify by hand in exercise E7 and with Nsight Compute's shared-memory conflict metrics.

### Code
`ldmatrix_demo.cu`: copies a tile to shared memory, loads with `ldmatrix.x4`, compares with the formula fragment. Expected `PASS`. It intentionally does not optimise bank conflicts.

---

## Lesson 8 - From one tile to a real GEMM

### What `wmma_gemm.cu` lacks (before/after)
| Aspect | Baseline here | Production kernel |
|---|---|---|
| Work per block | 1 warp, 1 16x16 tile | e.g. 128x128 (or larger) block tile, 4-8 warps |
| Global loads | each warp re-reads A/B rows | cooperative loads into shared mem, reused by all warps |
| Latency hiding | none | multi-stage pipeline with `cp.async` (Ampere) / TMA (Hopper) |
| Smem reads | n/a | `ldmatrix` with swizzled/padded layout |
| Epilogue | store FP32 | fused bias/activation/convert to FP16 |
| Tail handling | multiple of 16 only | predication |

### Worked reuse arithmetic
Block tile 128x128, BK=32, FP16: loads per K-step = (128+128)*32*2 B = 16 KiB; FLOPs = 2*128*128*32 = 1.05e6 -> 64 FLOP/B from global. Naive 16x16 tile per warp: loads (16+16)*16*2 = 1 KiB per 8192 FLOP = 8 FLOP/B. So 8x less global traffic per FLOP (L2/L1 caches blunt this a bit in practice).

### Next
See curriculum modules 23-gemm-ladder, 25-cublas-and-cublaslt and 26-cutlass-and-cute for the full ladder; exercises here guide a shared-memory version.

---

## Lesson 9 - Hopper (conceptual)

### Intuition
At Hopper-class speeds, a single warp cannot issue MMAs and also move data fast enough. Hopper makes both **asynchronous and larger**:
- **TMA (Tensor Memory Accelerator):** a copy engine. One thread issues a descriptor-based bulk copy of a multi-dimensional tile global<->shared; it handles address calculation, bounds (out-of-range filled with zeros) and optionally swizzling. Completion is tracked with shared-memory barriers (mbarrier). Frees threads from address arithmetic and register pressure.
- **wgmma:** `wgmma.mma_async` - issued by a **warp group** (4 contiguous warps = 128 threads), tile like m64nNk16, reads B (and optionally A) directly from shared memory, accumulates in registers, completes asynchronously (wait with `wgmma.wait_group`). Requires compiling for `sm_90a`.
- Also: thread block **clusters** and **distributed shared memory** (blocks in a cluster can read each other's smem), and TMA **multicast** to load a tile once for several blocks.

### Diagram - producer/consumer
```
 producer warp(s)                       consumer warp group(s)
 TMA load A,B stage s  ----smem ring---> wgmma on stage s   (async)
 (mbarrier arrive)     <--- empty ------ release stage s
   stages: [0][1][2][3]   loads of stage s+1.. overlap wgmma of stage s
```
### Cost model
Accumulator for 128x256 FP32 tile = 32768 values = 128 KiB across 128 threads... = 256 regs/thread - hence two consumer warp groups each owning 64 rows or so, a common design (check CUTLASS docs for exact tile configs).

### Honesty
The above is conceptual. Exact PTX syntax, descriptor formats and legal shapes: PTX ISA document, CUTLASS repository's Hopper examples (e.g. the `examples/` folder on Hopper GEMM), and the CUDA C++ Programming Guide sections on asynchronous copies and clusters. No code is provided here for these because I could not validate it.

---

## Lesson 10 - Blackwell (conceptual)

- **tcgen05** instruction family (5th-gen tensor cores). The MMA (`tcgen05.mma`) is issued by a **single thread**, not a warp/warp group; accumulators live in **Tensor Memory (TMEM)**, a new on-SM memory, not in registers. This frees registers and lets epilogue warps read results with `tcgen05.ld` while the next MMA runs.
- Operands A, B come from shared memory (A may come from TMEM in some variants).
- Pairs of SMs (CTA pair) can cooperate on one larger MMA (`cta_group::2`) - verify naming in PTX ISA.
- Formats: adds FP4 and FP6, with **block-scaled** MMA (microscaling) where hardware applies per-block scale factors (e.g. per 16 or 32 elements) during the multiply. This is how 4-bit stays accurate.
- Compute-capability note: data-center Blackwell is sm_100-family; consumer parts differ and may lack some features. Check `query_tensorcore.cu` and docs.

```
Hopper : regs <- wgmma(smem A,B) -> regs (accumulators in registers)
Blackwell: smem A,B --tcgen05.mma (1 thread issues)--> TMEM accum --tcgen05.ld--> regs --> epilogue
```
Again: conceptual only; read the PTX ISA tcgen05 chapter and CUTLASS's CuTe/Blackwell material for details.

---

## Lesson 11 - Which API should I use?

| Need | Use | Why |
|---|---|---|
| Standard GEMM | cuBLAS / cuBLASLt | tuned per arch, heuristics, epilogues |
| Custom fused GEMM variants | CUTLASS / CuTe | templates exposing tiles, pipelines, wgmma/tcgen05 |
| Fast custom kernel, Python | Triton (`tl.dot` maps to tensor cores) | much less code |
| Learning / small ops | WMMA | portable, simple |
| Max control (FlashAttention-style, quantised kernels) | `mma.sync`/`wgmma` PTX or CuTe | fragment-level fusion |

Decision rule: start with the library; write your own only when you need a fusion it lacks. Always profile (Nsight Compute: look at the tensor pipe utilisation metrics - names vary by version, check the profiler docs).

---

## Expected-behaviour summary (all UNTESTED here)
| File | Build | Expected |
|---|---|---|
| query_tensorcore.cu | `nvcc -O2 -o q query_tensorcore.cu` | capability + feature list |
| wmma_basic.cu | `nvcc -arch=sm_80 ...` | max abs error ~0 |
| wmma_gemm.cu | `nvcc -O3 -arch=sm_80 ...` | PASS; TFLOP/s well below peak |
| mma_ptx.cu | sm_80+ | PASS err 0 |
| ldmatrix_demo.cu | sm_80+ | PASS |
| precision_explorer.py | `python3` + numpy | table; fp16 70000->inf |

Replace `sm_80` with your architecture (e.g. `sm_86`, `sm_89`; do not use `sm_90` for these files - they run fine on it but wgmma would need `sm_90a`).

## References (titles only, check yourself)
CUDA C++ Programming Guide (Warp Matrix Functions; Asynchronous Data Copies; Thread Block Clusters); PTX ISA (mma, ldmatrix, wgmma, tcgen05 sections); NVIDIA A100 / H100 architecture whitepapers; CUTLASS repository docs and examples; "Mixed Precision Training" (Micikevicius et al.); "FP8 Formats for Deep Learning" (Micikevicius et al.); the OCP Microscaling Formats specification.
