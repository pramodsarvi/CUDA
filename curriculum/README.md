# CUDA to Inference Engineering: a Zero-to-Hero Curriculum

Modules **20-40** continue the repo's hands-on examples **001-017** (kernel launch, tiling, scan, warp shuffle, transpose, sort, stencil). Finish those first, or at least skim them. The curriculum takes you from "I can write a CUDA kernel" to intermediate-level work in kernel optimisation, NVIDIA libraries and GEMM, and LLM inference engineering.

> **Read this first: nothing here has run on a GPU.** Every module was written and reviewed without `nvcc` or a GPU. Reviewers read the code and checked the arithmetic. Python CPU simulators were run in some modules, as the status table says. Treat every `.cu` file as a first draft that may need compiler fixes. Treat performance numbers as formulas or illustrative ranges. Your own measurements beat this text. Hardware figures (H100 TFLOP/s and so on) are recalled from public specs, so check them against the datasheets.

## Learning-path diagram

```mermaid
flowchart TD
  EX["001-017 repo examples"] --> M20["20 Profiling + roofline"]
  M20 --> M21["21 Memory optimisation"]
  M21 --> M22["22 Reduction/scan ladder"]
  M21 --> M23["23 GEMM ladder"]
  M22 --> M23
  M23 --> M24["24 Tensor cores"]
  M23 --> M25["25 cuBLAS / cuBLASLt"]
  M24 --> M25
  M24 --> M26["26 CUTLASS + CuTe"]
  M25 --> M26
  EX --> M27["27 NVIDIA library tour"]
  M20 --> M28["28 Triton + DSLs"]
  M22 --> M29["29 Attention + fused kernels"]
  M28 --> M29
  M24 --> M29
  EX --> M30["30 LLM inference fundamentals"]
  M30 --> M31["31 Quantization"]
  M30 --> M32["32 Engines + serving"]
  M29 --> M32
  M32 --> M33["33 Multi-GPU + distributed"]
  M27 --> M33
  M26 --> M34["34 Capstones + career"]
  M29 --> M34
  M31 --> M34
  M33 --> M34
  EX --> M35["35 Parallel algorithm design"]
  M35 --> M36["36 Sorting"]
  M35 --> M37["37 Graphs"]
  M35 --> M38["38 Sparse + dense linear algebra"]
  M35 --> M39["39 Scientific + classic"]
  M30 --> M40["40 Inference algorithms"]
  M29 --> M40
```

ASCII version of the same idea:

```
001-017 --> 20 --> 21 --> 22 --+--> 23 --> 24 --> 25 --> 26 --+
                                |                             |
                                +--> 29 (also needs 24, 28)   +--> 34
001-017 --> 30 --> 31 ---------------------------------------+
                \-> 32 (needs 29) --> 33 ---------------------+
001-017 --> 27 (library tour; feeds 33)     20 --> 28 --> 29
001-017 --> 35 --> 36 / 37 / 38 / 39        30 + 29 --> 40
```

Modules 35-40 are an algorithm-design side branch. Each algorithm is taught in the same steps: serial baseline, why it does not map to a GPU, the redesign, a diagram, work/span/traffic analysis, code, and pitfalls.

## Three tracks

| Track | Order | Goal |
|---|---|---|
| **A. Kernel optimisation** | 20, 21, 22, 23, 24, 28, 29, 35, then 36-39 as you like | Write and profile fast kernels, reach a stated percentage of cuBLAS on GEMM, write a fused attention kernel |
| **B. NVIDIA libraries and GEMM** | 20, 23 (skim 21 first), 25, 24, 26, 27, 28 | Call cuBLAS/cuBLASLt correctly, read CUTLASS/CuTe, pick the right library before writing a kernel |
| **C. Inference engineering** | 30, 31, 32, 40, 33, then 20, 21 and 29 for kernel depth | Size and serve LLMs, know quantization, batching, paged KV, speculation and parallelism |

All tracks end at **34 (capstones)**. If you can do only one track and have little time, do C. It needs the least GPU access.

## Modules at a glance

Status is explained in the next section.

| # | Module | One-liner | Time |
|---|---|---|---|
| 20 | [profiling-and-roofline](20-profiling-and-roofline/) | Honest timing, Nsight Systems/Compute, roofline, occupancy, streams, graphs | 8-12 h |
| 21 | [memory-optimisation](21-memory-optimisation/) | Coalescing, vector loads, bank conflicts, cp.async, spills, the memory-bound ladder | 10-14 h |
| 22 | [reduction-scan-ladder](22-reduction-scan-ladder/) | Reduction v0 to v7, scan, online softmax, CUB | 8-12 h |
| 23 | [gemm-ladder](23-gemm-ladder/) | Eight FP32 GEMM kernels from naive to cp.async, compared with cuBLAS | 12-18 h |
| 24 | [tensor-cores](24-tensor-cores/) | Number formats, WMMA, mma.sync, ldmatrix; Hopper/Blackwell concepts | 6-10 h |
| 25 | [cublas-and-cublaslt](25-cublas-and-cublaslt/) | Column-major trap, GemmEx, batched, epilogues, FP8, honest benchmarking | 10-14 h |
| 26 | [cutlass-and-cute](26-cutlass-and-cute/) | Tile hierarchy, CUTLASS 2.x/3.x, CuTe layouts and algebra, epilogues | 25-35 h |
| 27 | [nvidia-library-tour](27-nvidia-library-tour/) | Thrust, CUB, libcu++, cuRAND, cuFFT, cuSPARSE, cuSOLVER, cuDNN, NCCL, data pipelines | 12-16 h |
| 28 | [triton-and-kernel-dsls](28-triton-and-kernel-dsls/) | Triton, autotuning, Numba/CuPy, torch.compile, CuTe DSL and friends | see module |
| 29 | [attention-and-fused-kernels](29-attention-and-fused-kernels/) | Softmax, norms, RoPE, FlashAttention 1-3, Flash-Decoding, GQA/MLA | 18-25 h |
| 30 | [llm-inference-fundamentals](30-llm-inference-fundamentals/) | Prefill vs decode, KV cache math, decode roofline, batching, capacity planning | 6-9 h |
| 31 | [quantization](31-quantization/) | INT8/FP8/FP4, MXFP4/NVFP4, SmoothQuant, AWQ, GPTQ, KV-cache quantization | 14-20 h |
| 32 | [inference-engines-and-serving](32-inference-engines-and-serving/) | Continuous batching, paged KV, prefix cache, scheduling, speculation, load testing | 25-35 h |
| 33 | [multi-gpu-and-distributed-inference](33-multi-gpu-and-distributed-inference/) | Interconnects, NCCL, all-reduce cost, TP/PP/EP, disaggregated prefill/decode | 12-16 h |
| 34 | [capstones-and-career-path](34-capstones-and-career-path/) | Four portfolio projects, rubrics, interview questions, 12-24 week schedule | 12-24 weeks (project-based) |
| 35 | [parallel-algorithm-design](35-parallel-algorithm-design/) | Vocabulary, design flowchart, four worked redesigns | see module |
| 36 | [sorting-algorithms](36-sorting-algorithms/) | Odd-even, bitonic, merge-path, radix, sample sort, top-k | see module |
| 37 | [graph-algorithms](37-graph-algorithms/) | CSR, BFS, direction-optimising BFS, SSSP, CC, PageRank, load balance | see module |
| 38 | [sparse-and-dense-linear-algebra](38-sparse-and-dense-linear-algebra/) | SpMV formats, CG, blocked LU/Cholesky/QR, batched solves | see module |
| 39 | [scientific-and-classic-algorithms](39-scientific-and-classic-algorithms/) | Stencils, FFT, N-body, Monte Carlo, DP wavefront, string match, Floyd-Warshall | see module |
| 40 | [inference-algorithms](40-inference-algorithms/) | Online softmax, FlashAttention tiling, paged KV, radix cache, speculation proof, sampling, MoE routing | see module |

"See module" means the README has no single time estimate. Count roughly 6-12 hours each. That figure is my guess, not the authors'.

## Suggested 16-week schedule

About 10-15 hours per week. Modules 35-39 are optional electives. Use them as buffer weeks or in the final weeks.

| Week | Work | Notes |
|---|---|---|
| 1 | 20 profiling and roofline | Set up nsys/ncu or Colab. Do not skip this module. |
| 2 | 21 memory optimisation | Predict bytes moved before measuring |
| 3 | 22 reduction/scan ladder | Compare your best rung to CUB |
| 4 | 23 GEMM ladder, steps 1-4 | Type the kernels yourself |
| 5 | 23 steps 5-7, then 24 tensor cores | Compare against cuBLAS |
| 6 | 25 cuBLAS/cuBLASLt | Batched GEMM, epilogues, FP8 if you have sm_89+ |
| 7 | 26 CUTLASS/CuTe (first half) | The module is 25-35 h. Lessons 1-7 here. |
| 8 | 26 (second half), 27 library tour started | CuTe SGEMM, the CUTLASS profiler |
| 9 | 27 finish, 28 Triton | Pick the libraries relevant to your work |
| 10 | 29 attention and fused kernels | Hardest kernel week. Lessons 1-5 first. |
| 11 | 30 LLM inference fundamentals, then 31 start | CPU-only scripts work well here |
| 12 | 31 quantization finish | Toy SmoothQuant/AWQ/GPTQ |
| 13 | 32 inference engines, first half | Scheduler simulator, paged KV |
| 14 | 32 second half, 40 inference algorithms | Speculation, load testing |
| 15 | 33 multi-GPU | Cost models run on CPU. NCCL labs need 2+ GPUs. |
| 16 | 34 capstone start and write-up | Pick one of A-D. Continue past week 16 for more. |

Inference-first learners: do 30, 31, 32, 40, 33 in weeks 1-8, then 20, 21, 29 in weeks 9-12, then capstone A (a mini inference engine). Module 34 has its own 12-24 week schedule, so use it as a second opinion.

## Tooling and hardware prerequisites

- **Toolchain:** CUDA Toolkit (11.8 or later works for most files; use 12.x for FP8, grouped GEMM and newer APIs), a C++17 compiler, `nvcc`, Nsight Systems (`nsys`), Nsight Compute (`ncu`), `compute-sanitizer`. Python 3 with numpy for the simulators. PyTorch and Triton for modules 28-29. Triton needs a recent NVIDIA GPU. Check its docs for the minimum.
- **GPU feature needs:**
  - WMMA (module 24) needs compute capability 7.0 or higher.
  - `mma.sync`, `ldmatrix`, BF16 and `cp.async` need 8.0 or higher.
  - FP8 needs 8.9 or higher (Ada, Hopper). FP4 and Blackwell material is conceptual unless you have sm_100 or newer.
  - Multi-GPU labs (33) need 2+ GPUs with NCCL. Single-GPU runs only show the code compiling.
- **What runs with no GPU at all:** the Python scripts in 26 (`01_layout_sim.py`), 30, 31 (lessons 1-3), 32 (scheduler, speculation, paged allocator), 33 (cost models), 34 (the Python engine), 36 (trace simulator) and 40. These cover most of Track C.
- **No local GPU? Use a cloud one:**
  - **Google Colab:** a free T4 (sm_75) is enough for modules 20-23, 27 and 28 (Triton). It has no BF16 tensor cores, no `cp.async` and no FP8. Use `%%writefile` plus `nvcc`, or a CUDA-enabled notebook. Profiling with `ncu` is often restricted on shared notebooks, so check before you rely on it.
  - **Paid cloud (any provider with L4, A10G, A100 or H100):** an L4 or A10G (sm_89/sm_86) is the cheapest way to get Ampere/Ada features including FP8 on Ada. Rent an A100 or H100 for the Hopper-level modules (24, 26, 29) and two or more GPUs for module 33. Stop instances when you finish.
  - **Profiling:** `nsys` and `ncu` need driver permission for performance counters. Containers often block this. Fix that before you pay for long sessions.
  - **Without any GPU,** you can still read and run the simulators, but you cannot verify any kernel claims.

## Status and review verdicts (honest table)

"Fixed" means the reviewer found problems, fixed them, and found no more. It does not mean the code was run. **No `.cu` file in any module has been compiled or run.** Modules 35-40 have no review verdict in this index, so they are marked unreviewed.

| # | Verdict | Reviewer's main concerns |
|---|---|---|
| 20 | fixed | Nothing compiled or run. In `03_occupancy.cu`, `heavy` and `heavy_capped` probably compile to the same code, so the demo teaches little until you raise minBlocks. `04_streams_graphs.cu` includes `<nvtx3/nvToolsExt.h>` (CUDA 11+), and the file says to delete the NVTX lines if it fails. `07_profiling_commands.sh` pipes `ncu` to `head` under pipefail, which could abort on SIGPIPE. `nsys`/`ncu` flag spellings were not checked against your versions. |
| 21 | fixed | Nothing compiled or run. `__pipeline_memcpy_async`'s optional zero-fill 4th parameter and the claim that 16 B copies use `.cg` are unverified. Exercise E2 needs an n*stride-float buffer, which is huge at n=2^26, so reduce n. `05_registers_spills.cu` never launches `ilp_kernel`, so E7's harness is yours to write. The 4 KB kernel-argument limit is hedged, since newer toolkits raise it. |
| 22 | fixed | Nothing compiled or run. Kernels, Blelloch scan, online softmax merge and CUB signatures were checked by reading only. v7 timing includes its `cudaMemsetAsync`, so v7 is slightly penalised against v6. Speedup claims are labelled illustrative. Paper titles are unchecked. |
| 23 | fixed | Nothing compiled or run. Step 5 and 6 `Bs` reads probably have shared-memory bank conflicts that the text does not discuss. "Single-digit percent of cuBLAS" and "70-95% of cuBLAS" are illustrative. cuBLAS, `__pipeline_*`, wmma and ncu flag names are unchecked against the docs. |
| 24 | fixed | Nothing compiled or run. `mma.sync` m16n8k16 fragment layouts and `ldmatrix` mapping were checked against memory of the PTX ISA. Hardware numbers (A100 312, H100 989 TFLOP/s) are recalled. Hopper and Blackwell lessons are conceptual only, and wgmma/tcgen05 details are unverified. `wmma_gemm.cu` launches have no error check. `precision_explorer.py` was not run. |
| 25 | fixed | Nothing compiled or run. FP8 attributes, layout restrictions and the grouped GEMM API (CUDA 12.5 era) are recalled and flagged "verify". `code/05` assumes the `__nv_fp8_e4m3(float)` constructor saturates, and E9's "saturates above 448" depends on that. |
| 26 | fixed | Nothing compiled or run. `03_cute_sgemm.cu` looks sound but is written from memory of `sgemm_1`, and `make_gmem_ptr` may be deprecated in newer releases. The 3.x `CollectiveBuilder` argument order (05) and CuTe DSL launch syntax (06) are version-sensitive. EVT node names are hedged. `01_layout_sim.py` output matches the README tables. |
| 27 | fixed | Nothing compiled or run. libcu++ `fetch_max` on `atomic_ref` and `<cuda/std/algorithm>` depend on the toolkit version (fallback: `atomicMax`). NPP, nvJPEG, DALI, cuTENSOR and nvCOMP call sequences are outlines from memory. The nvCOMP worked example treats copy and decompress as sequential, so its 0.3 s figure is conservative. |
| 28 | fixed | Nothing compiled or run. Triton, CuTe DSL and Pallas APIs change fast (`best_config`, `tl.rsqrt`, `TRITON_INTERPRET`), so verify them against your installed versions. The grouped-ordering pid math was checked against the Triton tutorial pattern by reading. The Pallas placement in the Lesson 1 ladder is loose. |
| 29 | fixed | Nothing compiled or run. `05_flash_attention_fwd.cu` keeps q[64], o[64], s[32] per thread, so register spills are likely (already in the README and E6). The warp-per-row softmax claim for rows of hundreds to thousands of elements is unmeasured. The MLA width 576 (512+64) is recalled, so verify it. `07_online_softmax_and_kv.py` was traced by hand, not run. |
| 30 | fixed | `decode_gemv_bandwidth.cu` was never compiled or run. The Python scripts were run and the quoted numbers match, but the script docstrings still say UNTESTED, which is inconsistent. Model configs and Llama parameter counts are from memory, so check them against `config.json`. The 3.35 TB/s and 989 TFLOP/s H100 figures are illustrative. The paged allocator's `fork()` has no copy-on-write (Exercise 9). |
| 31 | fixed | The three `.cu` files were never compiled or run. The `__nv_fp8_e4m3(float)` constructor in 09 needs CUDA 11.8+. NVFP4/MXFP4 details, the "FP4 gives 2x compute vs FP8" claim and the Marlin and TensorRT-LLM descriptions are unchecked. On macOS, numpy may print spurious Accelerate matmul RuntimeWarnings. The SmoothQuant/AWQ orderings hold for default seeds only (see E3). In 01 the asymmetric demo returns zero_point=-128, which is legitimate but may confuse a beginner. |
| 32 | good | `mask_logits.cu` was read closely but not compiled. `load_test.py` was not run, since it needs a server. All CPU scripts were run and match the README (scheduler ITL max 408.8 vs 33.6 ms, TTFT 409 vs 550 ms, speculative speedup about 2.3x). `load_test.py` counts one SSE chunk as one token and uses placeholder prompts (disclosed). Engine flag names and engine strengths are hedged with "check the docs". |
| 33 | fixed | `nccl_allreduce.cu` and `p2p_bandwidth.cu` are untested (no GPU or NCCL). `tp_mlp_sim.py` and `moe_router.py` were not run (numpy missing), only reviewed. `ncclAlltoAll` availability depends on the NCCL version. Model shapes in `kv_transfer_cost.py` are from memory. |
| 34 | fixed | The `.cu` files were never compiled or run. The Python engine ran fine, with cached and recomputed tokens matching, and the rubric demo gives 71.25%. The int4 test's 1e-3 relative-error threshold could trip on rows where the true output is near zero. Blog titles in the reading list are "as I recall; verify". |
| 35-40 | not reviewed here | These modules exist, but no review verdict was supplied for this index. Their READMEs report that code was not compiled. Modules 36 and 40 say their algorithms were checked by Python simulators or by running `inference_algos.py`. Treat them as unreviewed drafts. |

## Working method (applies to every module)

1. Read the lesson, and predict the bytes moved or the FLOPs before running anything.
2. Run the CPU reference first, then the GPU kernel. Fix compile errors, since they are expected.
3. Measure with the honest-benchmarking rules from module 20 (warm-up, events, sync, several runs).
4. Explain the gap to the roofline or to cuBLAS in writing. That write-up is what capstones in 34 are graded on.

Back to the repo root: [../ROADMAP.md](../ROADMAP.md).

## Interactive pages

Open [visual/index.html](./visual/index.html) for 15 self-contained interactive pages showing how kernels touch memory on a real GPU (coalescing, banks, tiles, KV cache, collectives). Each card lists the modules it matches.
