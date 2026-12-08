# CUDA Visual Handbook

A hands-on CUDA course: runnable programs plus an interactive infographic page for every folder.
It's plain HTML/CSS/JS with no build step and no frameworks.

**Open the handbook:** `make serve`, then visit <http://localhost:8000>. The landing page (`index.html`) links to every chapter.
Each folder's `index.html` explains its own code with:

- **The idea**: a diagram of the algorithm, built from the real kernel and launch configuration
- **Where the data lives**: host → HBM/global → L2 → shared memory → registers, with byte counts
- **Step through**: an animation of threads, warps and blocks doing the work
- **The code**: the key kernel lines, annotated
- **Performance intuition**: bytes, FLOPs and arithmetic intensity, with sliders
- **Real run on GPU**: the actual output from the verification run (`results/`)

| Part | Folders |
|---|---|
| I · Foundations | `001`–`017` (vector add → Game of Life) |
| I-B · Core algorithms & DL kernels | `018`–`026` (Blelloch/Hillis-Steele scan, 1D conv, coalesced matmul, online softmax, Batch/Instance/LayerNorm, kernel fusion, FlashAttention 1·2·3, Winograd, im2col) |
| II · Performance engineering | `curriculum/20`–`27` (profiling, memory, GEMM, tensor cores, cuBLAS, CUTLASS, libraries) |
| III · LLM inference | `curriculum/28`–`34` (Triton, attention, KV cache, quantization, serving, multi-GPU, capstones) |
| IV · Parallel algorithms | `curriculum/35`–`40` (design, sorting, graphs, sparse/dense LA, scientific, inference algorithms) |
| V · Deep-dive visuals | `curriculum/visual/`, `visual-guide/` |

## Build and verify everything

Requirements: Linux, an NVIDIA GPU and driver, and a CUDA toolkit that matches the driver (`nvidia-smi` shows the version).

```bash
sudo apt-get install -y cuda-toolkit-13-0 libnccl2 libnccl-dev python3-dev   # from NVIDIA's apt repo
make setup        # Python venv (torch, triton, cupy, numba, cudf) + CUTLASS headers
make all          # build and run every .cu and .py → results/results.tsv + results/logs/
make run F=004    # just the paths containing "004"
```

`tools/run_all.sh` compiles each `.cu` that has a `main` with `nvcc -arch=native`, runs it, and records one of these statuses:

- **PASS**: built and ran without errors
- **FAIL**: the program exited with an error
- **BUILD**: it didn't compile
- **CHECK**: the output mentions an error
- **SKIP**: it needs hardware this machine doesn't have

Python files can carry `# RUN_ARGS:`, `# RUN_SH:` or `# RUN_SKIP:` directives in their first lines.

### Last verification

RTX 4070 Laptop GPU (sm_89, 8 GB), driver 580, CUDA 13.0, Ubuntu 24.04. See `results/results.tsv`.
Four items can't run on a single Ada GPU and are marked SKIP:

- a Hopper-only CUTLASS 3.x kernel (needs sm_90a)
- two programs that need 2+ GPUs (NCCL all-reduce, P2P bandwidth)
- a load tester that needs a live inference server

Some older READMEs in `curriculum/` still say their code was written untested. `results/` has the current status.

---
Unofficial learning handbook. CUDA and NVIDIA are trademarks of NVIDIA Corporation.
