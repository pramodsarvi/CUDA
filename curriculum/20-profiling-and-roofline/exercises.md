# Exercises - Module 20

Reminder: code in this module is untested; if something fails to compile, consult the CUDA docs and fix it - that is part of the exercise. "Expected outcome" describes what the hardware model predicts, not guaranteed numbers.

## Warm-up

### 1. Catch the lying timer (15 min)
Run `code/01_bench_harness.cu`. Change N by 4x up and down.
- Expected: the WRONG number stays ~constant and small (the first launch may include one-time load cost, so also try timing a second, warmed launch); the RIGHT median scales roughly linearly with N for large N.
- Hint: for small N the kernel is launch/latency-bound and scaling flattens.
- Deliverable: a 3-row table of N vs wrong ms vs right ms, and one sentence explaining the difference.

### 2. Find your own roofs (20 min)
Look up your GPU's FP32 peak (non-tensor) and DRAM bandwidth in NVIDIA's spec sheet. Compute machine balance. Then run the copy/scale kernel in `01_bench_harness.cu` and compute % of peak bandwidth.
- Expected: a streaming kernel reaches a large fraction (illustrative: 70-90%) of spec bandwidth.
- Hint: bytes = reads + writes. Use median, warm L2 vs cold.

### 3. Fix four bugs (30 min)
Run each case of `code/05_sanitizer_bugs.cu` under its named sanitizer tool, read the report, fix the bug, rerun to 0 errors.
- Expected: each tool names the kernel and the offending thread/address; after fixes, "0 errors".
- Hint: bug 4 can hang without the tool - run it only under `synccheck` and with a timeout.

## Core

### 4. Draw the roofline (45 min)
Run `02_roofline_kernels.cu > roofline.csv`, then `06_roofline_plot.py` with your peaks.
- Expected: rising segment then plateau; knee near (but not necessarily exactly at) your computed machine balance.
- Questions: At which ITERS does it stop being memory-bound? Does the plateau reach spec peak? If not, hypothesise why (hint: dependent FMA chain, latency, occupancy) and test by changing `blocks`/`threads` or adding a second independent chain.

### 5. Occupancy vs speed (45 min)
Predict, by hand, blocks/SM and occupancy for `heavy` at block size 256 using the register count from `-Xptxas -v` and your GPU's per-SM limits (CUDA docs: compute capability tables). Then run `03_occupancy.cu` and compare.
- Expected: hand calc within a block or so of the API; `light` timing is flat across block sizes once occupancy is moderate; `heavy` vs `heavy_capped` need not differ much.
- Hint: register allocation is granular; the API is the source of truth.

### 6. Nsight Systems on a repo example (60 min)
Profile your matrix-multiply or transpose example from the repo (005/014) with `nsys`. Add NVTX ranges around setup / H2D / kernel / D2H. Report % of wall time in each.
- Expected: for small problems, copies and context setup dominate; kernel is a small slice.
- Hint: `nsys stats` gives text tables; exclude the first launch (warm-up) when judging kernel time.

## Stretch

### 7. Roofline for a real kernel (90 min)
Pick a naive matmul and the tiled one (005) from the repo (write a naive one if the repo has none). Compute AI by hand for each (flops, DRAM bytes) at N=2048. Profile with `ncu`, read measured DRAM bytes, and place both on your roofline.
- Expected: tiled has higher AI and higher GFLOP/s; both likely below the flat roof.
- Hint: measured bytes may differ from your hand count because of caching; explain the difference.

### 8. Overlap or bust (90 min)
Modify Part A in `04_streams_graphs.cu`: vary NSTREAMS (1, 2, 4, 8, 16) and the kernel work (the literal `200` rounds passed to `busy`). Plot time vs NSTREAMS. Then replace `cudaMallocHost` with `malloc` and re-measure.
- Expected: gains with 2-4 streams that saturate; pageable memory loses most/all overlap.
- Hint: confirm in nsys. If copy time >> kernel time, overlap helps little - use the cost model.

### 9. Graph break-even (60 min)
In Part B, vary kernel work (add a loop in `tiny`) and K. Find the kernel duration at which graph speedup becomes negligible. Also time `cudaStreamEndCapture` + instantiate once.
- Expected: big speedup for ~microsecond kernels, none for ~100 us+ kernels; instantiate cost amortised after some number of replays.
- Hint: report replays-to-break-even = instantiate_cost / (plain_time - graph_time).

### 10. Write a diagnosis report (stretch, 2 h)
For one kernel of your choice, write a one-page report: nsys context, ncu Speed Of Light, bottleneck hypothesis, one change, before/after metrics. Include the hypothesis you had that turned out wrong, if any.

---

## Self-check quiz

1. Why does `t1 - t0` around a kernel launch with a CPU clock usually measure the wrong thing?
2. A kernel does 2 FLOPs and moves 12 bytes per element. What is its AI? With 20 TFLOP/s and 800 GB/s, is it memory- or compute-bound, and what is the best attainable GFLOP/s?
3. Define machine balance and compute it for the same machine.
4. A block of 128 threads uses 128 registers/thread; the SM has 65,536 registers and a 2048-thread limit. What block count does the register limit allow, and what occupancy results?
5. Why can lower occupancy still give higher performance?
6. Which tool answers "which kernel dominates runtime"? Which answers "why is this kernel stalling"?
7. Name two requirements for a host-to-device copy to overlap with a kernel.
8. When do CUDA Graphs not help?
9. Which sanitizer tool detects a missing `__syncthreads()` before a shared-memory read?
10. Ncu reports both Compute% and Memory% low. What is the likely class of bottleneck?

### Answers
1. Launches are asynchronous: the call returns after queuing, so you time launch overhead, not execution. Use events or synchronise first.
2. AI = 2/12 = 0.167 flop/B. Machine is memory-bound; attainable = 0.167 x 800 = 133 GFLOP/s.
3. P/B = 20,000 GFLOP/s / 800 GB/s = 25 flop/B.
4. 65,536 / (128 x 128) = 4 blocks = 512 threads -> 512/2048 = 25% occupancy.
5. Instruction-level parallelism and more registers per thread can hide latency with fewer warps; forcing higher occupancy can cause register spills and remove ILP.
6. Nsight Systems; Nsight Compute.
7. Pinned host memory and a non-default stream with `cudaMemcpyAsync` (also: enough free GPU resources, no hidden syncs).
8. When kernels are long (launch overhead is negligible), shapes/arguments change every step and can't be captured, or the bottleneck is inside a kernel.
9. `compute-sanitizer --tool racecheck`.
10. Latency-bound (insufficient parallelism/ILP, stalls such as long scoreboard, tiny grid, or occupancy limits).
