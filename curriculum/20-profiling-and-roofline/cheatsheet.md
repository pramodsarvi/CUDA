# Cheatsheet - Profiling & Roofline

**Workflow:** sanitizer (correct?) -> nsys (where is the time?) -> ncu (why slow?) -> change ONE thing -> re-measure.

**Honest timing:** events not CPU clocks; warm-up; many reps; median + spread; release build (`-O3`, `-lineinfo` ok); check errors; consume results; say whether L2 was warm or cold.

**Formulas**
- effective BW = bytes (read+write) / time
- GFLOP/s = flops / time (FMA = 2)
- AI = flops / DRAM bytes
- attainable = min(P, AI x B); machine balance = P / B
- Little: bytes in flight = bandwidth x latency
- occupancy = resident warps / max warps per SM; limiter = min(threads, regs, smem, blocks)
- Amdahl: speedup bound = 1 / (1 - f + f/s)

**Reference AI (float):** vec add 1/12 = 0.083; SAXPY 2/12 = 0.167; tiled matmul with tile T: ~ T/4 flop/B; ideal big GEMM: grows with N.

**Commands**
```
nvcc -O3 -lineinfo -Xptxas -v f.cu -o f      # regs/smem/spills
compute-sanitizer --tool memcheck|racecheck|initcheck|synccheck ./f
nsys profile -o trace --trace=cuda,nvtx,osrt ./f ; nsys stats trace.nsys-rep
ncu -o rep -k regex:name --launch-count N ./f ; ncu --set full ...
```

**ncu decision:** Memory% high -> memory-bound (coalescing, reuse, fewer bytes). Compute% high -> compute-bound (tensor cores, lower precision). Both low -> latency-bound (parallelism, ILP, stall reasons).

**Streams:** in-order within a stream, overlap across streams; need pinned memory + `cudaMemcpyAsync` + free resources; avoid hidden syncs.

**Graphs:** BeginCapture -> launch work -> EndCapture -> InstantiateWithFlags -> GraphLaunch many times. Fixes launch gaps, not slow kernels. Args/pointers fixed at capture.

**Remember:** occupancy is a diagnostic, not a goal. ncu clocks/serialisation distort absolute times. All numbers here are illustrative; look up your GPU's spec sheet. Code in this module is untested.
