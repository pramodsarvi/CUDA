# 006 – Timing GPU code with CUDA events

**Why not a CPU clock?** Kernel launches are *asynchronous*: `kernel<<<...>>>()`
returns immediately while the GPU is still working. A CPU timer around the launch
would measure almost nothing.

**Solution:** put markers on the GPU's own timeline.

```
CPU:  launch ─► launch ─► ... ─► cudaEventSynchronize(stop)  (wait here)
GPU:  [start]──[kernel][kernel]...──[stop]
                 cudaEventElapsedTime(start, stop) = ms between markers
```

## Recipe
1. `cudaEventCreate` two events
2. `cudaEventRecord(start)` → run kernel → `cudaEventRecord(stop)`
3. `cudaEventSynchronize(stop)` — block until the GPU reaches `stop`
4. `cudaEventElapsedTime(&ms, start, stop)`

## Good habits used in the example
- **Warm-up run** first: the first launch pays one-time setup costs.
- **Average over several runs** to smooth out noise.
- **GFLOP/s** = 2·N³ / time: a size-independent way to compare kernels.

This reuses the naive and tiled kernels from 005 to show the benefit of tiling.

Run: `nvcc timing.cu -o timing && ./timing`
