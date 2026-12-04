# 011 – Unified (managed) memory

So far: `malloc` + `cudaMalloc` + two `cudaMemcpy` calls per array.
With **managed memory** one pointer works on both sides and the driver moves data for you.

```
cudaMallocManaged(&x, bytes)         one pointer, valid on CPU and GPU

CPU writes x[i]    -> pages live in host RAM
GPU touches x[i]   -> page fault -> driver migrates pages over PCIe  (slow, run 1)
GPU touches again  -> pages already in VRAM                          (fast, run 2)
CPU reads x[i]     -> pages migrate back
```

## Things to remember
- You still pay for the transfers; they just happen implicitly, on demand.
- `cudaDeviceSynchronize()` is required before the CPU touches data a kernel wrote,
  because kernel launches are asynchronous (there is no `cudaMemcpy` to wait for you).
- Run 1 is slower than run 2: that gap is the migration cost. Prefetching
  (`cudaMemPrefetchAsync`) can hide it; its signature changed in recent CUDA
  releases, so check your toolkit's docs before using it.
- Great for learning and prototyping; hand-tuned explicit copies (with streams, 007) still win for peak performance.

Run: `nvcc unified.cu -o unified && ./unified`
