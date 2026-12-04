# 007 – Streams: overlap copying and computing

By default the GPU does one thing at a time: copy → compute → copy back.
A **stream** is an ordered queue of work. Work in *different* streams may overlap.

```
Sequential:  |copy in ████████|compute ████████|copy out ████████|

4 streams:   s0 |in█|comp█|out█|
             s1     |in█|comp█|out█|
             s2         |in█|comp█|out█|
             s3             |in█|comp█|out█|
                     ^ copy and compute happen at the same time
```

## Rules
- Use `cudaMemcpyAsync(..., stream)` and pass the stream as the 4th launch parameter: `kernel<<<g, b, 0, stream>>>`.
- Host memory must be **pinned**: `cudaMallocHost` / `cudaFreeHost`. Pageable memory silently loses the overlap.
- Chunks must be independent of each other.
- The speedup depends on your GPU (needs copy engines) and on copy time being comparable to compute time.

Run: `nvcc streams.cu -o streams && ./streams`
