# Cheatsheet - NVIDIA library tour (code untested by author; verify against docs)

| Library | Use for | Idiom | Link |
|---|---|---|---|
| Thrust | STL-style sort/reduce/transform | `thrust::device_vector`, `thrust::sort(b,e)`, `transform_reduce` | header |
| CUB | fast device/block/warp primitives | two-call: `Func(nullptr, bytes, ...)` then alloc then `Func(tmp, bytes, ...)` | header |
| libcu++ | std types + scoped atomics in kernels | `cuda::atomic_ref<int, cuda::thread_scope_device>` | header |
| cuRAND | random numbers | host `curandGenerateUniform`; device `curand_init(seed, subseq, off, &st)` | `-lcurand` |
| cuFFT | FFT | plan once, `cufftExecC2C`; unnormalized; R2C -> N/2+1 | `-lcufft` |
| cuSPARSE | sparse matrices | CSR descriptors, `bufferSize` then `cusparseSpMV` | `-lcusparse` |
| cuSOLVER | LU/QR/Chol/SVD/eig | `getrf` + `getrs`; check `devInfo`; column-major | `-lcusolver -lcublas` |
| cuDNN | conv/norm/attention | use via framework; `cudnn.benchmark=True` for fixed shapes; frontend = graph API wrapper | separate |
| NCCL | multi-GPU collectives | `ncclCommInitAll` / `ncclAllReduce` inside `ncclGroupStart/End` | `-lnccl` |
| nvJPEG/DALI | GPU image decode + pipeline | DALI `decoders.image(device="mixed")` | separate |
| NPP | image/signal primitives | `nppiMalloc_*`, pitched `step`, name decodes type/channels | `-lnppc -lnppial` |
| nvCOMP | batched GPU compression | many ~64KiB-1MiB chunks | separate |
| cuTENSOR | einsum-like contractions | descriptors -> plan -> `cutensorContract` | separate |
| cuDF | pandas on GPU | `python -m cudf.pandas script.py` | conda/pip |

## Facts to remember
- Libraries are async on a stream; sync before timing; warm up before measuring.
- Handles/plans: create once, reuse. Library status codes are not `cudaError_t`.
- Column-major for BLAS/cuSOLVER/cuSPARSE dense parts; pitched rows for images.
- Ring all-reduce traffic per GPU ~ 2(p-1)/p x S. AllReduce = ReduceScatter + AllGather.
- SpMV ~ 0.25 flop/byte -> memory-bound. FFT: O(N log N); sine at bin k gives magnitude N/2.
- Monte Carlo error ~ 1/sqrt(N): 100x samples for 10x accuracy.
- LU: ~(2/3)n^3 flops to factor, ~2n^2 per extra right-hand side.
- Fuse (transform_reduce, fancy iterators) to cut memory traffic.
- Match library versions to the Toolkit; unsure of a signature -> read the docs.
