# Cheatsheet - Module 28: Triton and Kernel DSLs
(Code untested by author; verify APIs against your installed versions.)

## Mental model
| CUDA C++ | Triton |
|---|---|
| write for one thread | write for one program (= block) over a tile |
| `blockIdx.x` | `tl.program_id(0)` |
| `blockIdx*blockDim+threadIdx` | `pid*BLOCK + tl.arange(0,BLOCK)` |
| `if (i<n)` | `mask = offs < n` |
| `__shared__`, `__syncthreads` | automatic |
| WMMA/MMA | `tl.dot(a,b)` (tiles >= 16) |
| template params | `tl.constexpr` |
| `<<<grid,block>>>` | `kernel[grid](args, BLOCK=..., num_warps=...)` |

## Triton skeleton
```python
@triton.jit
def k(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0)*BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr+offs, mask=m, other=0.0)
    tl.store(out_ptr+offs, x*2, mask=m)
k[(triton.cdiv(n, 1024),)](x, out, n, BLOCK=1024)
```
Common calls: `tl.load/store`, `tl.arange`, `tl.zeros`, `tl.dot`, `tl.sum/max(axis=)`, `tl.exp`, `tl.where`, `tl.cdiv`, `triton.cdiv`, `triton.next_power_of_2`, `triton.autotune`, `triton.Config`, `triton.testing.do_bench`.

## Rules
- Tile sizes: power of two, `constexpr`. Always mask ragged edges.
- Accumulate in fp32 for fp16/bf16 inputs.
- Neutral padding: `other=-inf` for max/softmax, `0` for sum/dot.
- Pass strides; do not assume contiguity.
- Sync (or `do_bench`) before timing; exclude first-call compile.

## Formulas
- Bandwidth: GB/s = bytes / (ms*1e-3) / 1e9. Vector add bytes = 3*n*4 (fp32).
- GEMM FLOPs = 2*M*N*K; TFLOP/s = FLOPs/(ms*1e-3)/1e12.
- Tile AI = 2*BM*BN*BK / ((BM*BK + BK*BN)*bytes_per_elem).
- Smem per stage = (BM*BK + BK*BN)*bytes; times `num_stages`.
- Softmax: exp(x-max)/sum; online: s = s*exp(m_old-m_new) + sum(exp(chunk-m_new)).

## Autotune
Knobs: BLOCK_*, num_warps, num_stages, GROUP_M. `key=[...]` = re-tune on change. Cost ~ configs * (compile + bench). Keep the space small; bucket shapes in serving.

## torch.compile
Dynamo (capture) -> AOTAutograd -> Inductor (fuse, emit Triton on GPU). Modes: default, `reduce-overhead` (CUDA graphs), `max-autotune`. Debug: `TORCH_LOGS=output_code`. Recompiles on shape/dtype/guard changes.

## Tool picker
Library op exists -> use it. Pointwise chain -> torch.compile. Custom fusion/algorithm -> Triton. Top hardware control -> CUTLASS/CuTe (C++ or DSL) / ThunderKittens. Thread-level irregular -> CUDA C++ (Numba/CuPy for Python harness). JAX/TPU -> Pallas.

## Other DSL facts
- Numba: `@cuda.jit`, `cuda.grid(1)`, `cuda.shared.array`, `cuda.syncthreads()`, launch `k[blocks, threads](...)`.
- CuPy: `ElementwiseKernel`, `ReductionKernel`, `RawKernel` (NVRTC); launch `k((grid,),(block,),(args))`; type scalars.
- CuTe layout: shape:stride, e.g. (4,8):(8,1) = row-major 4x8.
- All routes end in PTX -> SASS.
