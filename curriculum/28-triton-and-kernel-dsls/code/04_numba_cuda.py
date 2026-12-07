"""
04_numba_cuda.py -- CUDA kernels written in Python with Numba (UNTESTED here).

Build/run:
    pip install numba numpy      # plus a CUDA toolkit/driver numba can find
    python 04_numba_cuda.py

Numba CUDA is the closest DSL to CUDA C++: SAME thread/block/grid model, you
still write per-thread code, still manage shared memory and syncthreads.
It only changes the language (Python subset) and removes the nvcc build step.

Expected: both checks print True.  Compare with 001 (vector add) and the
shared-memory reduction idea in 022.
"""
import math
import numpy as np
from numba import cuda, float32

TPB = 256  # threads per block, compile-time constant (needed for shared array size)


@cuda.jit
def vec_add(x, y, out):
    i = cuda.grid(1)                  # = blockIdx.x * blockDim.x + threadIdx.x
    if i < out.size:                  # bounds guard, exactly like CUDA C++
        out[i] = x[i] + y[i]


@cuda.jit
def block_sum(x, partial):
    # Classic shared-memory tree reduction, one partial sum per block.
    sdata = cuda.shared.array(shape=TPB, dtype=float32)
    tid = cuda.threadIdx.x
    i = cuda.grid(1)
    sdata[tid] = x[i] if i < x.size else 0.0
    cuda.syncthreads()
    stride = TPB // 2
    while stride > 0:
        if tid < stride:
            sdata[tid] += sdata[tid + stride]
        cuda.syncthreads()            # all threads must reach this: no divergence around it
        stride //= 2
    if tid == 0:
        partial[cuda.blockIdx.x] = sdata[0]


if __name__ == "__main__":
    n = 1 << 20
    x = np.random.rand(n).astype(np.float32)
    y = np.random.rand(n).astype(np.float32)
    blocks = math.ceil(n / TPB)

    dx, dy = cuda.to_device(x), cuda.to_device(y)       # explicit H2D copies
    dout = cuda.device_array_like(dx)
    vec_add[blocks, TPB](dx, dy, dout)                  # kernel[grid, block](args)
    print("vec_add ok:", np.allclose(dout.copy_to_host(), x + y))

    dpart = cuda.device_array(blocks, dtype=np.float32)
    block_sum[blocks, TPB](dx, dpart)
    total = dpart.copy_to_host().sum()                  # finish on CPU (see 022 for multi-pass)
    print("block_sum ok:", np.isclose(total, x.sum(dtype=np.float64), rtol=1e-3))
    # Note: first call includes JIT compile time; time a second call if benchmarking.
