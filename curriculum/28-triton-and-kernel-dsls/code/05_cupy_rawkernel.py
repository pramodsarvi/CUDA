"""
05_cupy_rawkernel.py -- Real CUDA C++ source inside Python via CuPy (UNTESTED here).

Build/run:
    pip install cupy-cuda12x     # pick the wheel matching your CUDA major version
    python 05_cupy_rawkernel.py

Three CuPy ways to run custom GPU code, from easiest to most powerful:
  1. cp.ElementwiseKernel : you write the per-element expression only.
  2. cp.ReductionKernel   : map + reduce expressions.
  3. cp.RawKernel         : full CUDA C++ __global__ function, compiled with NVRTC
                            (NVIDIA's runtime compiler) at first use.
Great for porting the .cu files from 001-017 into a Python test harness.

Expected: all three print True.
"""
import cupy as cp

# --- 1. ElementwiseKernel: args string, body string, name ---
saxpy = cp.ElementwiseKernel(
    "float32 a, float32 x, float32 y",   # inputs
    "float32 z",                         # output
    "z = a * x + y",                     # per-element body
    "saxpy_ew",
)

# --- 2. ReductionKernel: map_expr, reduce_expr, post_map_expr, identity ---
sumsq = cp.ReductionKernel(
    "float32 x", "float32 y",
    "x * x",        # map each element
    "a + b",        # combine two partials (a, b are implicit names)
    "y = a",        # write result
    "0",            # identity
    "sumsq",
)

# --- 3. RawKernel: ordinary CUDA C++ ---
CUDA_SRC = r'''
extern "C" __global__
void vec_add(const float* x, const float* y, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = x[i] + y[i];
}
'''
vec_add = cp.RawKernel(CUDA_SRC, "vec_add")

if __name__ == "__main__":
    n = 1 << 20
    x = cp.random.rand(n, dtype=cp.float32)
    y = cp.random.rand(n, dtype=cp.float32)

    print("elementwise ok:", bool(cp.allclose(saxpy(2.0, x, y), 2 * x + y)))
    print("reduction ok  :", bool(cp.isclose(sumsq(x), (x * x).sum(), rtol=1e-3)))

    out = cp.empty_like(x)
    threads = 256
    blocks = (n + threads - 1) // threads
    # Launch: kernel((grid,), (block,), (args...)). Scalars must have the right C type!
    vec_add((blocks,), (threads,), (x, y, out, cp.int32(n)))
    print("rawkernel ok  :", bool(cp.allclose(out, x + y)))
