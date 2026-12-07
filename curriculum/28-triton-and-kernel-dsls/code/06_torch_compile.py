"""
06_torch_compile.py -- Let torch.compile / Inductor write Triton for you (UNTESTED here).

Build/run:
    pip install torch            # 2.x with a CUDA build; Triton ships with it on Linux
    python 06_torch_compile.py
    # To SEE the generated Triton kernels:
    TORCH_LOGS=output_code python 06_torch_compile.py
    # (Alternatively TORCH_COMPILE_DEBUG=1 dumps files into a debug directory.)

What happens
------------
torch.compile(fn)
  -> TorchDynamo captures Python bytecode into an FX graph (graph breaks where it can't)
  -> AOTAutograd traces forward/backward
  -> Inductor fuses pointwise/reduction ops and emits TRITON kernels (GPU)
     or C++/OpenMP (CPU); matmuls typically still call cuBLAS (or Triton templates
     when mode="max-autotune").

Expected: results match eager within fp tolerance; the compiled version is
usually faster for this chain of elementwise ops because it launches ONE fused
kernel instead of ~6. First call is slow (compilation) -- that is normal.
"""
import time
import torch


def gelu_bias_dropout_free(x, bias):
    # A chain of memory-bound pointwise ops: ideal fusion target.
    y = x + bias
    return 0.5 * y * (1.0 + torch.tanh(0.79788456 * (y + 0.044715 * y * y * y)))


compiled = torch.compile(gelu_bias_dropout_free)
# Other knobs: torch.compile(fn, mode="max-autotune")  # slower compile, tries Triton GEMM templates
#              torch.compile(fn, mode="reduce-overhead")  # CUDA graphs to cut launch overhead
#              torch.compile(fn, fullgraph=True)          # error instead of graph break


def bench(fn, *args, iters=100):
    for _ in range(5):
        fn(*args)
    torch.cuda.synchronize()          # GPU is async: always sync before reading a clock
    t0 = time.perf_counter()
    for _ in range(iters):
        fn(*args)
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1e3


if __name__ == "__main__":
    x = torch.randn(8192, 4096, device="cuda")
    b = torch.randn(4096, device="cuda")
    ref = gelu_bias_dropout_free(x, b)
    out = compiled(x, b)              # triggers compilation
    print("allclose:", torch.allclose(ref, out, atol=1e-4, rtol=1e-4))
    print(f"eager    : {bench(gelu_bias_dropout_free, x, b):.3f} ms")
    print(f"compiled : {bench(compiled, x, b):.3f} ms")
    # Bandwidth floor: read x once + write once = 2*8192*4096*4 bytes (bias is tiny).
    # Eager does several full read+write passes; fused does ~one.
