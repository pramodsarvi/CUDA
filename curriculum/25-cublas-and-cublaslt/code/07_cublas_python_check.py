# 07_cublas_python_check.py -- measure what PyTorch (which calls cuBLAS/cuBLASLt) achieves; a sanity baseline.
# Run: python 07_cublas_python_check.py      (needs: pip install torch, an NVIDIA GPU)
# STATUS: verified on GPU (RTX 4070, CUDA 13.0). Prints TFLOP/s for FP32, TF32, FP16, BF16 matmul. Compare with ./02 output:
# they should be similar because PyTorch dispatches to the same libraries.
import time, torch

def bench(fn, iters=50, warm=10):
    for _ in range(warm): fn()
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(iters): fn()
    torch.cuda.synchronize(); return (time.perf_counter() - t) / iters

n = 4096
for name, dt, tf32 in [("fp32", torch.float32, False), ("tf32", torch.float32, True),
                       ("fp16", torch.float16, False), ("bf16", torch.bfloat16, False)]:
    torch.backends.cuda.matmul.allow_tf32 = tf32   # flag controls whether FP32 matmul may use TF32
    a = torch.randn(n, n, device="cuda", dtype=dt); b = torch.randn(n, n, device="cuda", dtype=dt)
    s = bench(lambda: a @ b)
    print(f"{name}: {s*1e3:.3f} ms  {2*n**3/s/1e12:.1f} TFLOP/s")
