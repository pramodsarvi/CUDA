"""cudnn_via_pytorch.py -- see cuDNN at work without writing cuDNN C code.
UNTESTED in the authoring environment.

Run:  python cudnn_via_pytorch.py        (needs a CUDA build of PyTorch)

What it shows
  1. PyTorch's conv2d / batch-norm / softmax on CUDA dispatch to cuDNN kernels.
  2. torch.backends.cudnn.benchmark=True makes cuDNN try several algorithms for your shapes and cache the fastest.
  3. A conv result checked against a plain-PyTorch/unfold reference to prove it is just math.
  4. Profiling to *see* the cuDNN kernel names (they usually contain 'cudnn' or 'implicit_gemm' -- names vary by version).

Expected: max |cudnn - reference| around 1e-5 for fp32. PyTorch enables TF32 for cuDNN convs by default on
Ampere+, which would give errors ~1e-2 here, so the script turns it off for the check.
Timing values will differ per GPU: compare benchmark on/off yourself; do not trust any number you did not measure.

cuDNN frontend: the C++/Python 'cudnn frontend' lets you build an operation graph
(conv -> bias -> relu, or fused attention) and ask cuDNN to pick an engine. It is a separate package
from PyTorch -- check NVIDIA's cuDNN frontend documentation for the current API before using it.
"""
import time
import torch
import torch.nn.functional as F

assert torch.cuda.is_available(), "needs a CUDA GPU"
print("cuDNN available:", torch.backends.cudnn.is_available(), "version:", torch.backends.cudnn.version())

x = torch.randn(8, 16, 64, 64, device="cuda")
w = torch.randn(32, 16, 3, 3, device="cuda")

# Correctness: conv as unfold (im2col) + matmul -- the idea behind implicit-GEMM conv
torch.backends.cudnn.allow_tf32 = False                 # exact-ish fp32 for the comparison
y_cudnn = F.conv2d(x, w, padding=1)
cols = F.unfold(x, kernel_size=3, padding=1)            # (N, C*9, H*W)
y_ref = (w.view(32, -1) @ cols).view(8, 32, 64, 64)
print("max abs diff vs im2col-GEMM:", (y_cudnn - y_ref).abs().max().item())

def bench(label, iters=50):
    for _ in range(5): F.conv2d(x, w, padding=1)        # warm-up
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(iters): F.conv2d(x, w, padding=1)
    torch.cuda.synchronize()
    print(f"{label}: {(time.perf_counter() - t) / iters * 1e3:.3f} ms/iter (this machine, this run)")

torch.backends.cudnn.benchmark = False; bench("benchmark=False")
torch.backends.cudnn.benchmark = True;  bench("benchmark=True ")   # first call autotunes, then cached

# Look at which kernels ran
from torch.profiler import profile, ProfilerActivity
with profile(activities=[ProfilerActivity.CUDA]) as prof:
    F.conv2d(x, w, padding=1); torch.cuda.synchronize()
print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=5))
