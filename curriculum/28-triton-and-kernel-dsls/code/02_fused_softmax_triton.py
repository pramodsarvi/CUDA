"""
02_fused_softmax_triton.py -- Row-wise softmax fused into ONE kernel (UNTESTED here).

Build/run:
    pip install torch triton
    python 02_fused_softmax_triton.py

Why fuse?
---------
Unfused PyTorch softmax-like code (x - max, exp, sum, divide) can launch several
kernels, each reading/writing the full matrix from HBM (global memory).
A fused kernel loads each row ONCE into registers/SRAM, does max, exp, sum,
divide there, and writes ONCE.   Traffic: ~2*M*N elements instead of several x that.

Constraint of this simple version: a whole row must fit in one tile
(BLOCK_SIZE >= n_cols, rounded up to a power of two since tl.arange needs one).

Expected: "allclose: True". Speed-up over a naive multi-op PyTorch version is
typical; versus torch.softmax (already a fused kernel) expect roughly parity.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def softmax_kernel(out_ptr, in_ptr, in_row_stride, out_row_stride, n_cols,
                   BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)                       # one program per row
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols
    row_ptr = in_ptr + row * in_row_stride
    # other=-inf so padding does not win the max and exp(-inf)=0 in the sum.
    x = tl.load(row_ptr + cols, mask=mask, other=-float("inf"))
    x = x - tl.max(x, axis=0)                    # numerical stability
    num = tl.exp(x)
    den = tl.sum(num, axis=0)
    tl.store(out_ptr + row * out_row_stride + cols, num / den, mask=mask)


def softmax(x: torch.Tensor) -> torch.Tensor:
    n_rows, n_cols = x.shape
    out = torch.empty_like(x)
    BLOCK_SIZE = triton.next_power_of_2(n_cols)
    # Heuristic: wider rows -> more warps (a warp = 32 threads).
    num_warps = 4 if BLOCK_SIZE <= 2048 else 8
    softmax_kernel[(n_rows,)](out, x, x.stride(0), out.stride(0), n_cols,
                              BLOCK_SIZE=BLOCK_SIZE, num_warps=num_warps)
    return out


def naive_torch(x):
    # Several separate kernels; each materialises a full tensor in HBM.
    z = x - x.max(dim=1, keepdim=True).values
    n = torch.exp(z)
    return n / n.sum(dim=1, keepdim=True)


if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(4096, 1000, device="cuda")
    print("allclose:", torch.allclose(softmax(x), torch.softmax(x, dim=1), atol=1e-5))
    for name, fn in (("triton fused", lambda: softmax(x)),
                     ("torch naive", lambda: naive_torch(x)),
                     ("torch.softmax", lambda: torch.softmax(x, dim=1))):
        print(f"{name:14s} {triton.testing.do_bench(fn):8.4f} ms")
