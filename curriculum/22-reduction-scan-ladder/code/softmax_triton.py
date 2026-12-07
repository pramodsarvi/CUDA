"""softmax_triton.py -- the same row-wise softmax in Triton (Python).
UNTESTED HERE. Requires: a CUDA GPU, `pip install torch triton`.
Run:  python softmax_triton.py
Check the Triton docs for your installed version if an API differs.

Mental model: one Triton "program" = one row (like one CUDA block per row).
tl.max / tl.sum compile to the warp-shuffle + shared-memory reductions you
hand-wrote in softmax.cu.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def softmax_kernel(out_ptr, in_ptr, n_cols, row_stride, BLOCK: tl.constexpr):
    row = tl.program_id(0)                       # which row am I?
    cols = tl.arange(0, BLOCK)                   # [0..BLOCK) lane indices
    mask = cols < n_cols                         # guard the ragged tail
    x = tl.load(in_ptr + row * row_stride + cols, mask=mask, other=-float("inf"))
    x = x - tl.max(x, axis=0)                    # safe softmax: subtract row max
    num = tl.exp(x)
    y = num / tl.sum(num, axis=0)
    tl.store(out_ptr + row * row_stride + cols, y, mask=mask)


def softmax(x: torch.Tensor) -> torch.Tensor:
    R, C = x.shape
    y = torch.empty_like(x)
    BLOCK = triton.next_power_of_2(C)            # whole row held in one program
    softmax_kernel[(R,)](y, x, C, x.stride(0), BLOCK=BLOCK)
    return y


if __name__ == "__main__":
    x = torch.randn(4096, 1000, device="cuda", dtype=torch.float32)
    ref = torch.softmax(x, dim=1)
    out = softmax(x)
    print("max abs err vs torch:", (out - ref).abs().max().item())
