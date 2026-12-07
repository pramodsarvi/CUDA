"""
01_vector_add_triton.py  --  Your first Triton kernel (UNTESTED here; see README).

Build/run:
    pip install torch triton      # needs an NVIDIA GPU + matching CUDA driver
    python 01_vector_add_triton.py

Mental model
------------
CUDA C++ : you write code for ONE THREAD.  (001-vector-add in this repo)
Triton   : you write code for ONE BLOCK ("program") that handles a TILE
           of elements.  Triton decides how threads inside map to the tile.

Expected behaviour
------------------
Prints "max abs diff: 0.0" (addition of identical fp32 values is exact), then
a timing comparison of Triton vs torch (x + y).  Both are memory bound, so
they should be close to each other; exact numbers depend on your GPU.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    # Which program (= thread block) am I?  1-D launch grid -> axis 0.
    pid = tl.program_id(axis=0)
    # The tile of element indices this program owns: a VECTOR of BLOCK_SIZE ints.
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    # The last tile may run past the end of the array -> mask it off.
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
    y = tl.load(y_ptr + offsets, mask=mask, other=0.0)
    tl.store(out_ptr + offsets, x + y, mask=mask)


def add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    assert x.is_cuda and y.is_cuda and x.shape == y.shape
    out = torch.empty_like(x)
    n = out.numel()
    # Grid = number of programs. A lambda lets autotuned meta-params feed in.
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    add_kernel[grid](x, y, out, n, BLOCK_SIZE=1024)
    return out


if __name__ == "__main__":
    torch.manual_seed(0)
    n = 1 << 24  # 16M elements; 3 tensors * 4 B = 192 MiB traffic
    x = torch.rand(n, device="cuda")
    y = torch.rand(n, device="cuda")
    ref = x + y
    out = add(x, y)
    print("max abs diff:", (ref - out).abs().max().item())

    # do_bench warms up, repeats and returns milliseconds.
    t_triton = triton.testing.do_bench(lambda: add(x, y))
    t_torch = triton.testing.do_bench(lambda: x + y)
    bytes_moved = 3 * n * 4  # read x, read y, write out
    for name, ms in (("triton", t_triton), ("torch", t_torch)):
        print(f"{name:7s} {ms:8.3f} ms  {bytes_moved / (ms * 1e-3) / 1e9:8.1f} GB/s")
    print("Compare GB/s against your GPU's peak memory bandwidth (spec sheet).")
