#!/usr/bin/env python3
"""
06_cute_dsl_elementwise.py - CuTe DSL (Python) hello-kernel: C = A + B.
UNTESTED here. The CuTe DSL is young and its API changes; the decorator and function names below
(@cute.kernel, @cute.jit, cute.arch.thread_idx/block_idx, from_dlpack) are the ones I am confident
exist, but exact signatures (launch args, local_tile usage, compile helpers) MUST be checked against the
current "CUTLASS CuTe DSL" documentation and the Python examples shipped in the CUTLASS repo.

Install (verify package name in docs):  pip install nvidia-cutlass-dsl     (also needs torch with CUDA)
Run:  python3 06_cute_dsl_elementwise.py
Expect: prints 'ok' if max |C - (A+B)| == 0.
"""
import torch
import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack


@cute.kernel
def add_kernel(gA: cute.Tensor, gB: cute.Tensor, gC: cute.Tensor):
    # One thread per element of a 1-D tensor (the simplest possible mapping).
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    bdim, _, _ = cute.arch.block_dim()
    i = bidx * bdim + tidx
    if i < cute.size(gA):
        gC[i] = gA[i] + gB[i]


@cute.jit
def add(mA: cute.Tensor, mB: cute.Tensor, mC: cute.Tensor):
    n = cute.size(mA)
    threads = 256
    blocks = (n + threads - 1) // threads
    add_kernel(mA, mB, mC).launch(grid=(blocks, 1, 1), block=(threads, 1, 1))


if __name__ == "__main__":
    n = 1 << 20
    a = torch.randn(n, device="cuda", dtype=torch.float32)
    b = torch.randn(n, device="cuda", dtype=torch.float32)
    c = torch.empty_like(a)
    # from_dlpack wraps a torch tensor as a CuTe tensor (shape + stride come from torch).
    add(from_dlpack(a), from_dlpack(b), from_dlpack(c))   # JIT-compiles on first call
    torch.cuda.synchronize()
    print("ok" if torch.equal(c, a + b) else "MISMATCH")
