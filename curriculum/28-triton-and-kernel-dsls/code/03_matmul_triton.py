"""
03_matmul_triton.py -- Tiled matmul with tl.dot + autotuning (UNTESTED here).

Build/run:
    pip install torch triton
    python 03_matmul_triton.py

Algorithm (same idea as 002/023 tiled GEMM, but at tile granularity)
--------------------------------------------------------------------
Each program computes one BLOCK_M x BLOCK_N tile of C = A @ B.
It loops over K in steps of BLOCK_K, loading an A tile [BM,BK] and a B tile
[BK,BN], and accumulates acc += tl.dot(a, b).  tl.dot lowers to tensor-core
MMA instructions when dtypes/shapes allow (fp16/bf16 inputs, fp32 accumulate).
Triton handles shared-memory staging and (via num_stages) software pipelining.

Expected: max error vs torch.matmul small (fp16 inputs, fp32 accumulate: a
max abs error of order 1e-2 to 1e-1 at K=2048 with random normal data is typical, because
the fp16 output itself has rounding of ~0.03 at magnitude ~45; not a bug).
Performance vs cuBLAS: often same ballpark on large squarish sizes; cuBLAS
usually wins on odd shapes. Do not trust any number until you measure it.
"""
import torch
import triton
import triton.language as tl


def get_configs():
    # (BM, BN, BK, num_warps, num_stages) -- a SMALL search space on purpose.
    return [
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_M": 8},
                      num_warps=4, num_stages=3),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 256, "BLOCK_K": 32, "GROUP_M": 8},
                      num_warps=8, num_stages=3),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_M": 8},
                      num_warps=4, num_stages=4),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_M": 8},
                      num_warps=2, num_stages=4),
    ]


# 'key' = argument names whose change triggers re-tuning.
@triton.autotune(configs=get_configs(), key=["M", "N", "K"])
@triton.jit
def matmul_kernel(a_ptr, b_ptr, c_ptr, M, N, K,
                  stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn,
                  BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                  BLOCK_K: tl.constexpr, GROUP_M: tl.constexpr):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    # "Grouped" ordering: consecutive programs share rows of A / cols of B so
    # their tiles are still in L2 -> better cache reuse than plain row-major.
    group_size = GROUP_M * num_pid_n
    group_id = pid // group_size
    first_m = group_id * GROUP_M
    gsz_m = min(num_pid_m - first_m, GROUP_M)
    pid_m = first_m + (pid % gsz_m)
    pid_n = (pid % group_size) // gsz_m

    offs_m = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)) % M   # wrap: safe loads
    offs_n = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)) % N
    offs_k = tl.arange(0, BLOCK_K)
    # 2-D pointer tiles via broadcasting: [BM,1] + [1,BK] -> [BM,BK]
    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)   # fp32 accumulator
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        k_left = K - k * BLOCK_K
        a = tl.load(a_ptrs, mask=offs_k[None, :] < k_left, other=0.0)
        b = tl.load(b_ptrs, mask=offs_k[:, None] < k_left, other=0.0)
        acc += tl.dot(a, b)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    c = acc.to(tl.float16)
    offs_cm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_cn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    c_ptrs = c_ptr + offs_cm[:, None] * stride_cm + offs_cn[None, :] * stride_cn
    c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
    tl.store(c_ptrs, c, mask=c_mask)


def matmul(a, b):
    assert a.shape[1] == b.shape[0] and a.dtype == b.dtype == torch.float16
    M, K = a.shape
    _, N = b.shape
    c = torch.empty((M, N), device=a.device, dtype=torch.float16)
    grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]) * triton.cdiv(N, meta["BLOCK_N"]),)
    matmul_kernel[grid](a, b, c, M, N, K,
                        a.stride(0), a.stride(1), b.stride(0), b.stride(1),
                        c.stride(0), c.stride(1))
    return c


if __name__ == "__main__":
    torch.manual_seed(0)
    M = N = K = 2048
    a = torch.randn((M, K), device="cuda", dtype=torch.float16)
    b = torch.randn((K, N), device="cuda", dtype=torch.float16)
    c = matmul(a, b)
    ref = torch.matmul(a, b)
    print("max abs err:", (c.float() - ref.float()).abs().max().item())
    flops = 2 * M * N * K
    for name, fn in (("triton", lambda: matmul(a, b)), ("cublas(torch)", lambda: torch.matmul(a, b))):
        ms = triton.testing.do_bench(fn)
        print(f"{name:14s} {ms:8.3f} ms  {flops / (ms * 1e-3) / 1e12:7.1f} TFLOP/s")
