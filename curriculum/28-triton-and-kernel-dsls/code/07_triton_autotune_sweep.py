"""
07_triton_autotune_sweep.py -- Understand autotuning by doing it by hand (UNTESTED here).

Build/run:
    pip install torch triton
    python 07_triton_autotune_sweep.py

Idea
----
@triton.autotune does: for each Config -> compile -> benchmark -> keep the fastest,
cached per distinct value of the `key` args. Here we do the same loop manually
on a simple memory-bound kernel, so you can SEE how BLOCK_SIZE and num_warps
change the result. Also shows triton.testing.Benchmark / perf_report to
produce a table (and plot, if matplotlib is installed).

Expected: for a copy-like kernel, tiny blocks (e.g. 32-64) are noticeably
slower (too little work per program, launch/scheduling overhead); mid-to-large
blocks plateau near memory bandwidth. Exact crossover is GPU specific.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def scale_kernel(x_ptr, out_ptr, n, alpha, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    tl.store(out_ptr + offs, tl.load(x_ptr + offs, mask=m) * alpha, mask=m)


def run(x, out, block, warps):
    n = x.numel()
    scale_kernel[(triton.cdiv(n, block),)](x, out, n, 2.0, BLOCK=block, num_warps=warps)


if __name__ == "__main__":
    n = 1 << 25
    x = torch.randn(n, device="cuda")
    out = torch.empty_like(x)
    bytes_moved = 2 * n * 4
    print(f"{'BLOCK':>7} {'warps':>5} {'ms':>9} {'GB/s':>9}")
    best = None
    for block in (32, 64, 128, 256, 1024, 4096):
        for warps in (1, 2, 4, 8):
            try:
                ms = triton.testing.do_bench(lambda: run(x, out, block, warps))
            except Exception as e:           # some combos may be invalid/unsupported
                print(f"{block:7d} {warps:5d}  skipped ({type(e).__name__})")
                continue
            gbs = bytes_moved / (ms * 1e-3) / 1e9
            print(f"{block:7d} {warps:5d} {ms:9.4f} {gbs:9.1f}")
            if best is None or ms < best[0]:
                best = (ms, block, warps)
    print("best (ms, BLOCK, warps):", best)

    # Triton's built-in sweep/report helper (API: triton.testing.Benchmark + perf_report).
    @triton.testing.perf_report(
        triton.testing.Benchmark(
            x_names=["size"], x_vals=[2 ** i for i in range(16, 26, 3)],
            line_arg="provider", line_vals=["triton", "torch"], line_names=["Triton", "Torch"],
            ylabel="GB/s", plot_name="scale-bandwidth", args={}))
    def bench(size, provider):
        a = torch.randn(size, device="cuda"); o = torch.empty_like(a)
        fn = (lambda: run(a, o, 1024, 4)) if provider == "triton" else (lambda: torch.mul(a, 2.0, out=o))
        ms = triton.testing.do_bench(fn)
        return 2 * size * 4 / (ms * 1e-3) / 1e9
    bench.run(print_data=True, show_plots=False)
