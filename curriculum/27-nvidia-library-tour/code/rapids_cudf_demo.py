"""rapids_cudf_demo.py -- cuDF (GPU DataFrame) and CuPy (GPU NumPy), plus cuTENSOR-backed einsum.
UNTESTED in the authoring environment.

Install: RAPIDS and CuPy install via conda or pip wheels matching your CUDA version; use the
install selector in the official RAPIDS docs (do not guess package names for your CUDA).

Run:  python rapids_cudf_demo.py
Zero-code-change mode for existing pandas scripts:  python -m cudf.pandas your_pandas_script.py

Expected: groupby sums equal the pandas result exactly for integers; floats may differ in last bits
because GPU reduction order differs from CPU order.
"""
import numpy as np
import pandas as pd
import cudf
import cupy as cp

n = 5_000_000
rng = np.random.default_rng(0)
pdf = pd.DataFrame({"key": rng.integers(0, 1000, n), "val": rng.integers(0, 100, n)})

gdf = cudf.from_pandas(pdf)                                 # H2D transfer: count it in real benchmarks!
g = gdf.groupby("key")["val"].sum().sort_index()
p = pdf.groupby("key")["val"].sum().sort_index()
print("groupby equal to pandas:", bool((g.to_pandas().values == p.values).all()))

# CuPy: NumPy API on GPU. cp.einsum can use cuTENSOR when CuPy is built/configured with it
# (check CuPy docs for the CUPY_ACCELERATORS setting); otherwise it falls back to its own kernels.
A = cp.random.rand(64, 128, dtype=cp.float32)
B = cp.random.rand(128, 32, dtype=cp.float32)
C = cp.einsum("ik,kj->ij", A, B)
print("einsum matches matmul:", bool(cp.allclose(C, A @ B, atol=1e-4)))
