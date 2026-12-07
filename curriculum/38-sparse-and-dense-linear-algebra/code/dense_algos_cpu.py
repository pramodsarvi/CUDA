#!/usr/bin/env python3
"""Pure-Python (no numpy) reference of the dense/iterative algorithms in module 38.
Run:  python3 dense_algos_cpu.py
Everything is checked against a residual / reconstruction test and prints PASS/FAIL.
These are the SERIAL-STRUCTURE versions of the blocked designs, so you can read the
block algebra without CUDA noise.  The CUDA mapping is in the .cu files and README."""
import math, random, struct

def matmul(A, B):
    n, k, m = len(A), len(B), len(B[0])
    return [[sum(A[i][t] * B[t][j] for t in range(k)) for j in range(m)] for i in range(n)]
def maxabs(A, B):
    return max(abs(a - b) for ra, rb in zip(A, B) for a, b in zip(ra, rb))

# ---------------- blocked right-looking LU (no pivoting) ----------------
def blocked_lu(A, nb):
    n = len(A); A = [r[:] for r in A]
    for k in range(0, n, nb):
        e = min(k + nb, n)
        # 1. factor the panel A[k:n, k:e] unblocked (the "latency-bound" step)
        for j in range(k, e):
            for i in range(j + 1, n):
                A[i][j] /= A[j][j]
                for c in range(j + 1, e):
                    A[i][c] -= A[i][j] * A[j][c]
        # 2. TRSM: U12 = L11^-1 A12  (forward substitution, all columns independent)
        for c in range(e, n):
            for i in range(k, e):
                for t in range(k, i):
                    A[i][c] -= A[i][t] * A[t][c]
        # 3. GEMM: A22 -= L21 * U12   (the O(n^3) bulk, fully parallel)
        for i in range(e, n):
            for c in range(e, n):
                A[i][c] -= sum(A[i][t] * A[t][c] for t in range(k, e))
    return A  # L (unit lower) and U packed

def lu_check():
    A = [[2,1,1,0],[4,3,3,1],[8,7,9,5],[6,7,9,8]]
    F = blocked_lu(A, 2)
    n = 4
    L = [[(F[i][j] if j < i else 1.0 if i == j else 0.0) for j in range(n)] for i in range(n)]
    U = [[(F[i][j] if j >= i else 0.0) for j in range(n)] for i in range(n)]
    print("LU packed:", F)           # expect diag of U = 2,1,2,2
    return maxabs(matmul(L, U), A) < 1e-12

# ---------------- blocked right-looking Cholesky ----------------
def blocked_chol(A, nb):
    n = len(A); A = [r[:] for r in A]
    for k in range(0, n, nb):
        e = min(k + nb, n)
        for j in range(k, e):                       # POTRF on diagonal block
            A[j][j] = math.sqrt(A[j][j] - sum(A[j][t] ** 2 for t in range(k, j)))
            for i in range(j + 1, e):
                A[i][j] = (A[i][j] - sum(A[i][t] * A[j][t] for t in range(k, j))) / A[j][j]
        for i in range(e, n):                       # TRSM: L21 = A21 L11^-T
            for j in range(k, e):
                A[i][j] = (A[i][j] - sum(A[i][t] * A[j][t] for t in range(k, j))) / A[j][j]
        for i in range(e, n):                       # SYRK/GEMM: A22 -= L21 L21^T (lower only)
            for j in range(e, i + 1):
                A[i][j] -= sum(A[i][t] * A[j][t] for t in range(k, e))
    return [[A[i][j] if j <= i else 0.0 for j in range(n)] for i in range(n)]

def chol_check():
    random.seed(1); n = 8
    M = [[random.random() for _ in range(n)] for _ in range(n)]
    A = matmul(M, [list(r) for r in zip(*M)])
    for i in range(n): A[i][i] += n
    L = blocked_chol(A, 3)
    LT = [list(r) for r in zip(*L)]
    return maxabs(matmul(L, LT), A) < 1e-10

# ---------------- TSQR (tall-skinny QR): R only, 2-level tree ----------------
def householder_R(A):
    m, n = len(A), len(A[0]); A = [r[:] for r in A]
    for k in range(n):
        x = [A[i][k] for i in range(k, m)]
        nx = math.sqrt(sum(v * v for v in x))
        if nx == 0: continue
        s = -nx if x[0] >= 0 else nx
        v = x[:]; v[0] -= s
        vv = sum(t * t for t in v)
        if vv == 0: continue
        for c in range(k, n):
            d = sum(v[i] * A[k + i][c] for i in range(len(v)))
            for i in range(len(v)):
                A[k + i][c] -= 2 * d / vv * v[i]
    return [[A[i][j] if j >= i else 0.0 for j in range(n)] for i in range(n)]

def tsqr_R(A, nblocks):
    m = len(A); step = m // nblocks
    Rs = [householder_R(A[b * step:(b + 1) * step if b < nblocks - 1 else m]) for b in range(nblocks)]
    stacked = [row for R in Rs for row in R]       # (nblocks*n) x n
    return householder_R(stacked)                  # reduction step

def tsqr_check():
    random.seed(2); m, n = 40, 4
    A = [[random.random() - .5 for _ in range(n)] for _ in range(m)]
    R1, R2 = householder_R(A), tsqr_R(A, 4)
    # R is unique up to row signs: compare R^T R = A^T A  (the Gram matrix)
    At = [list(r) for r in zip(*A)]
    G = matmul(At, A)
    for R in (R1, R2):
        Rt = [list(r) for r in zip(*R)]
        if maxabs(matmul(Rt, R), G) > 1e-10: return False
    return True

# ---------------- Conjugate Gradient ----------------
def cg(A, b, tol=1e-12, maxit=100, verbose=False):
    n = len(b); x = [0.0] * n; r = b[:]; p = r[:]
    rr = sum(v * v for v in r)
    for it in range(maxit):
        Ap = [sum(A[i][j] * p[j] for j in range(n)) for i in range(n)]
        alpha = rr / sum(p[i] * Ap[i] for i in range(n))
        x = [x[i] + alpha * p[i] for i in range(n)]
        r = [r[i] - alpha * Ap[i] for i in range(n)]
        rr_new = sum(v * v for v in r)
        if verbose: print(f"  it {it+1}: alpha={alpha:.6f} x={x} rr={rr_new:.6g}")
        if math.sqrt(rr_new) < tol: return x, it + 1
        p = [r[i] + rr_new / rr * p[i] for i in range(n)]
        rr = rr_new
    return x, maxit

def cg_check():
    print("CG hand-trace example (A=[[4,1],[1,3]], b=[1,2]); expect x=[1/11,7/11]:")
    x, it = cg([[4., 1.], [1., 3.]], [1., 2.], verbose=True)
    return abs(x[0] - 1 / 11) < 1e-10 and abs(x[1] - 7 / 11) < 1e-10 and it == 2

# ---------------- Mixed-precision iterative refinement ----------------
def f32(x):  # round a Python float (double) to float32
    return struct.unpack('f', struct.pack('f', x))[0]

def lu_f32(A):  # LU with partial pivoting, every op rounded to float32
    n = len(A); LU = [[f32(v) for v in r] for r in A]; piv = list(range(n))
    for k in range(n):
        p = max(range(k, n), key=lambda i: abs(LU[i][k]))
        LU[k], LU[p] = LU[p], LU[k]; piv[k], piv[p] = piv[p], piv[k]
        for i in range(k + 1, n):
            LU[i][k] = f32(LU[i][k] / LU[k][k])
            for c in range(k + 1, n):
                LU[i][c] = f32(LU[i][c] - f32(LU[i][k] * LU[k][c]))
    return LU, piv

def solve_f32(LU, piv, b):
    n = len(b); y = [f32(b[piv[i]]) for i in range(n)]
    for i in range(n):
        for j in range(i): y[i] = f32(y[i] - f32(LU[i][j] * y[j]))
    for i in reversed(range(n)):
        for j in range(i + 1, n): y[i] = f32(y[i] - f32(LU[i][j] * y[j]))
        y[i] = f32(y[i] / LU[i][i])
    return y

def ir_check():
    random.seed(3); n = 24
    # moderately ill-conditioned: Hilbert-like plus identity-ish scaling
    A = [[1.0 / (i + j + 1) + (1.0 if i == j else 0.0) * 0.01 for j in range(n)] for i in range(n)]
    xt = [1.0] * n
    b = [sum(A[i][j] * xt[j] for j in range(n)) for i in range(n)]   # double-precision b
    LU, piv = lu_f32(A)                                              # cheap low-precision factor, ONCE
    x = solve_f32(LU, piv, b); x = [float(v) for v in x]
    hist = []
    for it in range(8):
        r = [b[i] - sum(A[i][j] * x[j] for j in range(n)) for i in range(n)]   # residual in DOUBLE
        err = max(abs(v - 1.0) for v in x); hist.append(err)
        d = solve_f32(LU, piv, r)                                             # correction in f32
        x = [x[i] + d[i] for i in range(n)]
    print("IR max-error history (error vs. true x=1):", ["%.2e" % h for h in hist])
    print("(If cond(A)*u32 >= 1, IR will NOT converge; try making A harder to see that.)")
    return hist[-1] < hist[0]

if __name__ == "__main__":
    ok = {"blocked LU": lu_check(), "blocked Cholesky": chol_check(), "TSQR": tsqr_check(),
          "CG": cg_check(), "iterative refinement": ir_check()}
    for k, v in ok.items(): print(f"{k:22s} {'PASS' if v else 'FAIL'}")
