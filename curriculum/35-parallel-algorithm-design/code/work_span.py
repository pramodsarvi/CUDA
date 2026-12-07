#!/usr/bin/env python3
"""work_span.py -- calculators for Amdahl, Gustafson and Brent bounds.
Run: python3 work_span.py
No GPU needed. Prints formulas' values only (no measured data)."""
import math

def amdahl(p, n):      # p = parallelizable fraction of the ORIGINAL run time
    return 1.0 / ((1 - p) + p / n)

def gustafson(s, n):   # s = serial fraction of the PARALLEL run time
    return n - (n - 1) * s

def brent_upper(work, span, procs):   # T_p <= W/p + D (greedy scheduler)
    return work / procs + span

if __name__ == "__main__":
    print("Amdahl p=0.90:", [(n, round(amdahl(0.90, n), 3)) for n in (2, 10, 100, 10**6)], "limit = 10")
    print("Gustafson s=0.10:", [(n, round(gustafson(0.10, n), 2)) for n in (2, 10, 100)])
    n = 1024
    W, D = n - 1, int(math.log2(n))
    for p in (1, 32, 256, 1024):
        print(f"reduction n={n}: W={W} D={D} p={p}: T_p <= {brent_upper(W, D, p):.2f}, lower bound max(W/p, D) = {max(W / p, D):.2f}")
    # scan work counts
    for n in (8, 1024):
        hs = sum(n - 2**k for k in range(int(math.log2(n))))
        print(f"scan n={n}: serial adds={n-1}, Hillis-Steele adds={hs}, Blelloch adds={2*(n-1)}")
