#!/usr/bin/env python3
"""Hand-traceable simulators of the GPU sorting designs (pure Python, no GPU).
Run:  python3 trace_examples.py
Each function mimics the *thread mapping* of the CUDA version, so printed
intermediate states match the traces in README.md. Asserts check correctness.
"""
import random

def odd_even_transposition(a, verbose=True):
    a = list(a); n = len(a)
    for phase in range(n):
        start = phase % 2
        for i in range(start, n - 1, 2):      # each i = one GPU thread (disjoint pairs)
            if a[i] > a[i + 1]:
                a[i], a[i + 1] = a[i + 1], a[i]
        if verbose: print(f"  phase {phase} ({'even' if start==0 else 'odd '}): {a}")
    return a

def bitonic(a, verbose=True):
    a = list(a); n = len(a)                    # n power of two
    k = 2
    while k <= n:
        j = k // 2
        while j >= 1:
            for i in range(n):                 # each i = one thread
                p = i ^ j
                if p > i:
                    asc = (i & k) == 0
                    if (a[i] > a[p]) == asc:
                        a[i], a[p] = a[p], a[i]
            if verbose: print(f"  k={k} j={j}: {a}")
            j //= 2
        k *= 2
    return a

def merge_path(A, B, diag):
    """Return i = number of elements taken from A among first `diag` merged outputs."""
    lo, hi = max(0, diag - len(B)), min(diag, len(A))
    while lo < hi:
        mid = (lo + hi) // 2
        if A[mid] <= B[diag - 1 - mid]:        # A[mid] belongs before B[diag-1-mid]
            lo = mid + 1
        else:
            hi = mid
    return lo

def merge_with_partition(A, B, parts, verbose=True):
    n = len(A) + len(B); out = [None] * n
    per = (n + parts - 1) // parts
    for t in range(parts):                     # each t = one thread/block
        d0, d1 = min(t * per, n), min((t + 1) * per, n)
        i0 = merge_path(A, B, d0); j0 = d0 - i0
        i1 = merge_path(A, B, d1); j1 = d1 - i1
        if verbose: print(f"  part {t}: diag {d0}..{d1}  A[{i0}:{i1}]={A[i0:i1]} B[{j0}:{j1}]={B[j0:j1]}")
        i, j = i0, j0
        for o in range(d0, d1):                # serial merge of a *small independent* piece
            if i < i1 and (j >= j1 or A[i] <= B[j]): out[o] = A[i]; i += 1
            else: out[o] = B[j]; j += 1
    return out

def radix_pass(keys, shift, bits=2, verbose=True):
    R = 1 << bits
    digit = [(k >> shift) & (R - 1) for k in keys]
    hist = [0] * R
    for d in digit: hist[d] += 1               # GPU: per-block histograms + digit-major scan
    off = [0] * R
    for r in range(1, R): off[r] = off[r - 1] + hist[r - 1]   # exclusive scan
    out = [None] * len(keys); rank = [0] * R
    for k, d in zip(keys, digit):              # stable: input order within a digit
        out[off[d] + rank[d]] = k; rank[d] += 1
    if verbose: print(f"  shift={shift}: digits={digit} hist={hist} offsets={off} -> {out}")
    return out

def radix_sort(keys, key_bits=4, bits=2, verbose=True):
    for s in range(0, key_bits, bits): keys = radix_pass(keys, s, bits, verbose)
    return keys

def topk_by_radix_select(a, k, bits=2, key_bits=4, verbose=True):
    """k smallest by MSD radix select: find the k-th value digit by digit."""
    R = 1 << bits; prefix = 0; mask = 0; kk = k   # kk = rank still to find inside bucket
    for shift in range(key_bits - bits, -1, -bits):
        hist = [0] * R
        for x in a:
            if (x & mask) == prefix: hist[(x >> shift) & (R - 1)] += 1
        acc = 0
        for d in range(R):
            if acc + hist[d] >= kk: break
            acc += hist[d]
        kk -= acc; prefix |= d << shift; mask |= (R - 1) << shift
        if verbose: print(f"  shift={shift}: hist={hist} chose digit {d}, remaining rank={kk}, prefix={prefix:0{key_bits}b}")
    kth = prefix
    return sorted([x for x in a if x < kth] + [kth] * (k - sum(x < kth for x in a))), kth

def sample_sort(a, p=3, s=2, verbose=True):
    random.seed(1)
    n = len(a); sample = sorted(random.sample(a, p * s))
    splitters = [sample[(i + 1) * s - 1] for i in range(p - 1)]  # p-1 splitters
    buckets = [[] for _ in range(p)]
    for x in a:
        b = sum(x > sp for sp in splitters)    # GPU: binary search over splitters
        buckets[b].append(x)
    if verbose: print(f"  sample={sample} splitters={splitters} bucket sizes={[len(b) for b in buckets]}")
    return [x for b in buckets for x in sorted(b)]

if __name__ == "__main__":
    arr = [5, 2, 7, 1, 6, 3, 8, 4]
    print("odd-even transposition", arr); assert odd_even_transposition(arr) == sorted(arr)
    print("bitonic", arr);            assert bitonic(arr) == sorted(arr)
    A, B = [1, 3, 5, 7, 9, 11], [2, 4, 6, 8, 10, 12]
    print("merge path", A, B);        assert merge_with_partition(A, B, 3) == sorted(A + B)
    A, B = [1, 2, 3, 4], [5, 6, 7, 8]            # degenerate: B entirely after A
    assert merge_with_partition(A, B, 2, False) == sorted(A + B)
    keys = [13, 6, 9, 2, 14, 5, 10, 1]
    print("radix (4-bit keys, 2 bits/pass)", keys); assert radix_sort(keys) == sorted(keys)
    print("top-3 smallest of", keys); r, kth = topk_by_radix_select(keys, 3); print("  ->", r, "kth =", kth); assert r == sorted(keys)[:3]
    big = [random.randrange(100) for _ in range(40)]
    print("sample sort"); assert sample_sort(big) == sorted(big)
    for _ in range(300):
        x = [random.randrange(16) for _ in range(random.randrange(1, 30))]
        assert radix_sort(x, verbose=False) == sorted(x)
        k = random.randrange(1, len(x) + 1)
        assert topk_by_radix_select(x, k, verbose=False)[0] == sorted(x)[:k]
        n = 1 << random.randrange(1, 6); y = [random.randrange(50) for _ in range(n)]
        assert bitonic(y, False) == sorted(y) and odd_even_transposition(y, False) == sorted(y)
        A = sorted(random.randrange(20) for _ in range(random.randrange(0, 9))); B = sorted(random.randrange(20) for _ in range(random.randrange(0, 9)))
        if A or B: assert merge_with_partition(A, B, random.randrange(1, 5), False) == sorted(A + B)
    print("ALL CHECKS PASSED")
