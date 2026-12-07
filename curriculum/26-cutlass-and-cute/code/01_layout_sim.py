#!/usr/bin/env python3
"""
01_layout_sim.py - a tiny pure-Python model of CuTe layouts.
Run:  python3 01_layout_sim.py        (no GPU, no CUTLASS needed)

A CuTe Layout is a pair (Shape, Stride), possibly nested. It is a FUNCTION from
a logical coordinate to an integer offset:
        offset = sum_i  coord_i * stride_i
Integer inputs are first "unrolled" colexicographically (leftmost mode fastest).
This file re-implements that rule so you can poke at it. It is a teaching model,
NOT the real library (no composition/complement/divide here).
"""

def size(shape):
    return shape if isinstance(shape, int) else _prod(size(s) for s in shape)

def _prod(it):
    r = 1
    for x in it: r *= x
    return r

def idx2crd(i, shape):
    """Integer -> coordinate with the same nesting as shape (leftmost fastest)."""
    if isinstance(shape, int):
        return i
    out = []
    for s in shape:
        n = size(s)
        out.append(idx2crd(i % n, s))
        i //= n
    return tuple(out)

def crd2idx(crd, shape, stride):
    if isinstance(shape, int):
        assert isinstance(crd, int)
        return crd * stride
    if isinstance(crd, int):                 # 1-D coordinate into a multi-mode shape
        crd = idx2crd(crd, shape)
    return sum(crd2idx(c, s, d) for c, s, d in zip(crd, shape, stride))

class Layout:
    def __init__(self, shape, stride):
        self.shape, self.stride = shape, stride
    def __call__(self, crd):
        return crd2idx(crd, self.shape, self.stride)
    def size(self):   return size(self.shape)
    def cosize(self): return max(self(i) for i in range(self.size())) + 1
    def __repr__(self): return f"{self.shape}:{self.stride}"

def flat(shape, stride):
    if isinstance(shape, int): return [(shape, stride)]
    r = []
    for s, d in zip(shape, stride): r += flat(s, d)
    return r

def coalesce(layout):
    """Merge adjacent modes when stride_next == shape_prev*stride_prev; drop size-1."""
    modes = [(s, d) for s, d in flat(layout.shape, layout.stride) if s != 1]
    if not modes: return Layout(1, 0)
    out = [modes[0]]
    for s, d in modes[1:]:
        ps, pd = out[-1]
        if d == ps * pd: out[-1] = (ps * s, pd)
        else: out.append((s, d))
    if len(out) == 1: return Layout(*out[0])
    return Layout(tuple(s for s, _ in out), tuple(d for _, d in out))

def show2d(layout, title):
    M, N = layout.shape
    print(f"\n{title}   layout = {layout}")
    for m in range(M):
        print("  " + " ".join(f"{layout((m, n)):3d}" for n in range(N)))

if __name__ == "__main__":
    col = Layout((4, 6), (1, 4))     # column-major 4x6  ("LayoutLeft", CuTe's default)
    row = Layout((4, 6), (6, 1))     # row-major 4x6     ("LayoutRight")
    show2d(col, "column-major (stride 1 down the column)")
    show2d(row, "row-major    (stride 1 along the row)")

    pad = Layout((4, 6), (1, 5))     # padded leading dim: classic smem bank-conflict fix
    show2d(pad, "padded ld=5 (cosize > size)")
    print("size", pad.size(), "cosize", pad.cosize())

    # Nested shape: 8 elements viewed as (2,4) with strides (1,2) -> same as plain 8:1
    nested = Layout((2, 4), (1, 2))
    print("\nnested", nested, "coalesces to", coalesce(nested))
    # A hierarchical 'tiled' layout: tiles of 2x2 stored contiguously, tiles col-major.
    tiled = Layout(((2, 2), (2, 3)), ((1, 4), (2, 8)))
    print("\ntiled layout", tiled, "size", tiled.size())
    print("  coord ((1,0),(1,2)) ->", tiled(((1, 0), (1, 2))))
    # Integer index into 2-D layout: natural (colex) order enumeration
    print("\ncolumn-major enumeration of row-major layout (i -> offset):")
    print("  ", [row(i) for i in range(row.size())][:12], "...")
