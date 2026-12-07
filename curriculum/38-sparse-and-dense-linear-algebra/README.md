# Module 38 - Sparse and Dense Linear Algebra: Algorithm Design on the GPU

> Learner request this module answers: *"include some algorithms so I can understand the design."*
> So every algorithm below follows the same seven-step template, and the emphasis is **why** each
> design looks the way it does, not just what the code says.

## 0. Honesty box (read first)

* **The CUDA files in `code/` were written without access to `nvcc` or a GPU. They have NOT been
  compiled or run.** Treat compiler errors as ordinary bugs to fix. I re-read them carefully and the
  *algorithms* for blocked LU, CG and the batched elimination were hand-traced against the pure-Python
  reference (SpMV formats, the dot reduction and the batched kernel's register/indexing details have no
  Python counterpart), but "carefully read" is not "tested".
* `code/dense_algos_cpu.py` (pure Python 3, no numpy) **was run** and prints PASS for blocked LU, blocked
  Cholesky, TSQR, CG and mixed-precision iterative refinement. It also reproduces the 4x4 LU and 2x2 CG hand traces and prints
  the iterative-refinement error history quoted in E3. (The 2x2 IR trace in E3 is idealised arithmetic, not a Python output.)
* **No benchmark numbers are claimed.** Where you see numbers they are (a) byte/flop counts derived from
  formulas on tiny matrices, or (b) explicitly labelled as illustrative ranges. Measure on your own GPU.
* References are by exact title only (no links). I name papers from memory; verify details in the source.

## 0.1 The template used for every algorithm

| # | Step | Question it answers |
|---|------|--------------------|
| 1 | Serial baseline | What is the textbook algorithm? |
| 2 | Why it does not map directly | Which dependence / access pattern / imbalance hurts? |
| 3 | Design insight | What was changed (data layout, loop order, algebra)? |
| 4 | Diagram | Who owns which data; how does data move? |
| 5 | Work / span / traffic, hand-traced | Numbers on a tiny example you can check on paper |
| 6 | Implementation | Which file in `code/` |
| 7 | Pitfalls / when NOT to use | Failure modes |

Files: `code/spmv_formats.cu`, `code/cg_gpu.cu`, `code/blocked_lu.cu`, `code/batched_small.cu`,
`code/dense_algos_cpu.py`. Then `exercises.md` and `cheatsheet.md`.

## 1. Vocabulary (beginner friendly)

* **Dense matrix**: an n x n grid of numbers, all stored. **Sparse matrix**: almost all entries are zero, so
  we store only the **nonzeros (nnz)** and where they are. Typical source: a mesh/graph where each unknown
  couples to only a few neighbours.
* **SpMV**: sparse matrix times dense vector, `y = A x`. The workhorse of iterative solvers.
* **Work** `W`: total operations. **Span** `S` (critical path): longest chain of operations that must run
  one after another. A machine with unlimited threads needs time ~ `S`; with `P` threads ~ `W/P + S`.
* **Arithmetic intensity (AI)**: flops per byte moved from DRAM. A GPU kernel with AI below
  `peak_flops / peak_bandwidth` is **memory-bound** (speed set by bandwidth, not by core count).
  SpMV, dot, axpy are all memory-bound; large GEMM is compute-bound. Most of this module is "how to
  turn a memory-bound-looking algorithm into a GEMM" (dense) or "how to make memory access regular" (sparse).
* **Coalescing**: 32 threads of a warp reading 32 consecutive addresses are served by few memory
  transactions; scattered addresses cost many.
* **Warp divergence / load imbalance**: lanes of a warp that have less work idle until the slowest finishes.
* **BLAS levels**: Level-1 vector-vector (`axpy`, `dot`; AI ~ 0.1), Level-2 matrix-vector (`gemv`; AI ~ 0.25 in FP64: 2 flops per 8-byte matrix element), Level-3 matrix-matrix (`gemm`; AI grows with tile size).
* **LU**: `A = L U` (L unit lower triangular, U upper). **Cholesky**: `A = L L^T` for symmetric
  positive-definite (SPD) A. **QR**: `A = Q R`, Q has orthonormal columns, R upper triangular.
* **SPD**: symmetric and `x^T A x > 0` for all x != 0. **Condition number** `kappa(A)`: how much errors in
  the input can be amplified; roughly the ratio of largest to smallest singular value.
* **Unit roundoff** `u`: FP64 ~ 1.1e-16, FP32 ~ 6e-8, FP16 ~ 5e-4.
* **TRSM**: triangular solve with multiple right-hand sides. **GEMM**: general matrix multiply.
  **SYRK**: symmetric rank-k update `C -= B B^T`. **POTRF/GETRF/GEQRF**: LAPACK names for Cholesky/LU/QR.

---

# PART A - SPARSE: SpMV and why the formats differ

## A1. Serial baseline

```
for i in 0..n-1:                       // CSR: val[], col[], rowptr[]
    s = 0
    for k in rowptr[i] .. rowptr[i+1]-1:
        s += val[k] * x[col[k]]
    y[i] = s
```
Work `W = 2*nnz` flops. Every nonzero is used once, so there is **no reuse of `val`/`col`**: the best
possible arithmetic intensity is fixed by the format. CSR with FP64 values and 32-bit indices moves
12 bytes per nonzero for 2 flops, so **AI <= 2/12 = 0.167 flop/byte** (ignoring x/y/rowptr). SpMV is
therefore *always memory-bound*; "optimising" it means (i) touching fewer bytes and (ii) using the
memory system efficiently (coalescing, balance).

## A2. Why it does not map directly

The serial loop is trivially parallel over rows (no row depends on another). The problem is not
dependence, it is **irregularity**:

1. Rows have different lengths -> threads in a warp finish at different times (divergence/imbalance).
2. Thread i reads `val[rowptr[i] + k]`; thread i+1 reads `val[rowptr[i+1] + k]`: a gap equal to the row
   length -> **uncoalesced**.
3. `x[col[k]]` is a gather; its locality depends on the matrix structure (cannot be fixed by format alone).

## A3. The tiny example used for all formats

```
        c0 c1 c2 c3          x = [1, 2, 3, 4]
  r0 [   4  0  1  0 ]
  r1 [   0  3  0  0 ]        expected y = [4*1+1*3, 3*2, 2*1+5*3+6*4, 7*4]
  r2 [   2  0  5  6 ]                    = [7, 6, 41, 28]
  r3 [   0  0  0  7 ]
```
nnz = 7, row lengths = [2,1,3,1], max length K = 3.

### CSR (Compressed Sparse Row)
```
val    = [4, 1, 3, 2, 5, 6, 7]
col    = [0, 2, 1, 0, 2, 3, 3]
rowptr = [0, 2, 3, 6, 7]          row i occupies positions rowptr[i] .. rowptr[i+1]-1
```
Bytes (FP64 values, int32 indices): val 56 + col 28 + rowptr 20 = **104 B**; plus x 32 B + y 32 B ->
168 B total for 14 flops -> **AI = 0.083**. (For large matrices rowptr/x/y are amortised and AI tends to 1/6.)

### COO (Coordinate)
```
row = [0, 0, 1, 2, 2, 2, 3]   col = [0, 2, 1, 0, 2, 3, 3]   val = [4, 1, 3, 2, 5, 6, 7]
```
16 B per nonzero (two int32 + FP64) = 112 B. Costs more bytes than CSR but each nonzero is
self-describing, so work can be split **per nonzero** (perfect balance).

### ELL (ELLPACK/ITPACK)
Pad every row to K = 3 slots and store **column-major**: slot j of row r at index `j*n + r`.
```
col (K x n, '*' = pad)   val
slot0: [0, 1, 0, 3]      [4, 3, 2, 7]
slot1: [2, *, 2, *]      [1, 0, 5, 0]
slot2: [*, *, 3, *]      [0, 0, 6, 0]
```
12 slots for 7 nonzeros: **storage efficiency 7/12 = 58%**. Bytes read = 12 slots x 4 B (col) + 7 x 8 B
(val; the kernel skips the val read when col == -1) = 104 B, similar to CSR here, but for a matrix
with one long row, K explodes (see A6).

### HYB (Hybrid = ELL + COO)
Choose a small K (say K = 1): ELL holds the first entry of each row, the **overflow** goes to COO.
```
ELL(K=1): col=[0,1,0,3] val=[4,3,2,7]
COO     : (r0,c2,1) (r2,c2,5) (r2,c3,6)
```
ELL part is regular and coalesced; the few long-row entries are handled by COO.

## A4. Design insight and thread mapping

### (a) CSR-scalar: one thread per row
```
warp (4 lanes drawn for clarity)      step k=0   k=1   k=2
lane0 -> row0 (2 nnz)                  4*x0     1*x2   idle
lane1 -> row1 (1 nnz)                  3*x1     idle   idle
lane2 -> row2 (3 nnz)                  2*x0     5*x2   6*x3
lane3 -> row3 (1 nnz)                  7*x3     idle   idle
```
Warp runs `max row length` = 3 steps: useful lane-steps 7 of 12 -> **58% lane utilisation**. Memory:
at step 0 lanes read val[0], val[2], val[3], val[6] - scattered. Good only when rows are short *and* equal.

### (b) CSR-vector: one warp per row (32 lanes cooperate)
```
row2 (3 nnz) handled by 1 warp:   lane0: 2*x0 = 2   lane1: 5*x2 = 15   lane2: 6*x3 = 24   lanes3..31: 0
shuffle-down tree (offsets 16,8,4,2,1):   after 5 steps lane0 holds 2+15+24 = 41  -> y[2]
```
Consecutive lanes read consecutive `val`/`col` -> coalesced. But for a 3-nnz row only 3 of 32 lanes
work (**9% utilisation**) and the 5 shuffle steps are pure overhead. **Rule of thumb** (from Bell &
Garland's CSR-vector discussion): vector wins when the average row length is around a warp (tens of nnz) or
larger; scalar or ELL wins for very short rows. The crossover is hardware dependent: measure.

### (c) ELL: thread per row, column-major
```
step j=0: threads r0..r3 read col[0..3] and val[0..3]  -> 4 consecutive elements: COALESCED
step j=1: threads read slot1 (r1, r3 are pad -> skip)
step j=2: only r2 has real data
```
Coalescing is fixed by *layout*. Imbalance remains: every thread loops K times. If one row has 400
nnz and the rest ~8, K = 400 and ELL stores 50x more slots than needed: **ELL's weakness**.

### (d) COO with per-nonzero threads + segmented reduction
Per nonzero k compute `p[k] = val[k]*x[col[k]]` = [4, 3, 6, 2, 15, 24, 28]. Rows of equal index are
consecutive (COO sorted by row), so summing p within runs of equal `row[]` gives y:
```
row   : 0  0 | 1 | 2   2   2  | 3
p     : 4  3 | 6 | 2  15  24  | 28
sums  : 7      6     41          28      = y  (checked: matches 7,6,41,28)
```
Two implementations: `atomicAdd(&y[row[k]], p[k])` (simple; **what `spmv_formats.cu` does**; contended
on long rows, order-dependent rounding) or a **segmented scan/reduction**: do a warp-level inclusive scan
that restarts at row boundaries, and only the last element of each run writes (carry-out between warps
fixed in a second pass). Span `O(log n)`, no atomics on the hot path. Merge-based SpMV (Merrill & Garland,
"Merge-based Parallel Sparse Matrix-Vector Multiplication") gets COO's perfect balance while keeping CSR's
compact storage by splitting the *merged* sequence of (rows, nonzeros) evenly across threads.

### (e) HYB = best of both
ELL kernel runs the regular bulk with coalescing; COO kernel mops up the overflow. Choosing K: the
Bell-Garland paper ("Efficient Sparse Matrix-Vector Multiplication on CUDA", NVIDIA Technical Report) uses a
heuristic roughly "K such that a good fraction of rows have at least K entries" (I recall about one third;
verify in the paper). The program uses K = average row length as a simple stand-in.

```mermaid
flowchart TD
  Q[Row-length distribution of A] -->|all rows ~equal, short| ELL[ELL / SELL: coalesced thread-per-row]
  Q -->|rows ~ 32+ nnz| CSRV[CSR-vector: warp per row]
  Q -->|short + few huge outliers| HYB[HYB: ELL bulk + COO tail]
  Q -->|very skewed, power-law| MERGE[merge-path / COO segmented reduction]
  Q -->|short rows, mixed| CSRS[CSR-scalar: simplest, fine if cached]
```

## A5. Work / span / traffic summary

| Kernel | Work | Span | Min bytes (FP64+int32) | Weak point |
|--------|------|------|------------------------|-----------|
| CSR-scalar | 2 nnz | O(max row len) | 12 nnz + 4n + vec | uncoalesced, imbalance |
| CSR-vector | 2 nnz (+ 31/32 idle lanes on short rows) | O(len/32 + log 32) | same | idle lanes on short rows |
| ELL | 2 n K flops issued (incl. padding) | O(K) | up to (12 K n) | padding waste |
| COO | 2 nnz | O(log nnz) segmented, O(row len) atomics | 16 nnz | more bytes, atomics |
| HYB | 2 nnz | O(K + COO part) | 12 K n + 16 overflow | tuning K, two launches |

Hand check of the tiny example: ELL slots 12 (58% efficient); CSR-scalar lane-steps 7/12 (58%); CSR-vector
lane-steps for row 2: 3/32. These small numbers are exactly the quantities that matter on real matrices,
just with bigger n.

## A6. Implementation, pitfalls, when NOT to use
Implementation: `code/spmv_formats.cu` (all five kernels, skewed random matrix, CPU check, timing).
Experiment: edit `make_matrix` to add a single dense row and watch ELL's slot count and CSR-scalar's warp
time blow up (the program prints ELL storage efficiency).

Pitfalls
* **Format conversion costs**: building ELL/HYB from CSR is worthless if you do only a few SpMVs; it pays off
  in iterative solvers with hundreds of SpMVs with the same matrix.
* **`x` gather locality** dominates for unstructured matrices; reordering (e.g. reverse Cuthill-McKee) can
  help more than any format. Cache the matrix pattern; use `__ldg`/read-only cache for x.
* **Atomics on doubles** need sm_60+; the results are non-deterministic in the last bits.
* **ELL col = -1 sentinel**: forgetting to skip the multiply on pad slots reads `x[-1]`.
* **Do not hand-write production SpMV**: cuSPARSE (`cusparseSpMV` in the generic API) selects algorithms;
  the legacy HYB type was, as I recall, removed from recent cuSPARSE - check your CUDA version's docs.
  Write your own only to learn, or for a fused custom pipeline.
* When NOT to use CSR-vector: matrices with < ~8 nnz/row (stencils): 3D 7-point stencil rows are 7 nnz, a
  warp per row wastes 78% of lanes. Use scalar/ELL (or exploit the stencil structure, matrix-free).

---

# PART B - DENSE: blocked LU, Cholesky, QR

## B1. LU: serial baseline

```
for k in 0..n-1:                       // right-looking, no pivoting for clarity
    for i in k+1..n-1:  A[i][k] /= A[k][k]                      // multipliers  (column of L)
    for i in k+1..n-1:
        for j in k+1..n-1:  A[i][j] -= A[i][k] * A[k][j]        // rank-1 update of trailing matrix
```
Work `2/3 n^3`. (Real code swaps rows for numerical stability: **partial pivoting**, picking the largest
|A[i][k]| in column k.)

## B2. Why it does not map directly

* **n sequential steps**: step k needs the result of step k-1 -> span `O(n)` outer steps.
* Each step is a rank-1 update: reads and writes `(n-k)^2` elements and does `2(n-k)^2` flops, i.e. per
  element 16 B (read + write FP64) for 2 flops -> **AI = 1/8 flop/B**: memory-bound BLAS-2, no reuse
  even though the total work is O(n^3).
* Pivot search is a reduction across a column plus a row swap: tiny, latency-bound, serial-looking.

## B3. Design insight: delay the updates, aggregate them into GEMM

Process `nb` columns at a time. Partition `A = [[A11, A12],[A21, A22]]` with `A11` being nb x nb:
```
1. PANEL   : factor [A11; A21] = [L11; L21] * U11   (small, narrow, latency-bound; unblocked LU)
2. TRSM    : U12 = L11^{-1} A12                      (nb x (n-nb): columns are independent -> parallel)
             (L21 is produced by step 1 in a panel algorithm; the CUDA file computes it as A21 U11^{-1})
3. GEMM    : A22 <- A22 - L21 * U12                  ((n-nb) x (n-nb) x nb: fast, tensor-core friendly)
4. recurse on A22
```
The rank-1 updates of nb consecutive steps were *accumulated into one rank-nb update*. In the GEMM each
element of A22 is read+written once (16 B) for `2*nb` flops -> **AI ~ nb/8 flop/B** (e.g. nb=32 -> 4;
nb=128 -> 16), plus tiles of L21/U12 reuse from shared memory. This is the single most important idea of
dense GPU linear algebra: *turn BLAS-2 into BLAS-3*.

```
          k   k+nb              n
    k   +-----+-------------------+      step 1 (panel)  : A11 + A21 (the thin column strip)
        | A11 |      A12          |      step 2 (TRSM)    : A12 -> U12   and (A21 -> L21)
 k+nb   +-----+-------------------+      step 3 (GEMM)    : A22 -= L21 * U12  <-- ~all the flops
        | A21 |      A22          |
        |     |  (trailing matrix)|
    n   +-----+-------------------+
```
```mermaid
flowchart LR
  P[panel LU of block column] --> T1[TRSM: U12]
  P --> T2[TRSM: L21]
  T1 --> G[GEMM: A22 -= L21 U12]
  T2 --> G
  G --> N[next iteration on A22]
```

### B3.1 Hand trace (4x4, nb = 2)
```
A = [ 2 1 1 0 ]      Unblocked answer (multipliers are L, below diag):
    [ 4 3 3 1 ]      L = [1 0 0 0; 2 1 0 0; 4 3 1 0; 3 4 1 1]
    [ 8 7 9 5 ]      U = [2 1 1 0; 0 1 1 1; 0 0 2 2; 0 0 0 2]
    [ 6 7 9 8 ]
```
Blocked, nb=2, iteration 1:
1. Panel (first two columns): L11=[[1,0],[2,1]], U11=[[2,1],[0,1]], L21=[[4,3],[3,4]].
2. TRSM: A12=[[1,0],[3,1]]. Row 0 of U12 = [1,0]. Row 1 = [3,1] - 2*[1,0] = [1,1]. So U12=[[1,0],[1,1]].
3. GEMM: L21*U12 = [[4*1+3*1, 4*0+3*1],[3*1+4*1, 3*0+4*1]] = [[7,3],[7,4]].
   A22 = [[9,5],[9,8]] - [[7,3],[7,4]] = [[2,2],[2,4]].
Iteration 2 on the 2x2 [[2,2],[2,4]]: multiplier 2/2 = 1, then 4 - 1*2 = 2 -> U22=[[2,2],[0,2]], L22 mult = 1.
Result matches the unblocked L, U (and the Python file prints `[[2,1,1,0],[2,1,1,1],[4,3,2,2],[3,4,1,2]]` packed).

### B3.2 Work / span / traffic
* Work: `2/3 n^3`. Fraction in GEMM for block size nb: about `1 - 3nb/(2n)` (e.g. n=1024, nb=32: ~95%).
  The rest (panel + TRSM) is `O(n^2 nb)`.
* Span: `n/nb` outer iterations; each has a panel of `nb` sequential pivot steps -> span ~ `O(n)` still, but
  with a *tiny constant* compared with n sequential full-matrix sweeps. The outer sequence is the
  bottleneck for small n: for n=256, nb=32 there are 8 iterations of 4 dependent kernel launches each.
* Look-ahead: panel k+1 only needs the **first block column** of the iteration-k trailing update. Update that
  strip first, start factoring panel k+1 (on CPU in MAGMA-style hybrids) while the GPU does the rest of the
  GEMM -> panel latency is hidden.
* Pivoting costs: per column an argmax reduction + row swap (dependence chain in the panel). Variants
  (e.g. tournament / communication-avoiding pivoting) cut the number of synchronisations.

## B4. Cholesky: the SPD special case

Serial baseline (right-looking): for each k: `L[k][k] = sqrt(A[k][k])`; `L[i][k] = A[i][k]/L[k][k]`;
`A[i][j] -= L[i][k] L[j][k]` for `k<j<=i` (only the lower triangle). Work `n^3/3` (half of LU), **no
pivoting** (SPD guarantees positive pivots), numerically stable. Blocked form is LU's with SYRK in place of
GEMM:
```
POTRF  L11 = chol(A11)               (nb x nb, one block)
TRSM   L21 = A21 L11^{-T}
SYRK   A22 -= L21 L21^T              (lower triangle only; GEMM for off-diagonal tiles)
```
**Tile DAG view** (as in tile algorithms such as PLASMA/MAGMA/StarPU-style runtimes): split into T x T tiles.
Task counts: POTRF = T, TRSM = T(T-1)/2, SYRK = T(T-1)/2, GEMM = T(T-1)(T-2)/6. For T=4: 4+6+6+4 = **20
tasks**; the critical path alternates POTRF -> TRSM -> SYRK per step: `3T-2 = 10` tasks -> average
parallelism 20/10 = 2 at T=4, growing like `T^2` for large T. A dependency-driven schedule (or CUDA Graph)
lets independent GEMM/SYRK tiles from different steps overlap, which a strict step-by-step (bulk-
synchronous) loop cannot.

## B5. QR: Householder, WY blocking, and TSQR

Serial baseline (Householder): for column k build a reflector `H = I - 2 v v^T / (v^T v)` that zeroes
entries below the diagonal of column k, then apply it to the remaining columns. Work for m x n:
`2mn^2 - 2n^3/3` (about 2x LU for square). Why Householder and not Gram-Schmidt: classical Gram-Schmidt
loses orthogonality like `kappa^2 * u` (modified GS: `kappa * u`); Householder Q is orthogonal to `O(u)` regardless of conditioning.

Why it does not map: each reflector needs a **norm (reduction over a column)** and then a matrix-vector product
`w = A^T v` plus a rank-1 update: BLAS-2 again, with `n` dependent steps.

**Design insight 1 (blocked / compact WY)**: accumulate nb reflectors as `H1...Hnb = I - V T V^T`
(V: m x nb, T: nb x nb upper triangular). Apply to the trailing matrix as three GEMM-shaped steps:
`W = V^T C`, `W = T^T W`, `C -= V W`. Same idea as LU: panel factor (BLAS-2, narrow) + big GEMM updates.

**Design insight 2 (TSQR for tall-skinny, m >> n)**: a panel (or least-squares matrix) is so tall that a
single thread block cannot hold it. Split into row blocks, QR each independently, stack the small R factors,
QR again (a reduction tree where the "+" operator is "stack and re-factor"):
```
 A = [A1; A2; A3; A4]           level 0 (parallel across blocks):  Ai = Qi Ri
                                level 1: [R1;R2] = Q12 R12 , [R3;R4] = Q34 R34
                                level 2: [R12;R34] = Q R   -> R is the R of A
```
Tiny hand-check (n = 1 column): A = [3,4,0,12]^T. Blocks [3,4] -> R = 5 (norm), [0,12] -> R = 12.
Stack [5,12] -> R = 13. And ||A|| = sqrt(9+16+0+144) = sqrt(169) = 13. (Sign may be -13 depending on
reflector convention; R is unique only up to row signs, which is why `dense_algos_cpu.py` checks `R^T R = A^T A`.)
Traffic: A is read **once** in parallel; the tree only touches n x n matrices -> communication optimal.

Pitfalls: Cholesky-QR (`R = chol(A^T A)`) is fast but squares the condition number; fine for
well-conditioned panels, dangerous otherwise. Blocked Householder needs the T-factor build (small, serial).
Implementation: only the block algebra is given, in `dense_algos_cpu.py` (blocked Cholesky, 2-level TSQR);
the CUDA effort in this module goes to LU, whose structure Cholesky and QR share. Production: cuSOLVER
(`cusolverDn*getrf/potrf/geqrf`), MAGMA, or CUTLASS-based custom GEMMs (see modules 25-27 if present).

## B6. Implementation of blocked LU, and mapping to threads

`code/blocked_lu.cu`, NB = 32, one launch per step:
```
diag_lu   <<<1, 32>>>     one block, 32 threads, NBxNB tile in shared memory (thread t = row t)
trsm_L21  <<<ceil(rem/64), 64>>>  thread = ROW i below the block; l[0..NB) in registers
trsm_U12  <<<ceil(rem/64), 64>>>  thread = COLUMN c right of the block; neighbours read neighbouring c: coalesced
gemm_update <<<(rem/16)^2, 16x16>>> shared-memory tiles Ls[16][32], Us[32][16], inner dim NB
```
Each launch depends on the previous in-stream (implicit synchronisation). The 16x16 thread tile with
no register blocking reaches only a fraction of peak: **the file shows the design, not a fast GEMM**. A fast
version would use register tiling or cuBLAS/CUTLASS for step 3 (or tensor cores via modules 24, 26).

Pitfalls / when NOT to use
* **No pivoting** -> only safe for diagonally dominant / SPD-like matrices. General matrices need partial
  pivoting (row swaps + argmax). The file's test matrix is built diagonally dominant on purpose.
* Small n (< a few hundred) is latency-bound: use a single-block algorithm or batched APIs; n launches x 4
  kernels is slower than the math.
* Do not write this for production: use `cusolverDnDgetrf` + `getrs`, or Cholesky if the matrix is SPD (half the
  flops, no pivoting, better stability).
* Solving: after factoring, `A x = b` is two **triangular solves** (forward then back), which are inherently
  sequential (span O(n)); with many right-hand sides they become TRSM (parallel across RHS).

---

# PART C - Conjugate Gradient on the GPU

## C1. Serial baseline and what CG is doing

Solve `A x = b`, A SPD, sparse. CG minimises `f(x) = 1/2 x^T A x - b^T x` by walking along
**A-conjugate** directions (`p_i^T A p_j = 0`), so no direction is ever undone.
```
x = 0; r = b; p = r; rr = r.r
repeat:
    Ap    = A p                 // SpMV (the only use of A)
    alpha = rr / (p . Ap)       // dot
    x    += alpha p             // axpy
    r    -= alpha Ap            // axpy
    rr'   = r . r               // dot
    p     = r + (rr'/rr) p      // xpay
    rr    = rr'
until sqrt(rr) < tol * ||b||
```
Exact arithmetic: converges in at most n iterations; practically it needs `~sqrt(kappa)` iterations since
the error contracts by about `(sqrt(kappa)-1)/(sqrt(kappa)+1)` per iteration. For the 2-D Poisson matrix
`kappa = O(m^2)` on an m x m grid, so iterations grow like `O(m)` (the program prints this). Independent check, not the CUDA file: a numpy CG on this matrix with b = ones, tol 1e-8 took 28, 59, 119, 239, 470 iterations for m = 16, 32, 64, 128, 256, i.e. about 1.85 m, which is below the program's maxit = 5m.

### Hand trace (A = [[4,1],[1,3]], b = [1,2], x0 = 0)
```
iter1: r=p=[1,2], rr=5.    Ap=[4+2, 1+6]=[6,7].  p.Ap=6+14=20.   alpha=5/20=0.25
       x=[0.25,0.5]  r=[1-1.5, 2-1.75]=[-0.5,0.25]  rr'=0.25+0.0625=0.3125  beta=0.3125/5=0.0625
       p=[-0.5+0.0625*1, 0.25+0.0625*2]=[-0.4375,0.375]
iter2: Ap=[4(-0.4375)+0.375, -0.4375+3(0.375)]=[-1.375, 0.6875]
       p.Ap=0.6015625+0.2578125=0.859375   alpha=0.3125/0.859375=4/11=0.363636
       x=[0.25-0.4375*4/11, 0.5+0.375*4/11]=[1/11, 7/11]
check: A x = [4/11+7/11, 1/11+21/11] = [1, 2] = b   (n=2 -> done in 2 iterations)
```
(The Python file prints exactly this: `alpha=0.25`, `alpha=0.363636`, `x=[0.0909..., 0.6363...]`.)

## C2. Why it does not map directly

1. Iterations are **strictly sequential** (iteration i+1 needs alpha, beta from iteration i): span =
   iterations x per-iteration span; you cannot parallelise across iterations.
2. Every step is **memory-bound** (SpMV, dot, axpy: AI ~ 0.1).
3. Two **global reductions** per iteration (the dots). A dot product across the whole GPU needs all blocks to
   finish before the scalar exists: a grid-wide synchronisation, i.e. a kernel boundary, and a scalar that
   the *next* kernel needs as an argument.

## C3. Design insight

Parallelise **inside** each iteration; make each piece bandwidth-efficient; attack the sync overhead.
```
per iteration (n unknowns, nnz ~ 5n for a 2-D 5-point stencil):
  [SpMV  Ap=A p ]  one warp/row (CSR-vector) or ELL for stencils
        |
  [dot p.Ap]  grid-stride partial sums -> block tree -> atomicAdd (or two-pass) ---> alpha  (host or device)
        |
  [axpy x] [axpy r]  fully parallel, coalesced
        |
  [dot r.r] -------------------------------------------------------------------> beta
        |
  [xpay p]
```
Dot product structure (the pattern behind every reduction):
```
 thread i accumulates  a[i]*b[i] + a[i+stride]*b[i+stride] + ...   (grid-stride loop, coalesced)
 block: shared-memory tree  8 -> 4 -> 2 -> 1 (log2(blockDim) steps, __syncthreads between)
 grid : one atomicAdd per block into a scalar
```
### Traffic per iteration (FP64, stencil with nnz = 5n, ideal caching of x)
| Step | Bytes | Flops |
|------|-------|-------|
| SpMV | 12*5n + 4n (rowptr) + 8n (x) + 8n (y) = 80n | 10n |
| dot p.Ap | 16n | 2n |
| axpy x | 24n | 2n |
| axpy r | 24n | 2n |
| dot r.r | 8n | 2n |
| xpay p | 24n | 2n |
| **total** | **~176n** | **~20n** -> **AI ~ 0.11** |

Consequences: on a bandwidth `B` GPU one iteration costs at least `176 n / B`. **Kernel fusion** removes
re-reads: fuse `axpy r` with the `r.r` dot (read r once, write once, accumulate), fuse `xpay` into the next SpMV
read, fuse `p.Ap` into the SpMV epilogue (each warp already has Ap[i]). Fusing the two dots and axpys cuts
the vector-op traffic from 96n to about 72n bytes (derive it in Exercise 6).

### Synchronisation design
* Naive (what `cg_gpu.cu` does): `cudaMemcpy` the dot result to the host to compute alpha -> 2 host
  round trips per iteration, each a pipeline drain. Fine for large n (kernel time >> launch latency); painful
  for small n.
* Better: compute `alpha`, `beta` in a 1-thread kernel (scalars stay in device memory), let kernels read
  them through pointers, and check convergence only every k iterations. Then capture the whole iteration in
  a **CUDA Graph** to remove launch overhead.
* Further: **pipelined / communication-hiding CG** (Ghysels & Vanroose, "Hiding global synchronization
  latency in the preconditioned Conjugate Gradient algorithm") reorders the recurrences so the reduction
  overlaps with the SpMV, at the price of slightly worse numerical stability.

### Work / span
Per iteration `W = O(nnz + n)`, `S = O(log n)` (reductions) + SpMV span. Total span = iterations x `O(log n)`;
iterations ~ `sqrt(kappa)`. **Preconditioning** reduces iterations but must itself be parallel:
Jacobi (divide by diagonal; trivial, weak), polynomial/Chebyshev (just SpMVs), AMG (good, complex);
incomplete Cholesky/LU is strong but its triangular solves are sequential (needs level-scheduling /
colouring).

## C4. Implementation, pitfalls, when NOT to use
Implementation: `code/cg_gpu.cu` (Poisson matrix, CSR-vector SpMV, dot/axpy/xpay, CPU CG reference, compares
iteration counts, true residual, and solution difference).

Pitfalls
* **Non-deterministic dot**: `atomicAdd` order changes rounding; iteration counts can differ by 1 between runs.
  Use a two-pass deterministic reduction when reproducibility matters.
* **Residual drift**: the recursively updated `r` slowly diverges from the true `b - A x`; the program
  computes the true residual at the end. Production codes recompute it periodically.
* A must be SPD. Indefinite or non-symmetric matrices need MINRES/GMRES/BiCGSTAB.
* Ill-conditioned problems without a preconditioner may need thousands of iterations; CG is only as good as
  its preconditioner.
* When NOT to use CG: small dense systems (direct LU/Cholesky is cheaper and exact); many right-hand sides with
  one matrix (factor once, reuse); matrices so badly conditioned that no available preconditioner helps.

---

# PART D - Batched small matrices

## D1. Serial baseline
```
for b in 0..batch-1:  solve A_b x_b = r_b      // Gauss elimination, N ~ 4..32
```
Each solve costs ~ `2/3 N^3` flops; at N = 6 that is 144 flops (plus ~N^2 = 36 for substitutions): trivial.

## D2. Why it does not map directly
* One cuSOLVER/cuBLAS call per matrix: each launch costs microseconds (illustratively several microseconds)
  while the math is nanoseconds -> **launch overhead dominates by orders of magnitude**.
* One thread block per matrix: a 6x6 problem has 36 elements; a 128-thread block is mostly idle, and the
  `N` sequential pivot steps need `__syncthreads()` each.
* A single matrix has too little parallelism; **the parallelism is across the batch**.

## D3. Design insight: "a matrix per thread (or per warp), data layout interleaved"
```
 thread b owns matrix b entirely in registers:  double a[N][N], r[N];

 Interleaved layout:  element (i,j) of matrix b at   Aint[(i*N + j) * batch + b]

 lanes   b=0  1  2 ... 31          (one warp, reading element (i,j))
 address  base + 8b ...            -> 32 consecutive doubles = 256 B = 2 full cache lines: coalesced

 Natural layout (matrix after matrix): lane b reads  base + b*N*N*8    (stride 288 B for N=6)
 -> each lane in its own 32-byte sector: ~4x more sectors than needed.
```
Choosing the mapping by size N (double precision; thresholds are rules of thumb, tune by measuring):

| N | mapping | why |
|---|---------|-----|
| <= ~8-10 | thread per matrix, registers | N^2 doubles = 2N^2 registers; N=6 -> 72 regs fine; N=16 -> 512 > 255 limit -> spills |
| ~8-32 | warp per matrix | lanes share rows; use `__shfl_sync` for pivot row broadcast |
| >~ 32 | block per matrix (shared memory) | enough parallelism per matrix to feed a block |
| larger / many RHS | cuBLAS/cuSOLVER batched APIs | e.g. `cublasDgemmStridedBatched`, `cublasDgetrfBatched` (look up current names) |

Registers need **compile-time indices**: all loops are `#pragma unroll` with constant bounds, otherwise `a[i][j]`
goes to local memory (slow). This also means pivoting (a data-dependent row swap) is awkward: a swap with
runtime index forces local memory unless you use select tricks. That is why the file skips pivoting.

### Hand trace (N=2): A = [[4,1],[2,3]], r = [5,5]
```
p=0: inv=1/4=0.25; i=1: f = a10*inv = 0.5; a11 = 3 - 0.5*1 = 2.5; r1 = 5 - 0.5*5 = 2.5
back-substitution: x1 = 2.5/2.5 = 1;  x0 = (5 - 1*1)/4 = 1       -> x=[1,1]; check 4+1=5, 2+3=5
```

### Traffic and intensity (N=6, FP64)
Bytes per system = (N^2 + 2N) * 8 = 48*8 = 384 B (read A and r, write x). Flops ~ `2/3 N^3` = 144.
**AI = 0.375 flop/B**: still memory-bound, so coalesced access (the layout trick) is the whole game. The
program prints these numbers. Work over the batch `= batch * O(N^3)`, span `= O(N)` per matrix, and
*all matrices in parallel* (span of the whole batch is just `O(N)`).

## D4. Implementation, pitfalls, when NOT to use
Implementation: `code/batched_small.cu`.
* Layout conversion cost: if your producer emits "matrix after matrix", the transpose to interleaved is an extra
  pass over the data. Generate data in interleaved form from the start.
* Divergence is nil (same code for all) but **register spills** silently kill performance: check
  `nvcc -Xptxas -v`.
* Pivoting: omitted; do not use on matrices that are not diagonally dominant/SPD.
* When NOT to use: a few large matrices (use ordinary GETRF), or N > ~32 (use block/warp mappings or library
  batched routines).

---

# PART E - Mixed-precision iterative refinement

## E1. Serial baseline
Solve `A x = b` in FP64 by LU: `2/3 n^3` FP64 flops.

## E2. Why change it
On many GPUs FP32 (and especially FP16/BF16 on tensor cores) has much higher throughput than FP64: the
ratio ranges from about 2:1 on HPC-class parts to a large factor (tens) on others - look up your GPU
(illustrative range, not a measurement). Half precision also halves memory. But low precision alone gives
only ~`kappa * u` accuracy.

## E3. Design insight: do the O(n^3) in low precision, repair the answer with O(n^2) steps in high precision
```
1. Factor  A ~ L U              in LOW precision (FP32/FP16)           cost 2/3 n^3, once
2. Solve   x0 = U^-1 L^-1 b     low precision                          cost 2 n^2
repeat:
3.   r = b - A x                HIGH precision (FP64)                  cost 2 n^2   <- essential
4.   d = U^-1 L^-1 r            low precision, reuse the factors      cost 2 n^2
5.   x = x + d                  high precision
until ||r|| small
```
Why it works: step 4 solves `A d = r` *approximately*. If the low-precision solver has relative error
`rho ~ kappa(A) * u_low` (< 1), then the error of x shrinks by about that factor every iteration, down to the
limit set by the FP64 residual. **If `kappa(A) * u_low >= ~1` it diverges** (factorisation is garbage); then
use GMRES-IR (use the low-precision LU as a *preconditioner* for GMRES; see Carson & Higham, "Accelerating
the solution of linear systems by iterative refinement in three precisions") or a higher low precision.

```
 data/compute:   A (FP64, kept) ---- factor ---> LU (FP32/FP16, 2/3 n^3, tensor cores)
                    |                                   |
                    +-- residual r=b-Ax (FP64) <--------+  solve LU d = r (low) --> x += d (FP64)
```

### Hand trace (idealised): A = [[4,3],[6,3]], b = [7,9], true x = [1,1]
Suppose the low-precision solver returns `x0 = [0.9, 1.1]` (10% error).
```
r = b - A x0 = [7 - 3.6 - 3.3, 9 - 5.4 - 3.3] = [0.1, 0.3]
A^{-1} = -1/6 [[3,-3],[-6,4]]   ->  exact d = A^{-1} r = [0.1, -0.1]
x0 + d = [1.0, 1.0]  (a perfect solver would finish in one step)
```
With a solver that is only 10%-accurate (rho = 0.1), d is off by ~10%: the new error is ~1% = 0.1 x 0.1.
Error history `1e-1, 1e-2, 1e-3, ...` until it hits the FP64 floor around 1e-16. That is the linear convergence of IR.
The real run in `dense_algos_cpu.py` (24x24 Hilbert-plus-small-diagonal matrix, LU simulated in FP32 by
rounding every operation, residual in FP64) printed errors `1.07e-05, 4.32e-12, 9.46e-14, ...` on the
author's machine (one run, your numbers may differ slightly): the FP32 factorisation error ~1e-5 collapses in a
single refinement step and then sits at the FP64 floor (here ~1e-13 rather than 1e-16: the forward-error floor is about kappa(A) * u64, and kappa(A) > 1).

### Cost model (worked)
Factor `2/3 n^3` low-precision flops; each refinement iteration `~ 2n^2` (FP64 residual) + `2n^2` (two triangular
solves) = `4n^2`. For n = 10,000: factor 6.7e11 vs `4e8` per iteration, so 3-5 iterations add well under 1%
of the factorisation flops (but note the triangular solves and the matvec are memory-bound, so in *time* the
iterations cost more than the flop ratio suggests, yet still small). Speedup is roughly the
low:high throughput ratio of the factorisation. Memory: L,U in FP32 take half of FP64 (A still kept in FP64 for the residual).

## E4. Implementation, pitfalls, when NOT to use
Implementation: `code/dense_algos_cpu.py` (`ir_check`; change the test matrix to a harder one and watch it
fail to converge). GPU form: factor with cuSOLVER/cuBLAS in FP32 (or the iterative-refinement solvers
cuSOLVER provides - look up `cusolverDnIRSXgesv` and its relatives in your CUDA version), residual with a
FP64 GEMV/GEMM.
Pitfalls
* The residual **must** be computed in higher precision; otherwise refinement stalls at the low precision accuracy.
* FP16 has max ~65504 and tiny range: **scale** A (equilibrate) before converting or you get inf/underflow.
* Convergence needs `kappa(A)*u_low < 1`; check/cap iterations; fall back to FP64 LU if it stalls.
* Accuracy target is "FP64-level *backward* error"; forward error is still `kappa * u_64`.
* When NOT to use: tiny matrices (overhead), already-well-supported FP64 hardware where FP64:FP32 is 1:2 (small
  gain), extremely ill-conditioned A.

---

# PART F - Choosing among designs (decision summary)

| Problem | First choice | Why |
|---------|--------------|-----|
| Sparse, stencil-like uniform rows | ELL / SELL or matrix-free | coalesced, no wasted indices |
| Sparse, rows ~ >=32 nnz | CSR-vector | coalesced warp-per-row |
| Sparse, power-law degrees | merge-based CSR or COO + segmented reduction | balance |
| Sparse + few outlier rows | HYB (ELL + COO tail) | regular bulk, flexible tail |
| Dense n >~ 1000 | library blocked LU/Cholesky/QR | BLAS-3 + look-ahead |
| SPD dense | Cholesky | half flops, no pivoting |
| Tall-skinny least squares | TSQR | one pass, tree reduction |
| Large sparse SPD | preconditioned CG | memory-bound but cheap per iteration |
| Many small systems | batched, thread/warp per matrix, interleaved | parallelism across batch |
| Dense solve, FP32/FP16 much faster than FP64 | mixed-precision IR | O(n^3) in low precision |

## Suggested path
1. Run `python3 code/dense_algos_cpu.py`; match every printed number with the hand traces above.
2. Read A (formats) with `code/spmv_formats.cu` open. Build it, run it, then add a dense row.
3. Do B3 hand trace yourself on a different 4x4 matrix, then read `blocked_lu.cu`.
4. Read C, run `cg_gpu.cu` for m = 64, 128, 256 and verify the iteration count scales ~ m.
5. D and E, then `exercises.md`.

## Sources (by title; verify details yourself)
* Bell, Garland: "Efficient Sparse Matrix-Vector Multiplication on CUDA" (NVIDIA Technical Report).
* Merrill, Garland: "Merge-based Parallel Sparse Matrix-Vector Multiplication".
* Golub, Van Loan: "Matrix Computations".
* Demmel et al.: "Communication-optimal parallel and sequential QR and LU factorizations" (TSQR/CALU).
* Ghysels, Vanroose: "Hiding global synchronization latency in the preconditioned Conjugate Gradient algorithm".
* Carson, Higham: "Accelerating the solution of linear systems by iterative refinement in three precisions".
* Shewchuk: "An Introduction to the Conjugate Gradient Method Without the Agonizing Pain".
