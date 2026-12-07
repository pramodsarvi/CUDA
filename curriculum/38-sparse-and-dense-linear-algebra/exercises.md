# Exercises - Module 38 (graded) + quiz

Honesty note: CUDA files were never compiled by the author; exercises that say "run" assume you fix any
compile errors first. Numeric answers below were derived by hand (and the CPU ones checked with
`code/dense_algos_cpu.py`).

## Level 1 - Paper (no GPU)

**E1. CSR/ELL/COO by hand.** Matrix rows: r0=[0 2 0 0], r1=[1 0 3 0], r2=[0 0 0 0], r3=[4 5 6 7], x=[1,1,1,1].
(a) Write CSR (val, col, rowptr), COO, and column-major ELL. (b) ELL storage efficiency? (c) Pick K=2 HYB: list
the COO overflow. (d) Compute y.

**E2. Warp utilisation.** For E1, assume a warp of 4 lanes, one row per lane (CSR-scalar). How many lane-steps
are issued and how many are useful? Repeat for CSR-vector with a 4-lane warp per row.

**E3. Arithmetic intensity.** For CSR FP32 values + int32 indices, what is the max AI (ignoring x, y, rowptr)?
If a GPU has 800 GB/s, what is the upper bound on GFLOP/s for SpMV from this AI alone?

## Level 2 - Hand trace

**E4. Blocked LU.** Take A = [[4,2,1,0],[8,7,3,1],[4,8,9,3],[0,2,8,9]]. Compute L and U unblocked, then redo it
with nb=2 (panel, TRSM, GEMM) and confirm the trailing update A22 equals the unblocked after-two-steps matrix.

**E5. CG by hand.** A=[[2,0],[0,5]], b=[2,5]. Run CG from x0=0. How many iterations to converge and why?
(Hint: A has two distinct eigenvalues.) Then A=[[2,1],[1,2]], b=[3,3].

**E6. Traffic accounting.** Using the C3 table, derive the vector-op bytes per CG iteration after fusing:
(i) p.Ap into the SpMV epilogue, (ii) axpy r with r.r. Which of the 5 vector kernels' traffic remains?
Express the total (SpMV + vector ops) per iteration for the 5-point stencil and the AI.

## Level 3 - Code

**E7. SpMV experiment.** Add to `spmv_formats.cu` (a) one row with n/2 nonzeros, (b) matrix with every row
exactly 8 nnz. Predict (before running) which format wins in each case and why; then measure. Report ELL's
storage efficiency in each case.

**E8. Deterministic dot.** Replace the `atomicAdd` in `cg_gpu.cu::dot` by a two-pass reduction (partial sums to a
global array, second kernel reduces). Verify iteration count is identical across 10 runs.

**E9. Device-side scalars.** Remove the host round trips from CG: write a `scalars` kernel that computes alpha,
beta on the device and have axpy kernels read them via pointers. Check every 10 iterations for convergence.
(Stretch: capture one iteration in a CUDA Graph.)

**E10. Add pivoting to the batched solver for N=4** by explicit unrolled compare/select (no runtime array
indexing) and test with a matrix whose a[0][0] = 0.

**E11. (Stretch) Replace the shared-memory `gemm_update` in `blocked_lu.cu` with a cuBLAS `cublasDgemm` call**
(mind that A is row-major while cuBLAS is column-major: think of transposes) and compare to the CPU result.

## Quiz (answers at the bottom)

Q1. Why is SpMV memory-bound regardless of format?
Q2. Why is ELL stored column-major?
Q3. A matrix has avg 6 nnz/row and one row with 5000. Name two reasonable designs.
Q4. Why does blocked LU have higher arithmetic intensity than unblocked?
Q5. Which flop count is bigger for square n x n: LU, Cholesky, Householder QR? Order them.
Q6. What does TSQR use as its "reduction operator"?
Q7. Name two reasons CG is hard to scale at small n on a GPU.
Q8. In batched small solves, why interleaved layout?
Q9. In iterative refinement, which operation must be in high precision, and why?
Q10. When does iterative refinement fail?

---

## Answers

**E1.** (a) val=[2,1,3,4,5,6,7]; col=[1,0,2,0,1,2,3]; rowptr=[0,1,3,3,7]. COO row=[0,1,1,3,3,3,3]. ELL K=4:
slot0 cols [1,0,*,0] vals [2,1,0,4]; slot1 cols [*,2,*,1] vals [0,3,0,5]; slot2 [*,*,*,2] [0,0,0,6]; slot3 [*,*,*,3] [0,0,0,7].
(b) 7 nonzeros / 16 slots = 43.75%. (c) K=2: ELL holds first two entries of each row; overflow = (r3,c2,6),(r3,c3,7). (d) y=[2,4,0,22].

**E2.** CSR-scalar: row lengths [1,2,0,4] -> warp runs 4 steps x 4 lanes = 16 lane-steps, 7 useful (43.75%).
CSR-vector (one 4-lane warp per row): rows take ceil(len/4) steps = 1,1,0,1 -> plus reduction steps (log2 4 = 2 each);
useful lane-steps are 7 out of 3 steps x 4 lanes = 12 (58%) before reduction overhead. (Row 2 is empty: no work.)

**E3.** FP32 value + int32 index = 8 B per nnz, 2 flops -> AI = 0.25 flop/B. At 800 GB/s bound = 200 GFLOP/s.
(An upper bound; real kernels get less.)

**E4.** Unblocked: step0 multipliers are 2, 1, 0: row1=[7-4,3-2,1]=[3,1,1]; row2=[8-2,9-1,3]=[6,8,3]; row3 unchanged [2,8,9]. Step1: pivot 3: mults 2 (row2), 2/3 (row3).
row2: [8-2*1, 3-2*1]=[6,1]; row3: [8-(2/3)*1, 9-(2/3)*1] = [22/3, 25/3]. Step2: pivot 6; mult (22/3)/6 = 11/9; row3: 25/3 - (11/9)*1 = 75/9-11/9=64/9.
So U diag = 4,3,6,64/9. Blocked nb=2: A22 after = [[6,1],[22/3,25/3]] (GEMM result must equal this).
Packed result (verified with `blocked_lu` in `dense_algos_cpu.py`, nb=1 and nb=2 agree): rows [4,2,1,0],[2,3,1,1],[1,2,6,1],[0,0.6667,1.2222,7.1111].

**E5.** Diagonal A: eigenvalues 2 and 5, two distinct -> CG converges in 2 iterations (Krylov space dimension = number of distinct
eigenvalues): iter1: r=p=b=[2,5], rr=29, Ap=[4,25], pAp=8+125=133, alpha=29/133; iter 2 finishes it giving x=[1,1].
Second: A=[[2,1],[1,2]], b=[3,3]: b is an eigenvector (eigenvalue 3) so CG converges in **1** iteration: r=p=[3,3], Ap=[9,9], rr=18, pAp=54, alpha=1/3, x=[1,1].

**E6.** After fusion: SpMV 80n (+ dot free) ; axpy x 24n; fused axpy-r+dot 24n; xpay 24n -> vector ops 72n (vs 96n),
total 152n vs 176n; AI = 20n/152n = 0.13. (Remaining kernels: axpy x, axpy r(+dot), xpay.)

**E7.** (a) one half-dense row: ELL K ~ n/2 => storage efficiency ~ 2*avg/n-ish tiny (catastrophic); CSR-scalar warp containing that row runs the long loop alone; CSR-vector/merge/HYB-COO win. (b) uniform 8: ELL ~100% efficient, wins or ties with CSR-scalar; CSR-vector wastes 24 of 32 lanes.

**E8-E11.** Open-ended; acceptance: E8 identical iteration count and bitwise-identical final residual across runs; E9 same final x as before within 1e-9; E10 matches CPU solve with partial pivoting; E11 max error vs CPU < 1e-8.

**Quiz answers.**
Q1. Each nonzero is used once (no reuse): ~12 bytes moved per 2 flops in FP64 (AI <= 1/6).
Q2. So consecutive threads (consecutive rows) read consecutive addresses at each slot - coalescing.
Q3. HYB (ELL for the bulk, COO for the long row), or merge-based/CSR-vector with the long row handled by a warp/blocks; also COO with segmented reduction.
Q4. Rank-nb GEMM update reuses each A22 element for 2*nb flops per read/write instead of 2 flops; AI ~ nb/8 vs 1/8.
Q5. Householder QR (4/3 n^3) > LU (2/3 n^3) > Cholesky (1/3 n^3).
Q6. "Stack two R factors and QR again" (R factors combine in a tree).
Q7. Two global reductions per iteration (grid-wide syncs / host round trips) and kernel-launch latency vs tiny kernels; also memory-bound steps with little work.
Q8. Warp lanes (different matrices) read consecutive addresses for the same element (i,j): coalesced.
Q9. The residual b - A x; otherwise the correction is computed for a rounded residual and refinement stalls at low-precision accuracy.
Q10. When kappa(A)*u_low >= ~1 (low-precision LU is garbage), or overflow/underflow in FP16 without scaling.
