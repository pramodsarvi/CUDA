# Cheatsheet - Module 38

(CUDA code uncompiled by the author; Python reference was run.)

## SpMV (FP64+int32: 12 B/nnz for 2 flops, AI <= 1/6)
| Format | Layout | Thread map | Good | Bad |
|--------|--------|------------|------|-----|
| CSR-scalar | val,col,rowptr | thread/row | simple | uncoalesced, imbalance |
| CSR-vector | same | warp/row + shuffle reduce | long rows coalesced | idle lanes on short rows |
| ELL | K slots/row, column-major `j*n+r` | thread/row | coalesced | padding waste, one long row ruins K |
| COO | row,col,val | thread/nnz + atomics or segmented reduce | balanced | 16 B/nnz, atomics |
| HYB | ELL(K) + COO overflow | 2 kernels | regular + robust | tuning K |
Tiny example: A=[[4,0,1,0],[0,3,0,0],[2,0,5,6],[0,0,0,7]], x=[1,2,3,4] -> y=[7,6,41,28].

## Dense blocked factorisation
* Idea: delay n rank-1 updates, apply nb at once as GEMM: AI 1/8 -> ~nb/8.
* LU step: PANEL -> TRSM (U12, L21) -> GEMM (A22 -= L21 U12). Flops 2/3 n^3, GEMM share ~ 1-3nb/(2n).
* Cholesky: POTRF -> TRSM -> SYRK/GEMM, n^3/3, no pivoting. Tile counts: POTRF T, TRSM T(T-1)/2, SYRK T(T-1)/2, GEMM T(T-1)(T-2)/6; critical path 3T-2.
* QR: Householder; blocked via compact WY (I - V T V^T); tall-skinny -> TSQR tree. Flops 2mn^2 - 2n^3/3.
* Triangular solves are sequential along the matrix dimension (span O(n)); parallel across right-hand sides (TRSM).
* Hide panel latency: look-ahead.

## CG
```
r=b; p=r; rr=r.r
loop: Ap=A p; a=rr/(p.Ap); x+=a p; r-=a Ap; rr'=r.r; p=r+(rr'/rr)p
```
Per iteration: 1 SpMV, 2 dots, 3 vector updates; AI ~0.1; iterations ~ sqrt(kappa).
Sync fixes: device-side scalars, fusion, CUDA Graph, pipelined CG.
Hand trace: A=[[4,1],[1,3]], b=[1,2] -> alpha=0.25, 4/11; x=[1/11,7/11].

## Batched small
Thread/matrix in registers (N<=~8), warp/matrix (N<=32), block/matrix beyond. Interleaved layout
`Aint[(i*N+j)*batch + b]`. All loops unrolled. AI ~ (2/3 N^3)/((N^2+2N)*8).

## Mixed-precision IR
Factor low (2/3 n^3) -> loop {r = b-Ax in FP64; solve LU d=r low; x+=d}. Contraction ~ kappa*u_low; needs
kappa*u_low < 1; scale for FP16; GMRES-IR when it stalls.

## Build lines
```
nvcc -O3 -std=c++14 -arch=sm_70 -o spmv  code/spmv_formats.cu
nvcc -O3 -std=c++14 -arch=sm_70 -o cg    code/cg_gpu.cu
nvcc -O3 -std=c++14 -arch=sm_70 -o lu    code/blocked_lu.cu
nvcc -O3 -std=c++14 -arch=sm_70 -o batched code/batched_small.cu
python3 code/dense_algos_cpu.py
```
