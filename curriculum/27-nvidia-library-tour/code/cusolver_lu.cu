// cusolver_lu.cu  --  solve A x = b with LU factorization (cuSOLVER dense API).
// Verified on GPU (RTX 4070, CUDA 13.0; see results/).
//
// Build:  nvcc -O2 cusolver_lu.cu -o cusolver_lu -lcusolver -lcublas
// Run:    ./cusolver_lu
//
// IMPORTANT: cuSOLVER/cuBLAS are COLUMN-MAJOR (Fortran order). Element (i,j) lives at A[i + j*lda].
// A = [ 2 1 0 ]   b = [ 3 ]     Solution x = [1, 1, 1]   (2+1=3, 1+3+1=5, 1+4=5)
//     [ 1 3 1 ]       [ 5 ]
//     [ 0 1 4 ]       [ 5 ]

#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <cusolverDn.h>
#include <cublas_v2.h>   // for CUBLAS_OP_N

int main() {
  const int n = 3, lda = 3, ldb = 3, nrhs = 1;
  // column-major storage of A: columns are (2,1,0), (1,3,1), (0,1,4)
  float hA[9] = {2, 1, 0,   1, 3, 1,   0, 1, 4};
  float hB[3] = {3, 5, 5};

  float *dA, *dB, *dWork; int *dIpiv, *dInfo;
  cudaMalloc(&dA, sizeof(hA)); cudaMalloc(&dB, sizeof(hB));
  cudaMalloc(&dIpiv, n * sizeof(int)); cudaMalloc(&dInfo, sizeof(int));
  cudaMemcpy(dA, hA, sizeof(hA), cudaMemcpyHostToDevice);
  cudaMemcpy(dB, hB, sizeof(hB), cudaMemcpyHostToDevice);

  cusolverDnHandle_t h; cusolverDnCreate(&h);
  int lwork = 0;
  cusolverDnSgetrf_bufferSize(h, n, n, dA, lda, &lwork);   // workspace query
  cudaMalloc(&dWork, lwork * sizeof(float));

  cusolverDnSgetrf(h, n, n, dA, lda, dWork, dIpiv, dInfo);                       // A = P*L*U (in place)
  int info = -1;
  cudaMemcpy(&info, dInfo, sizeof(int), cudaMemcpyDeviceToHost);   // getrf status: 0 = success, >0 = singular
  if (info != 0) { printf("getrf failed, info=%d\n", info); return 1; }
  cusolverDnSgetrs(h, CUBLAS_OP_N, n, nrhs, dA, lda, dIpiv, dB, ldb, dInfo);     // solve; B overwritten by x

  cudaMemcpy(&info, dInfo, sizeof(int), cudaMemcpyDeviceToHost);   // getrs status (0 = success)
  cudaMemcpy(hB, dB, sizeof(hB), cudaMemcpyDeviceToHost);
  printf("info=%d  x = [%.4f %.4f %.4f] (expected [1 1 1])\n", info, hB[0], hB[1], hB[2]);

  cusolverDnDestroy(h);
  cudaFree(dA); cudaFree(dB); cudaFree(dWork); cudaFree(dIpiv); cudaFree(dInfo);
  return 0;
}
