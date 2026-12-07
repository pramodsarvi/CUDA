// common.cuh -- shared helpers for the GEMM ladder (error checks, timing, cuBLAS reference).
// NOT compiled on its own; included by gemm_bench.cu. Verified on GPU (RTX 4070, CUDA 13.0; see results/).
//
// Convention used by EVERY kernel in this module:
//   Row-major matrices.  A is MxK, B is KxN, C is MxN.   C = alpha*A*B + beta*C
//   Element (r,c) of a row-major matrix with row length L lives at  ptr[r*L + c].
#pragma once
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#define CUDA_CHECK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1);} } while (0)
#define CUBLAS_CHECK(x) do { cublasStatus_t s_ = (x); if (s_ != CUBLAS_STATUS_SUCCESS) { \
  fprintf(stderr, "cuBLAS error %d at %s:%d\n", (int)s_, __FILE__, __LINE__); exit(1);} } while (0)

constexpr int CEIL_DIV(int a, int b) { return (a + b - 1) / b; }

// cuBLAS is COLUMN-major. A row-major matrix reinterpreted as column-major is its transpose.
// We want C = A*B (row-major).  Equivalent: C^T = B^T * A^T, and C^T (col-major, N x M) is exactly
// our row-major C bytes. So we call sgemm with the operands SWAPPED: B first, then A, m=N, n=M, k=K.
inline void cublas_sgemm_rowmajor(cublasHandle_t h, int M, int N, int K, float alpha,
                                  const float* A, const float* B, float beta, float* C) {
  CUBLAS_CHECK(cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, B, N, A, K, &beta, C, N));
}

// Time a callable with CUDA events: 2 warm-up runs, then `iters` runs; returns mean milliseconds.
template <typename F>
float time_ms(F&& launch, int iters = 10) {
  cudaEvent_t s, e; CUDA_CHECK(cudaEventCreate(&s)); CUDA_CHECK(cudaEventCreate(&e));
  launch(); launch(); CUDA_CHECK(cudaDeviceSynchronize());  // warm-up (clocks, caches, lazy init)
  CUDA_CHECK(cudaEventRecord(s));
  for (int i = 0; i < iters; ++i) launch();
  CUDA_CHECK(cudaEventRecord(e)); CUDA_CHECK(cudaEventSynchronize(e));
  float ms; CUDA_CHECK(cudaEventElapsedTime(&ms, s, e));
  CUDA_CHECK(cudaEventDestroy(s)); CUDA_CHECK(cudaEventDestroy(e));
  return ms / iters;
}

// Relative max error: max|x-y| / max|y|. FP32 sums of different orders differ by ~1e-5..1e-4 for K=4096.
inline double rel_max_err(const std::vector<float>& x, const std::vector<float>& ref) {
  double md = 0, mr = 0;
  for (size_t i = 0; i < x.size(); ++i) { md = fmax(md, fabs((double)x[i] - ref[i])); mr = fmax(mr, fabs((double)ref[i])); }
  return md / (mr > 0 ? mr : 1);
}
