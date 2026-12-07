// 01_sgemm_colmajor.cu -- cuBLAS handle + the column-major trap, with a hand-written reference.
// Build: nvcc -O2 -std=c++17 01_sgemm_colmajor.cu -o 01 -lcublas
// Run:   ./01
// Verified on GPU (RTX 4070, CUDA 13.0; see results/). Expected: prints "max abs err" ~1e-4 or smaller
// for BOTH the row-major trick and the explicit column-major call, then a TFLOP/s line.
#include "common.h"

int main() {
  const int M = 3, N = 4, K = 5;              // small so we can reason by hand
  // Row-major host matrices (the way C arrays naturally are): A is MxK, B is KxN, C is MxN.
  std::vector<float> A(M*K), B(K*N), C(M*N), ref(M*N, 0.f);
  for (int i = 0; i < M*K; ++i) A[i] = (i % 7) - 3;
  for (int i = 0; i < K*N; ++i) B[i] = (i % 5) - 2;
  for (int i = 0; i < M; ++i) for (int j = 0; j < N; ++j) for (int k = 0; k < K; ++k)
    ref[i*N + j] += A[i*K + k] * B[k*N + j];   // plain row-major CPU reference

  float *dA, *dB, *dC;
  CUDA_CHECK(cudaMalloc(&dA, M*K*4)); CUDA_CHECK(cudaMalloc(&dB, K*N*4)); CUDA_CHECK(cudaMalloc(&dC, M*N*4));
  CUDA_CHECK(cudaMemcpy(dA, A.data(), M*K*4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dB, B.data(), K*N*4, cudaMemcpyHostToDevice));

  cublasHandle_t h; CUBLAS_CHECK(cublasCreate(&h));   // handle = context: stream, math mode, workspace
  const float alpha = 1.f, beta = 0.f;                // host pointers (default pointer mode)

  // ---- The trick ----------------------------------------------------------------
  // cuBLAS assumes COLUMN-major. A row-major MxK buffer, read as column-major, IS A^T (KxM, ld=K).
  // We want C = A*B (row-major MxN). Read as column-major that buffer is C^T (NxM, ld=N).
  // Identity: C^T = B^T * A^T. So pass B first, A second, swap M and N:
  //   cublasSgemm(h, N, N, /*m=*/N, /*n=*/M, /*k=*/K, B, ldb=N, A, lda=K, C, ldc=N)
  CUBLAS_CHECK(cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K,
                           &alpha, dB, N, dA, K, &beta, dC, N));
  CUDA_CHECK(cudaMemcpy(C.data(), dC, M*N*4, cudaMemcpyDeviceToHost));
  float err = 0; for (int i = 0; i < M*N; ++i) err = fmaxf(err, fabsf(C[i] - ref[i]));
  printf("row-major trick   max abs err = %g\n", err);

  // ---- Alternative: say it with transposes --------------------------------------
  // Treat dA as column-major (K x M, ld=K) and ask for op=T to get the MxK matrix back.
  // This yields C in COLUMN-major (MxN, ldc=M), so compare with ref[j*... ] accordingly.
  CUDA_CHECK(cudaMemset(dC, 0, M*N*4));
  // column-major: A_cm = (K x M) buffer = A^T ; B_cm = (N x K) buffer = B^T.
  // C_cm(MxN) = op(A_cm)=A_cm^T (MxK) * op(B_cm)=B_cm^T (KxN)
  CUBLAS_CHECK(cublasSgemm(h, CUBLAS_OP_T, CUBLAS_OP_T, M, N, K,
                           &alpha, dA, K, dB, N, &beta, dC, M));
  CUDA_CHECK(cudaMemcpy(C.data(), dC, M*N*4, cudaMemcpyDeviceToHost));
  err = 0; for (int i = 0; i < M; ++i) for (int j = 0; j < N; ++j)
    err = fmaxf(err, fabsf(C[j*M + i] - ref[i*N + j]));   // C is column-major here
  printf("explicit op=T     max abs err = %g\n", err);

  // ---- Quick timing on a big square problem -------------------------------------
  const int S = 4096; float *a, *b, *c;
  CUDA_CHECK(cudaMalloc(&a, (size_t)S*S*4)); CUDA_CHECK(cudaMalloc(&b, (size_t)S*S*4)); CUDA_CHECK(cudaMalloc(&c, (size_t)S*S*4));
  CUDA_CHECK(cudaMemset(a, 0x3c, (size_t)S*S*4)); CUDA_CHECK(cudaMemset(b, 0x3c, (size_t)S*S*4)); /* nonzero data: all-zero inputs can lower power draw and flatter timings */
  float ms = time_ms([&]{ cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, S, S, S, &alpha, a, S, b, S, &beta, c, S); });
  printf("Sgemm %d^3 FP32: %.3f ms, %.1f TFLOP/s (compare with your example 005 kernel!)\n", S, ms, tflops(S,S,S,ms));

  cublasDestroy(h);
  cudaFree(dA); cudaFree(dB); cudaFree(dC); cudaFree(a); cudaFree(b); cudaFree(c);
  return 0;
}
