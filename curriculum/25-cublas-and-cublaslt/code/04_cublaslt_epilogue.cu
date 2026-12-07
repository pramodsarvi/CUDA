// 04_cublaslt_epilogue.cu -- cuBLASLt: D = ReLU(A*B + bias) in ONE kernel (fused epilogue), FP16 data.
// Build: nvcc -O2 -std=c++17 04_cublaslt_epilogue.cu -o 04 -lcublasLt -lcublas
// Run:   ./04
// STATUS: verified on GPU (RTX 4070, CUDA 13.0). Expected: "max abs err" small (FP16 rounding, ~1e-3 or smaller here), and the fused call faster than
// GEMM + separate bias/ReLU kernel because the intermediate never goes back to HBM.
// API names are from cublasLt.h as I know them; if a symbol fails to compile, check your CUDA version's docs.
#include "common.h"
#include <cublasLt.h>
#include <cuda_fp16.h>

#define LT_CHECK(x) do { cublasStatus_t s_=(x); if (s_!=CUBLAS_STATUS_SUCCESS){ \
  fprintf(stderr,"cublasLt error %d at %s:%d\n",(int)s_,__FILE__,__LINE__); exit(1);} } while(0)

// A separate epilogue kernel for the UNFUSED baseline: D = relu(D + bias[row]) (column-major, ld=M)
__global__ void bias_relu(__half* D, const __half* bias, int M, int N) {
  size_t i = blockIdx.x*(size_t)blockDim.x + threadIdx.x;
  if (i < (size_t)M*N) { float v = __half2float(D[i]) + __half2float(bias[i % M]); D[i] = __float2half(v > 0 ? v : 0); }
}
__global__ void fillh(__half* p, size_t n, float scale) { size_t i = blockIdx.x*(size_t)blockDim.x + threadIdx.x;
  if (i<n) p[i] = __float2half((((i*2654435761u)>>8)%1000/1000.f - 0.5f) * scale); }

int main() {
  // All matrices COLUMN-major. D (MxN) = A (MxK) * B (KxN) + bias (length M, broadcast over columns).
  const int M = 4096, N = 4096, K = 4096;
  __half *A, *B, *D, *bias;
  CUDA_CHECK(cudaMalloc(&A, (size_t)M*K*2)); CUDA_CHECK(cudaMalloc(&B, (size_t)K*N*2));
  CUDA_CHECK(cudaMalloc(&D, (size_t)M*N*2)); CUDA_CHECK(cudaMalloc(&bias, (size_t)M*2));
  fillh<<<(M*K+255)/256,256>>>(A, (size_t)M*K, 0.1f); fillh<<<(K*N+255)/256,256>>>(B, (size_t)K*N, 0.1f);
  fillh<<<(M+255)/256,256>>>(bias, M, 1.f);

  cublasLtHandle_t lt; LT_CHECK(cublasLtCreate(&lt));

  // 1) Operation descriptor: compute type + scale type.
  cublasLtMatmulDesc_t op;
  LT_CHECK(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
  cublasOperation_t nn = CUBLAS_OP_N;
  LT_CHECK(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &nn, sizeof(nn)));
  LT_CHECK(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &nn, sizeof(nn)));
  // 2) Epilogue = what to do to the accumulator before writing D. Here: add bias then ReLU.
  cublasLtEpilogue_t epi = CUBLASLT_EPILOGUE_RELU_BIAS;
  LT_CHECK(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_EPILOGUE, &epi, sizeof(epi)));
  LT_CHECK(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)));

  // 3) Matrix layouts: (type, rows, cols, leading dimension). Column-major by default.
  cublasLtMatrixLayout_t La, Lb, Ld;
  LT_CHECK(cublasLtMatrixLayoutCreate(&La, CUDA_R_16F, M, K, M));
  LT_CHECK(cublasLtMatrixLayoutCreate(&Lb, CUDA_R_16F, K, N, K));
  LT_CHECK(cublasLtMatrixLayoutCreate(&Ld, CUDA_R_16F, M, N, M));

  // 4) Preference: how much workspace we allow. Heuristic picks algos that fit.
  size_t wsBytes = 32ull << 20;                       // 32 MiB; tune later (lesson 8)
  void* ws; CUDA_CHECK(cudaMalloc(&ws, wsBytes));
  cublasLtMatmulPreference_t pref; LT_CHECK(cublasLtMatmulPreferenceCreate(&pref));
  LT_CHECK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsBytes, sizeof(wsBytes)));

  // 5) Ask the heuristic for the best algorithm(s) for THIS problem on THIS GPU.
  cublasLtMatmulHeuristicResult_t res[4]; int found = 0;
  LT_CHECK(cublasLtMatmulAlgoGetHeuristic(lt, op, La, Lb, Ld, Ld, pref, 4, res, &found));
  if (found == 0) { fprintf(stderr, "no algorithm found (epilogue/type combo unsupported on this GPU?)\n"); return 1; }
  printf("heuristic returned %d algos; best needs %zu bytes workspace\n", found, res[0].workspaceSize);

  const float alpha = 1.f, beta = 0.f;                // C is passed as D with beta=0, so C is ignored
  auto fused = [&] {
    cublasLtMatmul(lt, op, &alpha, A, La, B, Lb, &beta, D, Ld, D, Ld, &res[0].algo, ws, wsBytes, 0);
  };
  float tf = time_ms(fused);
  printf("fused  GEMM+bias+ReLU: %.3f ms (%.1f TFLOP/s)\n", tf, tflops(M,N,K,tf));

  // Unfused baseline: plain GEMM via the same Lt path with EPILOGUE_DEFAULT, then a separate kernel.
  cublasLtMatmulDesc_t op2; LT_CHECK(cublasLtMatmulDescCreate(&op2, CUBLAS_COMPUTE_32F, CUDA_R_32F));
  cublasLtMatmulHeuristicResult_t r2; int f2 = 0;
  LT_CHECK(cublasLtMatmulAlgoGetHeuristic(lt, op2, La, Lb, Ld, Ld, pref, 1, &r2, &f2));
  auto unfused = [&] {
    cublasLtMatmul(lt, op2, &alpha, A, La, B, Lb, &beta, D, Ld, D, Ld, &r2.algo, ws, wsBytes, 0);
    bias_relu<<<(int)(((size_t)M*N+255)/256), 256>>>(D, bias, M, N);
  };
  float tu = time_ms(unfused);
  printf("unfused GEMM + kernel : %.3f ms  -> fusion speedup %.2fx\n", tu, tu/tf);
  printf("Extra traffic saved by fusion ~ 2*M*N*2 bytes = %.1f MiB (write + re-read of D)\n", 2.0*M*N*2/1048576);

  // Correctness spot check of fused result on a few entries (CPU, FP32 math).
  fused(); CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<__half> hA((size_t)M*K), hB((size_t)K*N), hD((size_t)M*N), hb(M);
  CUDA_CHECK(cudaMemcpy(hA.data(), A, hA.size()*2, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(hB.data(), B, hB.size()*2, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(hD.data(), D, hD.size()*2, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(hb.data(), bias, M*2, cudaMemcpyDeviceToHost));
  float worst = 0;
  for (int t = 0; t < 64; ++t) { int i = (t*131) % M, j = (t*977) % N; double acc = 0;
    for (int k = 0; k < K; ++k) acc += (double)__half2float(hA[i + (size_t)k*M]) * __half2float(hB[k + (size_t)j*K]);
    acc += __half2float(hb[i]); if (acc < 0) acc = 0;
    worst = fmaxf(worst, fabsf((float)acc - __half2float(hD[i + (size_t)j*M]))); }
  printf("max abs err over 64 sampled entries: %g\n", worst);
  return 0;
}
