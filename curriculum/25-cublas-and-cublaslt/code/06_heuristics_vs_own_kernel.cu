// 06_heuristics_vs_own_kernel.cu -- benchmark: your tiled SGEMM (like example 005) vs cuBLAS vs
// every cuBLASLt heuristic candidate, and vary workspace size.
// Build: nvcc -O2 -std=c++17 06_heuristics_vs_own_kernel.cu -o 06 -lcublasLt -lcublas
// Run:   ./06 [size]      (default 2048)
// STATUS: verified on GPU (RTX 4070, CUDA 13.0). Expected ordering (typical, not guaranteed): own tiled kernel is a small
// fraction of cuBLAS (often well under 50% on modern GPUs); cuBLAS FP32 ~= best Lt candidate;
// Lt candidates differ by a few to tens of percent; tiny workspace may remove the best candidate.
#include "common.h"
#include <cublasLt.h>
#include <cstring>
#define LT_CHECK(x) do { cublasStatus_t s_=(x); if (s_!=CUBLAS_STATUS_SUCCESS){ \
  fprintf(stderr,"cublasLt error %d at %s:%d\n",(int)s_,__FILE__,__LINE__); exit(1);} } while(0)

#define TILE 32
// Row-major C = A*B, shared-memory tiled (the classic from example 005). Needs n % TILE == 0.
__global__ void my_sgemm(const float* A, const float* B, float* C, int n) {
  __shared__ float As[TILE][TILE], Bs[TILE][TILE];
  int r = blockIdx.y*TILE + threadIdx.y, c = blockIdx.x*TILE + threadIdx.x; float acc = 0;
  for (int t = 0; t < n; t += TILE) {
    As[threadIdx.y][threadIdx.x] = A[r*n + t + threadIdx.x];
    Bs[threadIdx.y][threadIdx.x] = B[(t + threadIdx.y)*n + c];
    __syncthreads();
    #pragma unroll
    for (int k = 0; k < TILE; ++k) acc += As[threadIdx.y][k] * Bs[k][threadIdx.x];
    __syncthreads();
  }
  C[r*n + c] = acc;
}
__global__ void fillf(float* p, size_t n, unsigned seed) { size_t i = blockIdx.x*(size_t)blockDim.x + threadIdx.x;
  if (i<n) p[i] = (((i+seed)*2654435761u>>8)%1000/1000.f - 0.5f); }

int main(int argc, char** argv) {
  int n = argc > 1 ? atoi(argv[1]) : 2048; n = (n / TILE) * TILE;
  size_t N2 = (size_t)n*n; float *A, *B, *C, *C2;
  CUDA_CHECK(cudaMalloc(&A, N2*4)); CUDA_CHECK(cudaMalloc(&B, N2*4)); CUDA_CHECK(cudaMalloc(&C, N2*4)); CUDA_CHECK(cudaMalloc(&C2, N2*4));
  fillf<<<(N2+255)/256,256>>>(A, N2, 1); fillf<<<(N2+255)/256,256>>>(B, N2, 7);

  // 1) your kernel
  dim3 blk(TILE, TILE), grd(n/TILE, n/TILE);
  float t_own = time_ms([&]{ my_sgemm<<<grd, blk>>>(A, B, C, n); });
  printf("own tiled SGEMM       : %8.3f ms  %7.1f TFLOP/s\n", t_own, tflops(n,n,n,t_own));

  // 2) cuBLAS Sgemm (row-major via swapped operands, lesson 2)
  cublasHandle_t h; CUBLAS_CHECK(cublasCreate(&h)); const float a = 1.f, b = 0.f;
  float t_cb = time_ms([&]{ cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &a, B, n, A, n, &b, C2, n); });
  printf("cublasSgemm           : %8.3f ms  %7.1f TFLOP/s  (%.1fx faster than own)\n", t_cb, tflops(n,n,n,t_cb), t_own/t_cb);
  { std::vector<float> x(N2), y(N2); cudaMemcpy(x.data(), C, N2*4, cudaMemcpyDeviceToHost); cudaMemcpy(y.data(), C2, N2*4, cudaMemcpyDeviceToHost);
    float e = 0; for (size_t i=0;i<N2;++i) e = fmaxf(e, fabsf(x[i]-y[i])); printf("max abs diff own vs cuBLAS: %g (FP32 summation order differs)\n", e); }

  // 3) cuBLASLt: enumerate heuristic candidates at several workspace limits.
  cublasLtHandle_t lt; LT_CHECK(cublasLtCreate(&lt));
  cublasLtMatmulDesc_t op; LT_CHECK(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
  cublasLtMatrixLayout_t L; LT_CHECK(cublasLtMatrixLayoutCreate(&L, CUDA_R_32F, n, n, n));
  size_t limits[] = {0, 1ull<<20, 32ull<<20, 256ull<<20};
  void* ws; CUDA_CHECK(cudaMalloc(&ws, limits[3]));
  for (size_t lim : limits) {
    cublasLtMatmulPreference_t pref; LT_CHECK(cublasLtMatmulPreferenceCreate(&pref));
    LT_CHECK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &lim, sizeof(lim)));
    cublasLtMatmulHeuristicResult_t res[8]; int found = 0;
    LT_CHECK(cublasLtMatmulAlgoGetHeuristic(lt, op, L, L, L, L, pref, 8, res, &found));
    printf("\nworkspace limit %zu MiB -> %d candidates\n", lim >> 20, found);
    for (int i = 0; i < found; ++i) {
      float ms = time_ms([&]{ cublasLtMatmul(lt, op, &a, B, L, A, L, &b, C2, L, C2, L, &res[i].algo, ws, lim, 0); });
      printf("  cand %d: needs %8zu B ws, waves %.2f : %8.3f ms %7.1f TFLOP/s\n", i, res[i].workspaceSize, res[i].wavesCount, ms, tflops(n,n,n,ms));
    }
    cublasLtMatmulPreferenceDestroy(pref);
  }
  printf("\nLesson: the heuristic ranks candidates, but its #1 is not always fastest -> autotune the top few.\n");
  return 0;
}
