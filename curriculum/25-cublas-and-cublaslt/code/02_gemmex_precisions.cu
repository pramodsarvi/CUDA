// 02_gemmex_precisions.cu -- cublasGemmEx: same GEMM in FP32, TF32, FP16, BF16 and compare speed/accuracy.
// Build: nvcc -O2 -std=c++17 02_gemmex_precisions.cu -o 02 -lcublas
// Run:   ./02
// STATUS: verified on GPU (RTX 4070, CUDA 13.0). Expected: FP32 slowest; TF32/FP16/BF16 faster on tensor-core GPUs
// (Ampere or newer for TF32/BF16). Mean relative error vs FP32 (illustrative): TF32 ~1e-4..1e-3; FP16/BF16 larger (BF16 largest).
// Only TF32 error is printed; add FP16/BF16 error stats yourself (exercise E4). If your GPU lacks BF16 support the call returns an error status.
#include "common.h"
#include <cuda_fp16.h>
#include <cuda_bf16.h>

// Run one GemmEx config. Types: A/B/C data types; `compute` is the accumulate/compute type.
static float run(cublasHandle_t h, int S, const void* A, cudaDataType ta, const void* B, cudaDataType tb,
                 void* C, cudaDataType tc, cublasComputeType_t compute, const char* name) {
  const float alpha = 1.f, beta = 0.f;       // for CUBLAS_COMPUTE_32F* the scalars are float
  auto f = [&] {
    cublasStatus_t st = cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, S, S, S,
        &alpha, A, ta, S, B, tb, S, &beta, C, tc, S, compute, CUBLAS_GEMM_DEFAULT);
    if (st != CUBLAS_STATUS_SUCCESS) { fprintf(stderr, "%s failed: status %d\n", name, (int)st); exit(1); }
  };
  float ms = time_ms(f);
  printf("%-14s %8.3f ms  %7.1f TFLOP/s\n", name, ms, tflops(S,S,S,ms));
  return ms;
}

__global__ void fill(float* p, size_t n) { size_t i = blockIdx.x*(size_t)blockDim.x + threadIdx.x;
  if (i < n) p[i] = ((i * 2654435761u) % 1000) / 1000.f - 0.5f; }
__global__ void to_half(const float* s, __half* d, size_t n) { size_t i = blockIdx.x*(size_t)blockDim.x + threadIdx.x; if (i<n) d[i] = __float2half(s[i]); }
__global__ void to_bf16(const float* s, __nv_bfloat16* d, size_t n) { size_t i = blockIdx.x*(size_t)blockDim.x + threadIdx.x; if (i<n) d[i] = __float2bfloat16(s[i]); }

int main() {
  const int S = 4096; const size_t n = (size_t)S*S;
  float *a, *b, *c; __half *ah, *bh, *ch; __nv_bfloat16 *ab, *bb, *cb;
  CUDA_CHECK(cudaMalloc(&a, n*4)); CUDA_CHECK(cudaMalloc(&b, n*4)); CUDA_CHECK(cudaMalloc(&c, n*4));
  CUDA_CHECK(cudaMalloc(&ah, n*2)); CUDA_CHECK(cudaMalloc(&bh, n*2)); CUDA_CHECK(cudaMalloc(&ch, n*2));
  CUDA_CHECK(cudaMalloc(&ab, n*2)); CUDA_CHECK(cudaMalloc(&bb, n*2)); CUDA_CHECK(cudaMalloc(&cb, n*2));
  int T = 256, G = (int)((n + T - 1) / T);
  fill<<<G,T>>>(a, n); fill<<<G,T>>>(b, n);
  to_half<<<G,T>>>(a, ah, n); to_half<<<G,T>>>(b, bh, n);
  to_bf16<<<G,T>>>(a, ab, n); to_bf16<<<G,T>>>(b, bb, n);
  CUDA_CHECK(cudaDeviceSynchronize());

  cublasHandle_t h; CUBLAS_CHECK(cublasCreate(&h));
  run(h, S, a,  CUDA_R_32F, b,  CUDA_R_32F, c,  CUDA_R_32F, CUBLAS_COMPUTE_32F,           "FP32");
  std::vector<float> ref(n); CUDA_CHECK(cudaMemcpy(ref.data(), c, n*4, cudaMemcpyDeviceToHost));
  run(h, S, a,  CUDA_R_32F, b,  CUDA_R_32F, c,  CUDA_R_32F, CUBLAS_COMPUTE_32F_FAST_TF32, "TF32 (fast)");
  { std::vector<float> o(n); CUDA_CHECK(cudaMemcpy(o.data(), c, n*4, cudaMemcpyDeviceToHost));
    double num=0, den=0; for (size_t i=0;i<n;++i){ num+=fabs(o[i]-ref[i]); den+=fabs(ref[i]); }
    printf("   TF32 mean rel err vs FP32: %g\n", num/den); }
  // FP16 in, FP16 out, FP32 accumulate: the standard mixed-precision recipe.
  run(h, S, ah, CUDA_R_16F, bh, CUDA_R_16F, ch, CUDA_R_16F, CUBLAS_COMPUTE_32F, "FP16 (acc32)");
  run(h, S, ab, CUDA_R_16BF, bb, CUDA_R_16BF, cb, CUDA_R_16BF, CUBLAS_COMPUTE_32F, "BF16 (acc32)");
  printf("Reminder: TFLOP/s above are measured on YOUR gpu; compare against the datasheet peak to get %% of peak.\n");
  cublasDestroy(h);
  return 0;
}
