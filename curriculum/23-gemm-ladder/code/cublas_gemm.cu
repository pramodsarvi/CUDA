// cublas_gemm.cu -- the library baseline: cublasSgemm (FP32), cublasGemmEx with TF32 and FP16. verified on GPU (RTX 4070, CUDA 13.0).
// Build : nvcc -O3 -std=c++17 -arch=sm_80 cublas_gemm.cu -o cublas_gemm -lcublas
// Run   : ./cublas_gemm [size=4096]
// Expected behaviour (reasoning): FP32 path = CUDA cores (FMA units); TF32 / FP16 paths use Tensor
// Cores on sm_80+ and should be several times faster than FP32 for large sizes (ratio depends on the
// GPU; look up your card's peak table). TF32 loses mantissa bits (10-bit mantissa inputs) so error vs
// FP32 is ~1e-3 relative, FP16 inputs similar or a bit worse. Verify enum names against your cuBLAS docs.
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#define CK(x) do { cudaError_t err_=(x); if(err_){printf("CUDA %s line %d\n",cudaGetErrorString(err_),__LINE__);exit(1);} } while(0)
#define BK(x) do { cublasStatus_t s=(x); if(s){printf("cuBLAS %d line %d\n",(int)s,__LINE__);exit(1);} } while(0)

__global__ void f2h(const float* in, __half* out, size_t n) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; if (i < n) out[i] = __float2half(in[i]);
}
template <typename F> float ms_of(F&& f, int it = 10) {
  cudaEvent_t s, e; cudaEventCreate(&s); cudaEventCreate(&e);
  f(); f(); CK(cudaDeviceSynchronize());
  cudaEventRecord(s); for (int i = 0; i < it; ++i) f(); cudaEventRecord(e); cudaEventSynchronize(e);
  float ms; cudaEventElapsedTime(&ms, s, e); return ms / it;
}
int main(int argc, char** argv) {
  int S = argc > 1 ? atoi(argv[1]) : 4096; size_t n = (size_t)S * S;
  std::vector<float> h(n); for (auto& x : h) x = rand() / (float)RAND_MAX - 0.5f;
  float *A, *B, *C; __half *Ah, *Bh, *Ch;
  CK(cudaMalloc(&A, n*4)); CK(cudaMalloc(&B, n*4)); CK(cudaMalloc(&C, n*4));
  CK(cudaMalloc(&Ah, n*2)); CK(cudaMalloc(&Bh, n*2)); CK(cudaMalloc(&Ch, n*2));
  CK(cudaMemcpy(A, h.data(), n*4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(B, h.data(), n*4, cudaMemcpyHostToDevice));
  f2h<<<(n + 255) / 256, 256>>>(A, Ah, n); f2h<<<(n + 255) / 256, 256>>>(B, Bh, n);
  cublasHandle_t hd; BK(cublasCreate(&hd));
  const float a = 1.f, b = 0.f; const double fl = 2.0 * S * S * (double)S;
  // Square matrices, so the row-major swap trick needs no dimension juggling here (we only time).
  float t32 = ms_of([&] { BK(cublasSgemm(hd, CUBLAS_OP_N, CUBLAS_OP_N, S, S, S, &a, B, S, A, S, &b, C, S)); });
  float ttf = ms_of([&] { BK(cublasGemmEx(hd, CUBLAS_OP_N, CUBLAS_OP_N, S, S, S, &a, B, CUDA_R_32F, S, A, CUDA_R_32F, S,
                                          &b, C, CUDA_R_32F, S, CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT)); });
  float thf = ms_of([&] { BK(cublasGemmEx(hd, CUBLAS_OP_N, CUBLAS_OP_N, S, S, S, &a, Bh, CUDA_R_16F, S, Ah, CUDA_R_16F, S,
                                          &b, Ch, CUDA_R_16F, S, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT)); });
  printf("size %d^3\n FP32 sgemm      : %8.3f ms  %9.1f GFLOP/s\n TF32 (GemmEx)   : %8.3f ms  %9.1f GFLOP/s\n FP16 (GemmEx)   : %8.3f ms  %9.1f GFLOP/s\n",
         S, t32, fl / (t32 * 1e6), ttf, fl / (ttf * 1e6), thf, fl / (thf * 1e6));
  return 0;
}
