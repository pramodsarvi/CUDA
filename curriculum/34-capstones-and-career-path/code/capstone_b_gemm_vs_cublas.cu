// Capstone B - Your own SGEMM vs cuBLAS: measure "% of cuBLAS"
// Build: nvcc -O3 -arch=sm_80 capstone_b_gemm_vs_cublas.cu -lcublas -o gemm_cmp
//        (replace sm_80 with your GPU's compute capability, e.g. sm_86, sm_89)
// Run:   ./gemm_cmp 2048
// Verified on GPU (RTX 4070, CUDA 13.0; see results/). Expected behaviour: the
// "max abs diff" line is small (~1e-3 or less for fp32 at N=2048 because the
// summation order differs); the % of cuBLAS for this v1 kernel is typically
// well below 100% (illustrative range only: a register-tiled kernel like this
// often lands in the tens of percent; measure on YOUR GPU).
// Requirements: N must be a multiple of 64 (kernel has no edge handling).
//
// Row-major C[M,N] = A[M,K] * B[K,N]. cuBLAS is column-major, so we compute
// C^T = B^T * A^T by swapping operands: cublasSgemm(N,N, n, m, k, B, A, C).
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#define CK(x) do { cudaError_t err_ = (x); if (err_ != cudaSuccess) { \
  printf("CUDA error %s at %s:%d\n", cudaGetErrorString(err_), __FILE__, __LINE__); exit(1);} } while (0)
#define CB(x) do { cublasStatus_t s = (x); if (s != CUBLAS_STATUS_SUCCESS) { \
  printf("cuBLAS error %d at %s:%d\n", (int)s, __FILE__, __LINE__); exit(1);} } while (0)

constexpr int BM = 64, BN = 64, BK = 8;   // block tile; 256 threads, each does 4x4 outputs

// v1: shared-memory tiling + 4x4 register blocking. Your job: climb from here
// (vectorized loads, double buffering, bigger tiles, warp tiles, tensor cores).
__global__ void sgemm_v1(int M, int N, int K, const float* A, const float* B, float* C) {
  __shared__ float As[BK][BM];            // A tile stored transposed: reads are contiguous
  __shared__ float Bs[BK][BN];
  int tid = threadIdx.x;                  // 0..255
  int ty = tid / 16, tx = tid % 16;       // 16x16 thread grid -> 64x64 tile / 4x4
  const float* Ab = A + (size_t)blockIdx.y * BM * K;
  const float* Bb = B + (size_t)blockIdx.x * BN;
  float acc[4][4] = {};
  for (int k0 = 0; k0 < K; k0 += BK) {
    for (int i = 0; i < 2; ++i) {         // 512 elements / 256 threads = 2 each
      int idx = tid + i * 256;
      As[idx % BK][idx / BK] = Ab[(size_t)(idx / BK) * K + k0 + idx % BK];
      Bs[idx / BN][idx % BN] = Bb[(size_t)(k0 + idx / BN) * N + idx % BN];
    }
    __syncthreads();
#pragma unroll
    for (int kk = 0; kk < BK; ++kk) {
      float ra[4], rb[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) { ra[i] = As[kk][ty * 4 + i]; rb[i] = Bs[kk][tx * 4 + i]; }
#pragma unroll
      for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] += ra[i] * rb[j];
    }
    __syncthreads();
  }
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 4; ++j)
      C[(size_t)(blockIdx.y * BM + ty * 4 + i) * N + blockIdx.x * BN + tx * 4 + j] = acc[i][j];
}

template <typename F>
float time_ms(F f, int iters) {
  cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
  f(); f();                                // warm-up
  cudaEventRecord(a);
  for (int i = 0; i < iters; ++i) f();
  cudaEventRecord(b); cudaEventSynchronize(b);
  float ms; cudaEventElapsedTime(&ms, a, b);
  return ms / iters;
}

int main(int argc, char** argv) {
  int N = argc > 1 ? atoi(argv[1]) : 2048;
  if (N % 64) { printf("N must be a multiple of 64\n"); return 1; }
  size_t bytes = (size_t)N * N * sizeof(float);
  std::vector<float> hA(N * (size_t)N), hB(N * (size_t)N);
  for (auto& x : hA) x = (rand() / (float)RAND_MAX) - 0.5f;
  for (auto& x : hB) x = (rand() / (float)RAND_MAX) - 0.5f;
  float *dA, *dB, *dC, *dR;
  CK(cudaMalloc(&dA, bytes)); CK(cudaMalloc(&dB, bytes));
  CK(cudaMalloc(&dC, bytes)); CK(cudaMalloc(&dR, bytes));
  CK(cudaMemcpy(dA, hA.data(), bytes, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dB, hB.data(), bytes, cudaMemcpyHostToDevice));

  cublasHandle_t h; CB(cublasCreate(&h));
  const float one = 1.f, zero = 0.f;
  auto run_cublas = [&] {
    CB(cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &one, dB, N, dA, N, &zero, dR, N));
  };
  dim3 grid(N / BN, N / BM);
  auto run_mine = [&] { sgemm_v1<<<grid, 256>>>(N, N, N, dA, dB, dC); };

  float t_cb = time_ms(run_cublas, 20);
  float t_me = time_ms(run_mine, 20);
  CK(cudaGetLastError());

  std::vector<float> c1(N * (size_t)N), c2(N * (size_t)N);
  CK(cudaMemcpy(c1.data(), dC, bytes, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(c2.data(), dR, bytes, cudaMemcpyDeviceToHost));
  double maxd = 0; for (size_t i = 0; i < c1.size(); ++i) maxd = fmax(maxd, fabs(c1[i] - c2[i]));

  double flops = 2.0 * N * (double)N * N;
  printf("N=%d  max abs diff vs cuBLAS: %.3e\n", N, maxd);
  printf("cuBLAS : %8.3f ms  %8.1f GFLOP/s\n", t_cb, flops / t_cb / 1e6);
  printf("mine   : %8.3f ms  %8.1f GFLOP/s\n", t_me, flops / t_me / 1e6);
  printf("mine is %.1f%% of cuBLAS\n", 100.0 * t_cb / t_me);
  printf("NOTE: cuBLAS may use TF32 tensor cores if the math mode enables it (default Sgemm: fp32);\n"
         "      for a fair fp32 comparison check cublasSetMathMode in the docs.\n");
  cublasDestroy(h);
  return 0;
}
