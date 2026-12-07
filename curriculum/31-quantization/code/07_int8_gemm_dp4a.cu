// 07_int8_gemm_dp4a.cu -- INT8 GEMM with INT32 accumulation using __dp4a, plus rescale.
//
// Build: nvcc -O3 -arch=sm_75 -o int8_gemm 07_int8_gemm_dp4a.cu   (dp4a needs sm_61+; pick your arch)
// Run:   ./int8_gemm
// Verified on GPU (RTX 4070, CUDA 13.0; see results/). Expected: prints "max abs err" ~ 1e-5 or smaller
// versus a CPU reference that applies the same integer math (they should match exactly in the
// integer accumulator, and agree to float rounding after rescale).
//
// Computes C[M,N] = (A_q[M,K] . B_q[N,K]^T) * sA[m] * sB[n]
//   A_q: INT8 activations, per-row scale sA     (per-token)
//   B_q: INT8 weights stored [N][K], per-row scale sB (per-output-channel)
// __dp4a(a, b, c): treats a and b as 4 packed int8s, returns c + sum(a_i*b_i). One instruction
// = 4 MACs. This is a naive teaching kernel (no shared-mem tiling): real kernels use tensor
// cores via WMMA/MMA or CUTLASS. See README lesson 4.
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <cstdint>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t err_ = (x); if (err_ != cudaSuccess) { \
  printf("CUDA error %s at %d\n", cudaGetErrorString(err_), __LINE__); exit(1);} } while (0)

__global__ void int8_gemm(const int8_t* A, const int8_t* B, const float* sA, const float* sB,
                          float* C, int M, int N, int K) {
  int n = blockIdx.x * blockDim.x + threadIdx.x;
  int m = blockIdx.y * blockDim.y + threadIdx.y;
  if (m >= M || n >= N) return;
  const int* a4 = reinterpret_cast<const int*>(A + (size_t)m * K);  // requires K % 4 == 0 and alignment
  const int* b4 = reinterpret_cast<const int*>(B + (size_t)n * K);
  int acc = 0;
  for (int k = 0; k < K / 4; ++k) acc = __dp4a(a4[k], b4[k], acc);
  C[(size_t)m * N + n] = (float)acc * sA[m] * sB[n];
}

int main() {
  const int M = 64, N = 128, K = 256;
  std::vector<int8_t> A(M * K), B(N * K);
  std::vector<float> sA(M), sB(N), C(M * N), ref(M * N);
  srand(1);
  for (auto& v : A) v = (int8_t)(rand() % 255 - 127);
  for (auto& v : B) v = (int8_t)(rand() % 255 - 127);
  for (auto& v : sA) v = 0.01f + 0.001f * (rand() % 10);
  for (auto& v : sB) v = 0.02f + 0.001f * (rand() % 10);

  for (int m = 0; m < M; ++m) for (int n = 0; n < N; ++n) {
    int acc = 0;
    for (int k = 0; k < K; ++k) acc += (int)A[m * K + k] * (int)B[n * K + k];
    ref[m * N + n] = (float)acc * sA[m] * sB[n];
  }

  int8_t *dA, *dB; float *dsA, *dsB, *dC;
  CK(cudaMalloc(&dA, A.size())); CK(cudaMalloc(&dB, B.size()));
  CK(cudaMalloc(&dsA, M * 4)); CK(cudaMalloc(&dsB, N * 4)); CK(cudaMalloc(&dC, M * N * 4));
  CK(cudaMemcpy(dA, A.data(), A.size(), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dB, B.data(), B.size(), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dsA, sA.data(), M * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dsB, sB.data(), N * 4, cudaMemcpyHostToDevice));

  dim3 blk(16, 16), grd((N + 15) / 16, (M + 15) / 16);
  int8_gemm<<<grd, blk>>>(dA, dB, dsA, dsB, dC, M, N, K);
  CK(cudaGetLastError());
  CK(cudaMemcpy(C.data(), dC, M * N * 4, cudaMemcpyDeviceToHost));

  float maxerr = 0;
  for (int i = 0; i < M * N; ++i) maxerr = fmaxf(maxerr, fabsf(C[i] - ref[i]));
  printf("max abs err = %g\n", maxerr);
  cudaFree(dA); cudaFree(dB); cudaFree(dsA); cudaFree(dsB); cudaFree(dC);
  return 0;
}
