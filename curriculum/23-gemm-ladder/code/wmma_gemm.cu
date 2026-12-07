// wmma_gemm.cu -- a first TENSOR-CORE GEMM using the WMMA API. verified on GPU (RTX 4070, CUDA 13.0). Needs sm_70+.
// Build : nvcc -O3 -std=c++17 -arch=sm_80 wmma_gemm.cu -o wmma_gemm
// Run   : ./wmma_gemm
// One warp computes one 16x16 tile of C by marching along K in steps of 16, each step a single
// warp-wide matrix-multiply-accumulate (mma_sync) on 16x16x16 FP16 fragments with FP32 accumulation.
// This kernel is deliberately UNOPTIMISED (no shared memory, no multi-warp tiles): it shows the API
// and the idea; the optimisation ladder you just climbed applies again on top (smem tiles, double
// buffering, warp tiling). Matrices row-major; M,N,K multiples of 16.
#include <mma.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cmath>
using namespace nvcuda;

__global__ void wmma_naive(const half* A, const half* B, float* C, int M, int N, int K) {
  // Each block = 1 warp (32 threads); grid.x = N/16 tiles, grid.y = M/16 tiles.
  int tileCol = blockIdx.x, tileRow = blockIdx.y;
  wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
  wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> c;
  wmma::fill_fragment(c, 0.f);
  for (int k = 0; k < K; k += 16) {
    wmma::load_matrix_sync(a, A + tileRow * 16 * K + k, K);        // ldm = row stride in elements
    wmma::load_matrix_sync(b, B + k * N + tileCol * 16, N);
    wmma::mma_sync(c, a, b, c);                                    // c += a*b on Tensor Cores
  }
  wmma::store_matrix_sync(C + tileRow * 16 * N + tileCol * 16, c, N, wmma::mem_row_major);
}

int main() {
  const int M = 256, N = 256, K = 256;
  std::vector<half> hA(M * K), hB(K * N); std::vector<float> fA(M * K), fB(K * N), ref(M * N, 0.f), out(M * N);
  for (int i = 0; i < M * K; ++i) { fA[i] = (rand() % 7 - 3) * 0.25f; hA[i] = __float2half(fA[i]); }
  for (int i = 0; i < K * N; ++i) { fB[i] = (rand() % 7 - 3) * 0.25f; hB[i] = __float2half(fB[i]); }
  for (int m = 0; m < M; ++m) for (int k = 0; k < K; ++k) for (int n = 0; n < N; ++n) ref[m * N + n] += fA[m * K + k] * fB[k * N + n];
  half *dA, *dB; float* dC;
  cudaMalloc(&dA, M * K * 2); cudaMalloc(&dB, K * N * 2); cudaMalloc(&dC, M * N * 4);
  cudaMemcpy(dA, hA.data(), M * K * 2, cudaMemcpyHostToDevice); cudaMemcpy(dB, hB.data(), K * N * 2, cudaMemcpyHostToDevice);
  wmma_naive<<<dim3(N / 16, M / 16), 32>>>(dA, dB, dC, M, N, K);
  cudaMemcpy(out.data(), dC, M * N * 4, cudaMemcpyDeviceToHost);
  double md = 0; for (int i = 0; i < M * N; ++i) md = fmax(md, fabs(out[i] - ref[i]));
  // Inputs are multiples of 0.25 (exact in FP16) so results should match almost exactly.
  printf("max abs diff vs CPU = %g (expect ~0)\n", md);
}
