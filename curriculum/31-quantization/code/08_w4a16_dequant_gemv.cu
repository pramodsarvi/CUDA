// 08_w4a16_dequant_gemv.cu -- weight-only INT4 (group-wise) x FP32/FP16-activation GEMV.
//
// Build: nvcc -O3 -arch=sm_80 -o w4_gemv 08_w4a16_dequant_gemv.cu    (any sm_60+ arch works)
// Run:   ./w4_gemv
// Verified on GPU (RTX 4070, CUDA 13.0; see results/). Expected: "max abs err" at float-rounding level
// (about 1e-4 or smaller relative to outputs of magnitude ~1-10), since the CPU reference
// uses the same dequantized values.
//
// This is the decode-time pattern (batch = 1): y[n] = sum_k x[k] * (q[n,k] - 8) * scale[n, k/G]
// Weights are packed two 4-bit values per byte (low nibble = even k, high nibble = odd k),
// stored unsigned with zero-point 8. The kernel is memory-bound: it reads 0.5 byte per weight
// instead of 2, so the ideal speedup over FP16 weights is ~4x on the weight traffic.
// One warp computes one output row; lanes stride over K and reduce with __shfl_down_sync.
// Real kernels (Marlin, AWQ kernels, CUTLASS mixed-input) add vectorised loads, tensor-core
// MMA and pipelined dequant; this file shows only the core idea.
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <cstdint>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t err_ = (x); if (err_ != cudaSuccess) { \
  printf("CUDA error %s at %d\n", cudaGetErrorString(err_), __LINE__); exit(1);} } while (0)

constexpr int G = 64;  // group size along K

__global__ void w4_gemv(const uint8_t* Wp, const float* scale, const float* x, float* y,
                        int N, int K) {
  int n = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;  // one warp per row
  int lane = threadIdx.x % 32;
  if (n >= N) return;
  const uint8_t* row = Wp + (size_t)n * (K / 2);
  float acc = 0.f;
  for (int kp = lane; kp < K / 2; kp += 32) {      // kp indexes bytes (pairs of weights)
    uint8_t b = row[kp];
    int k0 = 2 * kp;
    float s = scale[(size_t)n * (K / G) + k0 / G]; // both nibbles share a group since G is even
    float w0 = ((int)(b & 0xF) - 8) * s;
    float w1 = ((int)(b >> 4) - 8) * s;
    acc += w0 * x[k0] + w1 * x[k0 + 1];
  }
  for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffff, acc, off);
  if (lane == 0) y[n] = acc;
}

int main() {
  const int N = 512, K = 1024;
  std::vector<uint8_t> Wp((size_t)N * K / 2);
  std::vector<float> scale((size_t)N * K / G), x(K), y(N), ref(N, 0.f);
  srand(2);
  for (auto& v : Wp) v = (uint8_t)(rand() & 0xFF);
  for (auto& v : scale) v = 0.005f + 0.001f * (rand() % 10);
  for (auto& v : x) v = (rand() % 2001 - 1000) / 1000.f;
  for (int n = 0; n < N; ++n) {
    double a = 0;
    for (int k = 0; k < K; ++k) {
      uint8_t b = Wp[(size_t)n * K / 2 + k / 2];
      int q = (k % 2 == 0) ? (b & 0xF) : (b >> 4);
      a += (double)x[k] * (q - 8) * scale[(size_t)n * (K / G) + k / G];
    }
    ref[n] = (float)a;
  }
  uint8_t* dW; float *ds, *dx, *dy;
  CK(cudaMalloc(&dW, Wp.size())); CK(cudaMalloc(&ds, scale.size() * 4));
  CK(cudaMalloc(&dx, K * 4)); CK(cudaMalloc(&dy, N * 4));
  CK(cudaMemcpy(dW, Wp.data(), Wp.size(), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(ds, scale.data(), scale.size() * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dx, x.data(), K * 4, cudaMemcpyHostToDevice));
  int warps_per_block = 8;
  w4_gemv<<<(N + warps_per_block - 1) / warps_per_block, warps_per_block * 32>>>(dW, ds, dx, dy, N, K);
  CK(cudaGetLastError());
  CK(cudaMemcpy(y.data(), dy, N * 4, cudaMemcpyDeviceToHost));
  float maxerr = 0;
  for (int n = 0; n < N; ++n) maxerr = fmaxf(maxerr, fabsf(y[n] - ref[n]));
  printf("max abs err = %g\n", maxerr);
  cudaFree(dW); cudaFree(ds); cudaFree(dx); cudaFree(dy);
  return 0;
}
