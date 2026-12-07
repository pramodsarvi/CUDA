// Capstone D - Quantized decode kernel: int4 weight-only GEMV  y = W x
// Build: nvcc -O3 -arch=sm_80 capstone_d_int4_decode_gemv.cu -o int4_gemv
// Run:   ./int4_gemv
// Verified on GPU (RTX 4070, CUDA 13.0; see results/). Expected: PASS (error vs the
// CPU dequantized reference ~1e-4 relative or smaller; the kernel and the
// reference use the SAME quantized weights, so only summation order differs).
// This does NOT measure quantization accuracy loss - see exercise 8.
//
// Why: decode (batch 1) GEMV is memory-bound. Time ~ bytes_of_W / bandwidth.
// fp16 W = 2 B/weight; int4 W = 0.5 B/weight (+ scales) => up to ~3.5-4x fewer
// bytes (upper bound; real speedup depends on kernel quality).
//
// Format: W[N][K], symmetric int4 in [-8,7], two weights per byte (low nibble
// = even k). One fp32 scale per (row, group of G=128 along K). Real systems
// store fp16 scales and use zero-points; kept simple here.
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <cstdint>
#include <cuda_runtime.h>

constexpr int G = 128;

// One warp per output row. Lane reads 4 bytes (= 8 weights) per iteration:
// a warp covers 256 weights per step, so K must be a multiple of 256.
__global__ void gemv_int4(const uint8_t* Wq, const float* scales, const float* x,
                          float* y, int N, int K) {
  int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  int lane = threadIdx.x % 32;
  if (row >= N) return;
  const uint32_t* wrow = reinterpret_cast<const uint32_t*>(Wq + (size_t)row * (K / 2));
  float acc = 0.f;
  for (int i = lane; i < K / 8; i += 32) {       // i-th group of 8 weights
    uint32_t packed = wrow[i];                   // coalesced 128 B per warp
    int k0 = i * 8;
    float s = scales[(size_t)row * (K / G) + k0 / G];  // 8 weights never straddle a group
    float partial = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      int nib = (packed >> (4 * j)) & 0xF;
      int w = nib >= 8 ? nib - 16 : nib;         // sign-extend 4-bit
      partial += (float)w * x[k0 + j];
    }
    acc += s * partial;                          // dequantize AFTER the dot (1 mul / 8 MACs)
  }
  for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
  if (lane == 0) y[row] = acc;
}

int main() {
  const int N = 4096, K = 4096;
  std::vector<float> Wf((size_t)N * K), x(K), scales((size_t)N * (K / G)), yref(N), y(N);
  std::vector<uint8_t> Wq((size_t)N * K / 2);
  std::vector<int8_t> qv((size_t)N * K);
  for (auto& v : Wf) v = (rand() / (float)RAND_MAX - 0.5f) * 0.1f;
  for (auto& v : x)  v = rand() / (float)RAND_MAX - 0.5f;
  // Quantize on host: scale = max|w| / 7 per group, round to nearest.
  for (int n = 0; n < N; ++n)
    for (int g = 0; g < K / G; ++g) {
      float mx = 0; for (int i = 0; i < G; ++i) mx = fmaxf(mx, fabsf(Wf[(size_t)n*K + g*G + i]));
      float s = mx > 0 ? mx / 7.f : 1.f; scales[(size_t)n*(K/G) + g] = s;
      for (int i = 0; i < G; ++i) {
        int q = (int)lrintf(Wf[(size_t)n*K + g*G + i] / s);
        qv[(size_t)n*K + g*G + i] = (int8_t)fmaxf(-8.f, fminf(7.f, (float)q));
      }
    }
  for (size_t i = 0; i < (size_t)N * K / 2; ++i)
    Wq[i] = (uint8_t)((qv[2*i] & 0xF) | ((qv[2*i+1] & 0xF) << 4));
  for (int n = 0; n < N; ++n) {                  // reference with dequantized weights
    double a = 0;
    for (int k = 0; k < K; ++k) a += (double)qv[(size_t)n*K + k] * scales[(size_t)n*(K/G) + k/G] * x[k];
    yref[n] = (float)a;
  }
  uint8_t* dW; float *dS, *dx, *dy;
  cudaMalloc(&dW, Wq.size()); cudaMalloc(&dS, scales.size()*4);
  cudaMalloc(&dx, K*4); cudaMalloc(&dy, N*4);
  cudaMemcpy(dW, Wq.data(), Wq.size(), cudaMemcpyHostToDevice);
  cudaMemcpy(dS, scales.data(), scales.size()*4, cudaMemcpyHostToDevice);
  cudaMemcpy(dx, x.data(), K*4, cudaMemcpyHostToDevice);
  int warps = 8;  // 256 threads per block
  gemv_int4<<<(N + warps - 1) / warps, warps * 32>>>(dW, dS, dx, dy, N, K);
  cudaError_t e = cudaDeviceSynchronize();
  if (e != cudaSuccess) { printf("CUDA error: %s\n", cudaGetErrorString(e)); return 1; }
  cudaMemcpy(y.data(), dy, N*4, cudaMemcpyDeviceToHost);
  double maxrel = 0;
  for (int n = 0; n < N; ++n) maxrel = fmax(maxrel, fabs(y[n]-yref[n]) / (fabs(yref[n]) + 1e-3));
  printf("max rel err = %.3e  %s\n", maxrel, maxrel < 1e-3 ? "PASS" : "FAIL");
  // Bytes moved: N*K/2 (weights) + scales + x. Time it with cudaEvent and
  // compute achieved GB/s vs your GPU's peak (exercise 8).
  return 0;
}
