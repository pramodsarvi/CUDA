// decode_gemv_bandwidth.cu
// Build: nvcc -O3 -arch=native -o decode_gemv_bandwidth decode_gemv_bandwidth.cu
//        (-arch=native needs a recent CUDA toolkit; otherwise use e.g. -arch=sm_80 / sm_90.)
// Run:   ./decode_gemv_bandwidth [M] [K]       (defaults M=4096, K=4096; K must be even)
//
// Verified on GPU (RTX 4070, CUDA 13.0; see results/). Expected behaviour (reasoning, not measured):
//   A decode step is dominated by y = W x with W an [M x K] weight matrix and x ONE vector
//   (batch 1). FLOPs = 2*M*K, bytes = 2*M*K (fp16) => arithmetic intensity ~1 FLOP/byte,
//   far below any GPU's ridge point => the kernel is MEMORY-BOUND.
//   So time ~= bytes / bandwidth. We print achieved GB/s for (a) a plain device-to-device
//   copy (a practical bandwidth ceiling) and (b) the GEMV. Expect GEMV to reach a decent
//   fraction of the copy number; a naive kernel may reach noticeably less. Compare, don't trust absolutes.
//
// Also demonstrates BATCHING: with B vectors (GEMM-like), the same weight bytes are reused B
// times. Extending it to B vectors is left as an open exercise (not in exercises.md).
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#define CK(x) do { cudaError_t err_ = (x); if (err_ != cudaSuccess) { \
  fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(err_), __FILE__, __LINE__); exit(1);} } while (0)

// One warp per output row. Each lane strides over the row with __half2 (4-byte) loads.
// FP32 accumulation, then warp-shuffle reduction.
__global__ void gemv_fp16(const __half2* __restrict__ W, const __half2* __restrict__ x,
                          float* __restrict__ y, int M, int K2 /* K/2 */) {
  int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  int lane = threadIdx.x & 31;
  if (warp >= M) return;
  const __half2* row = W + (size_t)warp * K2;
  float acc = 0.f;
  for (int i = lane; i < K2; i += 32) {
    float2 w = __half22float2(row[i]);
    float2 v = __half22float2(x[i]);
    acc += w.x * v.x + w.y * v.y;
  }
  for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
  if (lane == 0) y[warp] = acc;
}

static float time_ms(cudaEvent_t a, cudaEvent_t b) { float ms; CK(cudaEventElapsedTime(&ms, a, b)); return ms; }

int main(int argc, char** argv) {
  int M = argc > 1 ? atoi(argv[1]) : 4096;
  int K = argc > 2 ? atoi(argv[2]) : 4096;
  if (K % 2) { fprintf(stderr, "K must be even\n"); return 1; }
  size_t wbytes = (size_t)M * K * sizeof(__half);

  std::vector<__half> hW((size_t)M * K), hx(K);
  for (size_t i = 0; i < hW.size(); ++i) hW[i] = __float2half(((int)((i * 7) % 13) - 6) * 0.01f);  // cast: size_t minus 6 would wrap unsigned
  for (int i = 0; i < K; ++i) hx[i] = __float2half(((i * 3) % 5 - 2) * 0.1f);

  __half *dW, *dx, *dcopy; float* dy;
  CK(cudaMalloc(&dW, wbytes)); CK(cudaMalloc(&dcopy, wbytes));
  CK(cudaMalloc(&dx, K * sizeof(__half))); CK(cudaMalloc(&dy, M * sizeof(float)));
  CK(cudaMemcpy(dW, hW.data(), wbytes, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dx, hx.data(), K * sizeof(__half), cudaMemcpyHostToDevice));

  cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
  const int iters = 50;

  // (a) copy: reads wbytes + writes wbytes => 2*wbytes traffic
  for (int i = 0; i < 5; ++i) CK(cudaMemcpy(dcopy, dW, wbytes, cudaMemcpyDeviceToDevice));
  CK(cudaEventRecord(e0));
  for (int i = 0; i < iters; ++i) CK(cudaMemcpyAsync(dcopy, dW, wbytes, cudaMemcpyDeviceToDevice));
  CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
  double copy_ms = time_ms(e0, e1) / iters;
  printf("D2D copy  : %8.3f ms  -> %7.1f GB/s (read+write traffic)\n", copy_ms, 2.0 * wbytes / (copy_ms * 1e6));

  // (b) GEMV: reads wbytes (x is tiny and cached)
  int threads = 256, warps_per_block = threads / 32;
  int blocks = (M + warps_per_block - 1) / warps_per_block;
  for (int i = 0; i < 5; ++i)
    gemv_fp16<<<blocks, threads>>>((const __half2*)dW, (const __half2*)dx, dy, M, K / 2);
  CK(cudaGetLastError());
  CK(cudaEventRecord(e0));
  for (int i = 0; i < iters; ++i)
    gemv_fp16<<<blocks, threads>>>((const __half2*)dW, (const __half2*)dx, dy, M, K / 2);
  CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1)); CK(cudaGetLastError());
  double ms = time_ms(e0, e1) / iters;
  printf("GEMV fp16 : %8.3f ms  -> %7.1f GB/s (weight read traffic), %.2f GFLOP/s\n",
         ms, wbytes / (ms * 1e6), 2.0 * M * K / (ms * 1e6));

  // correctness spot-check against a CPU fp32 reference on a few rows
  std::vector<float> hy(M); CK(cudaMemcpy(hy.data(), dy, M * sizeof(float), cudaMemcpyDeviceToHost));
  double maxerr = 0;
  for (int r = 0; r < M; r += (M / 8 > 0 ? M / 8 : 1)) {
    double ref = 0;
    for (int k = 0; k < K; ++k) ref += (double)__half2float(hW[(size_t)r * K + k]) * __half2float(hx[k]);
    double err = fabs(ref - hy[r]); if (err > maxerr) maxerr = err;
  }
  printf("max abs err on sampled rows: %.5f (fp16 inputs, fp32 accumulate; small expected)\n", maxerr);
  printf("Arithmetic intensity = %.2f FLOP/byte  => memory-bound.\n", 1.0);
  printf("Model-level: step_time ~= total_weight_bytes / achieved_bandwidth. Try: 8e9 params * 2 B = 16 GB.\n");
  return 0;
}
