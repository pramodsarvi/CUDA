// 09_fp8_cast_kernel.cu -- per-tensor FP8 (E4M3) quantize kernel with amax reduction + dequant check.
//
// Build: nvcc -O3 -arch=sm_89 -o fp8_cast 09_fp8_cast_kernel.cu   (FP8 conversion types need CUDA 11.8+;
//        sm_89/sm_90 have hardware FP8; the cuda_fp8.h conversions also compile for older archs, in software.
//        Check the CUDA Math API docs for your toolkit version.)
// Run:   ./fp8_cast
// Verified on GPU (RTX 4070, CUDA 13.0; see results/). Expected: worst-case relative error about 6% for normal-range
// values (E4M3 has 3 mantissa bits -> spacing up to 2^-3 = 12.5%, so rounding error <= 2^-4 = 6.25%),
// mean relative error roughly 2-3%. Exact printed values depend on the random data.
//
// Pipeline (what an FP8 inference stack does for every activation tensor):
//   1. amax = max|x|                      (reduction kernel)
//   2. scale = 448 / amax                 (448 = E4M3 max finite)
//   3. q = fp8_e4m3( x * scale )          (saturating convert)
//   4. later: x_hat = float(q) / scale
// Types/functions used from <cuda_fp8.h>: __nv_fp8_e4m3, and its float constructor / conversion.
// If your toolkit differs, consult the cuda_fp8.h documentation.
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <cuda_runtime.h>
#include <cuda_fp8.h>

#define CK(x) do { cudaError_t err_ = (x); if (err_ != cudaSuccess) { \
  printf("CUDA error %s at %d\n", cudaGetErrorString(err_), __LINE__); exit(1);} } while (0)

// float atomicMax for non-negative floats via int reinterpretation (valid since IEEE positives order like ints)
__device__ void atomicMaxPos(float* addr, float v) { atomicMax((int*)addr, __float_as_int(v)); }

__global__ void amax_kernel(const float* x, float* out, int n) {
  float m = 0.f;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
    m = fmaxf(m, fabsf(x[i]));
  for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_down_sync(0xffffffff, m, off));
  if ((threadIdx.x & 31) == 0) atomicMaxPos(out, m);
}

__global__ void quant_kernel(const float* x, __nv_fp8_e4m3* q, float scale, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) q[i] = __nv_fp8_e4m3(x[i] * scale);   // conversion rounds to nearest, saturates per the type's rules
}

__global__ void dequant_kernel(const __nv_fp8_e4m3* q, float* y, float inv_scale, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = float(q[i]) * inv_scale;
}

int main() {
  const int n = 1 << 20;
  std::vector<float> x(n), y(n);
  srand(3);
  for (auto& v : x) v = ((rand() % 20001) - 10000) / 1000.f;   // [-10, 10]
  float *dx, *dy, *damax; __nv_fp8_e4m3* dq;
  CK(cudaMalloc(&dx, n * 4)); CK(cudaMalloc(&dy, n * 4)); CK(cudaMalloc(&damax, 4)); CK(cudaMalloc(&dq, n));
  CK(cudaMemcpy(dx, x.data(), n * 4, cudaMemcpyHostToDevice));
  CK(cudaMemset(damax, 0, 4));
  amax_kernel<<<256, 256>>>(dx, damax, n);
  float amax; CK(cudaMemcpy(&amax, damax, 4, cudaMemcpyDeviceToHost));
  float scale = 448.f / amax;
  quant_kernel<<<(n + 255) / 256, 256>>>(dx, dq, scale, n);
  dequant_kernel<<<(n + 255) / 256, 256>>>(dq, dy, 1.f / scale, n);
  CK(cudaGetLastError());
  CK(cudaMemcpy(y.data(), dy, n * 4, cudaMemcpyDeviceToHost));
  double maxrel = 0, sumrel = 0; int cnt = 0;
  for (int i = 0; i < n; ++i) if (fabsf(x[i]) > 0.5f) {   // skip tiny values (subnormal region)
    double r = fabs(y[i] - x[i]) / fabs(x[i]); maxrel = fmax(maxrel, r); sumrel += r; ++cnt; }
  printf("amax=%g scale=%g  max rel err=%.4f  mean rel err=%.4f\n", amax, scale, maxrel, sumrel / cnt);
  return 0;
}
