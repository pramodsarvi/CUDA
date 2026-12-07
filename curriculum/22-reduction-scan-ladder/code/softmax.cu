// softmax.cu -- row-wise softmax ladder: 3-pass block, online block, warp-per-row
// UNTESTED HERE (no GPU/compiler available when written).
//
// Build:  nvcc -O3 -std=c++17 -arch=native softmax.cu -o softmax
// Run:    ./softmax            (R=8192 rows, C=1024 columns by default)
//         ./softmax 4096 4096
//
// softmax(x)_j = exp(x_j - m) / sum_k exp(x_k - m),  m = max_k x_k
// Subtracting m ("safe softmax") prevents exp() overflow.
// Per row, memory traffic lower bound = read C floats + write C floats.

#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cmath>
#include <cfloat>
#include <cuda_runtime.h>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1);} } while (0)

// ---------- generic warp / block reductions with an operator functor -------
struct SumOp { __device__ float operator()(float a, float b) const { return a + b; } };
struct MaxOp { __device__ float operator()(float a, float b) const { return fmaxf(a, b); } };

template <class Op>
__device__ __forceinline__ float warp_reduce(float v, Op op) {
  for (int o = 16; o > 0; o >>= 1) v = op(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;               // xor-butterfly: EVERY lane ends with the result
}
template <class Op>
__device__ float block_reduce(float v, Op op, float identity) {
  __shared__ float sh[32];
  __syncthreads();                       // protect sh across back-to-back calls
  int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  v = warp_reduce(v, op);
  if (lane == 0) sh[w] = v;
  __syncthreads();
  v = (lane < (blockDim.x >> 5)) ? sh[lane] : identity;
  v = warp_reduce(v, op);                // every warp redundantly reduces the totals
  return v;                              // all threads hold the result
}

// ------------------------------------------------------------------- v0
// One block per row. THREE passes over the row in global memory:
//   pass 1: max,  pass 2: sum of exp,  pass 3: write exp/sum.
// Reads the row 3 times (L1/L2 may absorb some, but do not count on it).
__global__ void softmax_3pass(const float* x, float* y, int C) {
  const float* xr = x + (size_t)blockIdx.x * C;
  float* yr = y + (size_t)blockIdx.x * C;
  float m = -FLT_MAX;
  for (int j = threadIdx.x; j < C; j += blockDim.x) m = fmaxf(m, xr[j]);
  m = block_reduce(m, MaxOp(), -FLT_MAX);
  float s = 0.f;
  for (int j = threadIdx.x; j < C; j += blockDim.x) s += expf(xr[j] - m);
  s = block_reduce(s, SumOp(), 0.f);
  for (int j = threadIdx.x; j < C; j += blockDim.x) yr[j] = expf(xr[j] - m) / s;
}

// ---------------------------------------------------------- online softmax
// Keep a running pair (m, d): m = max so far, d = sum of exp(x - m) so far.
// Merging two partial states (m1,d1),(m2,d2):
//   m = max(m1,m2);  d = d1*exp(m1-m) + d2*exp(m2-m)
// This merge is associative, so it works for per-thread loops AND for the
// shuffle tree. Reference: "Online normalizer calculation for softmax".
struct MD { float m, d; };
__device__ __forceinline__ MD md_merge(MD a, MD b) {
  if (a.m == -INFINITY) return b;       // empty state: avoid (-inf)-(-inf)=NaN
  if (b.m == -INFINITY) return a;
  float m = fmaxf(a.m, b.m);
  return { m, a.d * expf(a.m - m) + b.d * expf(b.m - m) };
}
__device__ __forceinline__ MD md_warp(MD v) {
  for (int o = 16; o > 0; o >>= 1) {
    MD t; t.m = __shfl_xor_sync(0xffffffffu, v.m, o);
          t.d = __shfl_xor_sync(0xffffffffu, v.d, o);
    v = md_merge(v, t);
  }
  return v;
}

// v1: one block per row, online: ONE read pass for stats + one for output.
__global__ void softmax_online_block(const float* x, float* y, int C) {
  __shared__ MD sh[32];
  const float* xr = x + (size_t)blockIdx.x * C;
  float* yr = y + (size_t)blockIdx.x * C;
  MD st = { -INFINITY, 0.f };
  for (int j = threadIdx.x; j < C; j += blockDim.x) st = md_merge(st, MD{ xr[j], 1.f });
  st = md_warp(st);
  int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  if (lane == 0) sh[w] = st;
  __syncthreads();
  st = (lane < (blockDim.x >> 5)) ? sh[lane] : MD{ -INFINITY, 0.f };
  st = md_warp(st);
  float inv = 1.f / st.d;
  for (int j = threadIdx.x; j < C; j += blockDim.x) yr[j] = expf(xr[j] - st.m) * inv;
}

// v2: ONE WARP per row. No shared memory, no __syncthreads. A 128-thread
// block handles 4 rows. Best for C up to a few thousand; for huge C use the
// block version (more parallelism per row).
__global__ void softmax_warp_row(const float* x, float* y, int R, int C) {
  int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (row >= R) return;                  // whole warp exits together: safe
  int lane = threadIdx.x & 31;
  const float* xr = x + (size_t)row * C;
  float* yr = y + (size_t)row * C;
  MD st = { -INFINITY, 0.f };
  for (int j = lane; j < C; j += 32) st = md_merge(st, MD{ xr[j], 1.f });
  st = md_warp(st);
  float inv = 1.f / st.d;
  for (int j = lane; j < C; j += 32) yr[j] = expf(xr[j] - st.m) * inv;
}

int main(int argc, char** argv) {
  int R = argc > 1 ? atoi(argv[1]) : 8192, C = argc > 2 ? atoi(argv[2]) : 1024;
  size_t N = (size_t)R * C;
  std::vector<float> h(N), ref(N);
  srand(7);
  for (size_t i = 0; i < N; ++i) h[i] = (rand() / (float)RAND_MAX - 0.5f) * 20.f;  // range [-10,10]
  for (int r = 0; r < R; ++r) {           // double-precision CPU reference
    double m = -1e30, s = 0;
    for (int j = 0; j < C; ++j) m = fmax(m, h[(size_t)r * C + j]);
    for (int j = 0; j < C; ++j) s += exp(h[(size_t)r * C + j] - m);
    for (int j = 0; j < C; ++j) ref[(size_t)r * C + j] = (float)(exp(h[(size_t)r * C + j] - m) / s);
  }
  float *d_x, *d_y; CK(cudaMalloc(&d_x, N * 4)); CK(cudaMalloc(&d_y, N * 4));
  CK(cudaMemcpy(d_x, h.data(), N * 4, cudaMemcpyHostToDevice));
  cudaEvent_t t0, t1; CK(cudaEventCreate(&t0)); CK(cudaEventCreate(&t1));
  std::vector<float> got(N);
  const char* names[3] = { "3-pass block", "online block", "online warp-per-row" };

  for (int v = 0; v < 3; ++v) {
    auto launch = [&]() {
      if (v == 0) softmax_3pass<<<R, 256>>>(d_x, d_y, C);
      else if (v == 1) softmax_online_block<<<R, 256>>>(d_x, d_y, C);
      else softmax_warp_row<<<(R + 3) / 4, 128>>>(d_x, d_y, R, C);
    };
    launch(); CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
    const int reps = 50;
    CK(cudaEventRecord(t0)); for (int r = 0; r < reps; ++r) launch();
    CK(cudaEventRecord(t1)); CK(cudaEventSynchronize(t1));
    float ms; CK(cudaEventElapsedTime(&ms, t0, t1)); ms /= reps;
    CK(cudaMemcpy(got.data(), d_y, N * 4, cudaMemcpyDeviceToHost));
    double maxerr = 0; for (size_t i = 0; i < N; ++i) maxerr = fmax(maxerr, fabs(got[i] - ref[i]));
    // minimal traffic = read N + write N floats
    printf("%-22s %8.3f ms  %7.1f GB/s (min-traffic basis)  max|err|=%.2e %s\n", names[v], ms,
           2.0 * N * 4 / (ms * 1e-3) / 1e9, maxerr, maxerr < 1e-5 ? "OK" : "CHECK");
  }
  return 0;
}
