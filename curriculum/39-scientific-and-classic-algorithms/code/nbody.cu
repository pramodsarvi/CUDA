// nbody.cu -- all-pairs gravitational N-body: naive vs shared-memory tiled.
// Build: nvcc -O2 -std=c++14 -o nbody nbody.cu
// Run:   ./nbody
// NOTE: written without access to nvcc; not compiled by the author. Fix typos if your compiler complains.
//
// a_i = sum_j  m_j * (p_j - p_i) / (|p_j - p_i|^2 + eps^2)^(3/2)      (G = 1, eps = softening)
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>

#define CUDA_CHECK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1);} } while (0)

#define B 128
#define EPS2 0.01f

__device__ __forceinline__ float3 interact(float4 pi, float4 pj, float3 a) {
  float rx = pj.x - pi.x, ry = pj.y - pi.y, rz = pj.z - pi.z;
  float d2 = rx * rx + ry * ry + rz * rz + EPS2;   // softening keeps d2>0, so i==j contributes exactly 0 (r=0)
  float inv = rsqrtf(d2);
  float s = pj.w * inv * inv * inv;                // m_j / d^3
  a.x += rx * s; a.y += ry * s; a.z += rz * s;
  return a;
}

// Baseline: every thread streams all N bodies from global memory. N^2 global reads of 16 bytes.
__global__ void nbody_naive(const float4* pos, float3* acc, int N) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N) return;
  float4 pi = pos[i];
  float3 a = make_float3(0, 0, 0);
  for (int j = 0; j < N; ++j) a = interact(pi, pos[j], a);
  acc[i] = a;
}

// Tiled: the block cooperatively stages B bodies in shared memory, every thread uses all B of them, then next tile.
// Global reads drop from N^2 to N^2/B (each body loaded once per block rather than once per thread).
__global__ void nbody_tiled(const float4* pos, float3* acc, int N) {
  __shared__ float4 tile[B];
  int i = blockIdx.x * B + threadIdx.x;
  float4 pi = (i < N) ? pos[i] : make_float4(0, 0, 0, 0);
  float3 a = make_float3(0, 0, 0);
  for (int base = 0; base < N; base += B) {
    int j = base + threadIdx.x;
    tile[threadIdx.x] = (j < N) ? pos[j] : make_float4(0, 0, 0, 0);   // padding body has mass 0 => no force
    __syncthreads();                       // tile fully loaded
#pragma unroll 8
    for (int k = 0; k < B; ++k) a = interact(pi, tile[k], a);   // tile[k] is a broadcast read: all threads same address
    __syncthreads();                       // everyone done before the tile is overwritten
  }
  if (i < N) acc[i] = a;
}

int main() {
  const int N = 4096 + 37;   // not a multiple of B on purpose
  std::vector<float4> h(N);
  srand(7);
  for (int i = 0; i < N; ++i)
    h[i] = make_float4(rand() / (float)RAND_MAX, rand() / (float)RAND_MAX, rand() / (float)RAND_MAX,
                       0.5f + rand() / (float)RAND_MAX);

  // CPU reference in double precision
  std::vector<double> ref(3 * N, 0.0);
  for (int i = 0; i < N; ++i)
    for (int j = 0; j < N; ++j) {
      double rx = (double)h[j].x - h[i].x, ry = (double)h[j].y - h[i].y, rz = (double)h[j].z - h[i].z;
      double d2 = rx * rx + ry * ry + rz * rz + (double)EPS2;
      double s = h[j].w / (d2 * sqrt(d2));
      ref[3 * i] += rx * s; ref[3 * i + 1] += ry * s; ref[3 * i + 2] += rz * s;
    }

  float4* d_pos; float3* d_acc;
  CUDA_CHECK(cudaMalloc(&d_pos, N * sizeof(float4)));
  CUDA_CHECK(cudaMalloc(&d_acc, N * sizeof(float3)));
  CUDA_CHECK(cudaMemcpy(d_pos, h.data(), N * sizeof(float4), cudaMemcpyHostToDevice));
  int grid = (N + B - 1) / B;

  for (int v = 0; v < 2; ++v) {
    if (v == 0) nbody_naive<<<grid, B>>>(d_pos, d_acc, N);
    else        nbody_tiled<<<grid, B>>>(d_pos, d_acc, N);
    CUDA_CHECK(cudaGetLastError());
    std::vector<float3> g(N);
    CUDA_CHECK(cudaMemcpy(g.data(), d_acc, N * sizeof(float3), cudaMemcpyDeviceToHost));
    double maxrel = 0;
    for (int i = 0; i < N; ++i) {
      double e = fabs(g[i].x - ref[3 * i]) + fabs(g[i].y - ref[3 * i + 1]) + fabs(g[i].z - ref[3 * i + 2]);
      double m = fabs(ref[3 * i]) + fabs(ref[3 * i + 1]) + fabs(ref[3 * i + 2]) + 1e-9;
      maxrel = std::max(maxrel, e / m);
    }
    printf("%-6s max relative error = %g -> %s\n", v == 0 ? "naive" : "tiled", maxrel, maxrel < 1e-3 ? "PASS" : "FAIL");
  }
  cudaFree(d_pos); cudaFree(d_acc);
  return 0;
}
