// stencil_halo.cu -- 2D 5-point Jacobi (heat diffusion) with shared-memory halo tiling.
// Build: nvcc -O2 -std=c++14 -o stencil_halo stencil_halo.cu      (add -arch=sm_XX for your GPU)
// Run:   ./stencil_halo
// NOTE: written without access to nvcc; not compiled by the author. Fix typos if your compiler complains.
//
// out[y][x] = 0.25 * (in[y][x-1] + in[y][x+1] + in[y-1][x] + in[y+1][x])   for interior points
// boundary points keep their value (Dirichlet boundary).
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>

#define CUDA_CHECK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1);} } while (0)

#define T 16  // tile = TxT outputs, shared tile = (T+2)x(T+2)

// Baseline: every thread reads its 4 neighbours from global memory (5 loads/point incl. center when boundary).
__global__ void jacobi_naive(const float* in, float* out, int W, int H) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= W || y >= H) return;
  int i = y * W + x;
  if (x == 0 || y == 0 || x == W - 1 || y == H - 1) { out[i] = in[i]; return; }
  out[i] = 0.25f * (in[i - 1] + in[i + 1] + in[i - W] + in[i + W]);
}

__device__ __forceinline__ float ld_clamped(const float* in, int x, int y, int W, int H) {
  x = min(max(x, 0), W - 1);
  y = min(max(y, 0), H - 1);
  return in[y * W + x];
}

// Tiled: block loads its TxT tile plus a 1-cell halo into shared memory ONCE, then all 4 neighbour reads hit shared.
// Corners of the halo are not needed for a 5-point stencil (they would be for a 9-point stencil).
__global__ void jacobi_tiled(const float* in, float* out, int W, int H) {
  __shared__ float s[T + 2][T + 2];
  int tx = threadIdx.x, ty = threadIdx.y;
  int x = blockIdx.x * T + tx, y = blockIdx.y * T + ty;

  s[ty + 1][tx + 1] = ld_clamped(in, x, y, W, H);          // interior of the tile
  if (tx == 0)     s[ty + 1][0]     = ld_clamped(in, x - 1, y, W, H);  // left halo
  if (tx == T - 1) s[ty + 1][T + 1] = ld_clamped(in, x + 1, y, W, H);  // right halo
  if (ty == 0)     s[0][tx + 1]     = ld_clamped(in, x, y - 1, W, H);  // top halo
  if (ty == T - 1) s[T + 1][tx + 1] = ld_clamped(in, x, y + 1, W, H);  // bottom halo
  __syncthreads();  // ALL threads (even out-of-range ones) reach this barrier: no early return before it.

  if (x >= W || y >= H) return;
  float c = s[ty + 1][tx + 1];
  if (x == 0 || y == 0 || x == W - 1 || y == H - 1) { out[y * W + x] = c; return; }
  out[y * W + x] = 0.25f * (s[ty + 1][tx] + s[ty + 1][tx + 2] + s[ty][tx + 1] + s[ty + 2][tx + 1]);
}

static void cpu_step(const std::vector<float>& in, std::vector<float>& out, int W, int H) {
  for (int y = 0; y < H; ++y)
    for (int x = 0; x < W; ++x) {
      int i = y * W + x;
      if (x == 0 || y == 0 || x == W - 1 || y == H - 1) out[i] = in[i];
      else out[i] = 0.25f * (in[i - 1] + in[i + 1] + in[i - W] + in[i + W]);
    }
}

int main() {
  const int W = 517, H = 389;   // deliberately NOT multiples of 16 to exercise the edge handling
  const int STEPS = 50;
  std::vector<float> h(W * H, 0.f), ref_a, ref_b;
  for (int x = 0; x < W; ++x) h[x] = 100.f;  // hot top edge
  ref_a = h; ref_b = h;

  for (int s = 0; s < STEPS; ++s) { cpu_step(ref_a, ref_b, W, H); std::swap(ref_a, ref_b); }

  float *d_a, *d_b;
  CUDA_CHECK(cudaMalloc(&d_a, W * H * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_b, W * H * sizeof(float)));

  for (int variant = 0; variant < 2; ++variant) {
    CUDA_CHECK(cudaMemcpy(d_a, h.data(), W * H * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h.data(), W * H * sizeof(float), cudaMemcpyHostToDevice));
    dim3 block(T, T), grid((W + T - 1) / T, (H + T - 1) / T);
    for (int s = 0; s < STEPS; ++s) {           // ping-pong: out of step s is in of step s+1
      if (variant == 0) jacobi_naive<<<grid, block>>>(d_a, d_b, W, H);
      else              jacobi_tiled<<<grid, block>>>(d_a, d_b, W, H);
      std::swap(d_a, d_b);
    }
    CUDA_CHECK(cudaGetLastError());
    std::vector<float> g(W * H);
    CUDA_CHECK(cudaMemcpy(g.data(), d_a, W * H * sizeof(float), cudaMemcpyDeviceToHost));
    double maxerr = 0;
    for (int i = 0; i < W * H; ++i) maxerr = std::max(maxerr, (double)fabsf(g[i] - ref_a[i]));
    printf("%-6s max |gpu-cpu| = %g  -> %s\n", variant == 0 ? "naive" : "tiled", maxerr, maxerr < 1e-4 ? "PASS" : "FAIL");
  }
  // Same float ops in the same order => results should match closely (typically bit-identical).
  cudaFree(d_a); cudaFree(d_b);
  return 0;
}
