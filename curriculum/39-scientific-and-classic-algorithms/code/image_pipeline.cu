// image_pipeline.cu -- RGB -> grayscale -> Sobel edge magnitude: UNFUSED (2 kernels) vs FUSED (1 kernel, halo tile).
// Build: nvcc -O2 -std=c++14 -o image_pipeline image_pipeline.cu
// Run:   ./image_pipeline
// NOTE: written without access to nvcc; not compiled by the author. Fix typos if your compiler complains.
//
// Borders use clamp-to-edge. Image layout: interleaved RGB, 3 bytes/pixel, row-major.
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>

#define CUDA_CHECK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1);} } while (0)

#define T 16

__host__ __device__ inline float to_gray(unsigned char r, unsigned char g, unsigned char b) {
  return 0.299f * r + 0.587f * g + 0.114f * b;
}
__host__ __device__ inline float sobel_mag(float p00, float p01, float p02, float p10, float p12, float p20, float p21, float p22) {
  float gx = (p02 + 2.f * p12 + p22) - (p00 + 2.f * p10 + p20);
  float gy = (p20 + 2.f * p21 + p22) - (p00 + 2.f * p01 + p02);
  return sqrtf(gx * gx + gy * gy);
}

// ---- Unfused stage 1: gray image written to global memory (4 bytes/pixel written, 3 read)
__global__ void gray_kernel(const unsigned char* rgb, float* gray, int W, int H) {
  int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= W || y >= H) return;
  int i = (y * W + x) * 3;
  gray[y * W + x] = to_gray(rgb[i], rgb[i + 1], rgb[i + 2]);
}
// ---- Unfused stage 2: Sobel reads 8 neighbours of the gray image from global memory
__global__ void sobel_global(const float* gray, float* out, int W, int H) {
  int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= W || y >= H) return;
  auto G = [&](int xx, int yy) { xx = min(max(xx, 0), W - 1); yy = min(max(yy, 0), H - 1); return gray[yy * W + xx]; };
  out[y * W + x] = sobel_mag(G(x-1,y-1), G(x,y-1), G(x+1,y-1), G(x-1,y), G(x+1,y), G(x-1,y+1), G(x,y+1), G(x+1,y+1));
}

// ---- Fused: block loads (T+2)^2 RGB pixels (incl. halo), converts to gray INTO SHARED MEMORY, then Sobel.
// The gray image never exists in global memory. Halo pixels are converted redundantly by neighbouring blocks.
__global__ void fused_kernel(const unsigned char* rgb, float* out, int W, int H) {
  __shared__ float g[T + 2][T + 2];
  int tid = threadIdx.y * T + threadIdx.x;
  int x0 = blockIdx.x * T - 1, y0 = blockIdx.y * T - 1;           // top-left of the halo'd tile
  for (int idx = tid; idx < (T + 2) * (T + 2); idx += T * T) {    // strided loop: handles halo + corners
    int ly = idx / (T + 2), lx = idx % (T + 2);
    int gx = min(max(x0 + lx, 0), W - 1), gy = min(max(y0 + ly, 0), H - 1);
    int i = (gy * W + gx) * 3;
    g[ly][lx] = to_gray(rgb[i], rgb[i + 1], rgb[i + 2]);
  }
  __syncthreads();
  int x = blockIdx.x * T + threadIdx.x, y = blockIdx.y * T + threadIdx.y;
  if (x >= W || y >= H) return;
  int tx = threadIdx.x + 1, ty = threadIdx.y + 1;
  out[y * W + x] = sobel_mag(g[ty-1][tx-1], g[ty-1][tx], g[ty-1][tx+1], g[ty][tx-1], g[ty][tx+1], g[ty+1][tx-1], g[ty+1][tx], g[ty+1][tx+1]);
}

static void cpu_pipeline(const std::vector<unsigned char>& rgb, std::vector<float>& out, int W, int H) {
  std::vector<float> gray(W * H);
  for (int i = 0; i < W * H; ++i) gray[i] = to_gray(rgb[3*i], rgb[3*i+1], rgb[3*i+2]);
  auto G = [&](int x, int y) { x = std::min(std::max(x, 0), W - 1); y = std::min(std::max(y, 0), H - 1); return gray[y * W + x]; };
  for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x)
    out[y * W + x] = sobel_mag(G(x-1,y-1), G(x,y-1), G(x+1,y-1), G(x-1,y), G(x+1,y), G(x-1,y+1), G(x,y+1), G(x+1,y+1));
}

int main() {
  const int W = 1021, H = 767;   // not multiples of 16
  std::vector<unsigned char> rgb(W * H * 3);
  for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) {
    bool box = (x > 200 && x < 600 && y > 150 && y < 500);       // a bright rectangle => strong edges
    unsigned char v = box ? 220 : (unsigned char)((x * 3 + y * 5) % 90);
    unsigned char noise = (unsigned char)((x * 2654435761u + y * 40503u) >> 24 & 7);
    rgb[3 * (y * W + x) + 0] = v + noise; rgb[3 * (y * W + x) + 1] = v; rgb[3 * (y * W + x) + 2] = v / 2;
  }
  std::vector<float> ref(W * H), a(W * H), b(W * H);
  cpu_pipeline(rgb, ref, W, H);

  unsigned char* d_rgb; float *d_gray, *d_out;
  CUDA_CHECK(cudaMalloc(&d_rgb, rgb.size())); CUDA_CHECK(cudaMalloc(&d_gray, W * H * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_out, W * H * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(d_rgb, rgb.data(), rgb.size(), cudaMemcpyHostToDevice));
  dim3 blk(T, T), grid((W + T - 1) / T, (H + T - 1) / T);

  gray_kernel<<<grid, blk>>>(d_rgb, d_gray, W, H);
  sobel_global<<<grid, blk>>>(d_gray, d_out, W, H);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaMemcpy(a.data(), d_out, W * H * sizeof(float), cudaMemcpyDeviceToHost));

  fused_kernel<<<grid, blk>>>(d_rgb, d_out, W, H);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaMemcpy(b.data(), d_out, W * H * sizeof(float), cudaMemcpyDeviceToHost));

  double ea = 0, eb = 0;
  for (int i = 0; i < W * H; ++i) { ea = std::max(ea, (double)fabsf(a[i] - ref[i])); eb = std::max(eb, (double)fabsf(b[i] - ref[i])); }
  printf("unfused max err = %g -> %s\n", ea, ea < 1e-2 ? "PASS" : "FAIL");
  printf("fused   max err = %g -> %s\n", eb, eb < 1e-2 ? "PASS" : "FAIL");
  cudaFree(d_rgb); cudaFree(d_gray); cudaFree(d_out);
  return 0;
}
