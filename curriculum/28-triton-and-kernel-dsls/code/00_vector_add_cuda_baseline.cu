// 00_vector_add_cuda_baseline.cu -- the CUDA C++ twin of 01_vector_add_triton.py (verified on GPU (RTX 4070, CUDA 13.0)).
//
// Build/run:
//   nvcc -O3 -o vec_add_baseline 00_vector_add_cuda_baseline.cu && ./vec_add_baseline
//
// Compare line-by-line with the Triton version:
//   CUDA : one THREAD per element, index = blockIdx.x*blockDim.x + threadIdx.x
//   Triton: one PROGRAM (block) per tile, index vector = pid*BLOCK + arange(BLOCK)
// Expected output: "max abs diff: 0" and an effective-bandwidth line.
#include <cstdio>
#include <cmath>
#include <vector>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t err_ = (x); if (err_ != cudaSuccess) { \
  printf("CUDA error %s at line %d\n", cudaGetErrorString(err_), __LINE__); return 1; } } while (0)

__global__ void add(const float* x, const float* y, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = x[i] + y[i];
}

int main() {
    const int n = 1 << 24;
    std::vector<float> hx(n), hy(n), ho(n);
    for (int i = 0; i < n; ++i) { hx[i] = (i % 97) * 0.01f; hy[i] = (i % 31) * 0.02f; }
    float *dx, *dy, *dout;
    CK(cudaMalloc(&dx, n * 4)); CK(cudaMalloc(&dy, n * 4)); CK(cudaMalloc(&dout, n * 4));
    CK(cudaMemcpy(dx, hx.data(), n * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dy, hy.data(), n * 4, cudaMemcpyHostToDevice));

    int threads = 256, blocks = (n + threads - 1) / threads;
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    add<<<blocks, threads>>>(dx, dy, dout, n);          // warm-up
    cudaEventRecord(a);
    for (int r = 0; r < 20; ++r) add<<<blocks, threads>>>(dx, dy, dout, n);
    cudaEventRecord(b); cudaEventSynchronize(b);
    float ms; cudaEventElapsedTime(&ms, a, b); ms /= 20;

    CK(cudaMemcpy(ho.data(), dout, n * 4, cudaMemcpyDeviceToHost));
    float md = 0; for (int i = 0; i < n; ++i) md = fmaxf(md, fabsf(ho[i] - (hx[i] + hy[i])));
    printf("max abs diff: %g\n", md);
    printf("%.3f ms, %.1f GB/s effective\n", ms, 3.0 * n * 4 / (ms * 1e-3) / 1e9);
    cudaFree(dx); cudaFree(dy); cudaFree(dout);
    return 0;
}
