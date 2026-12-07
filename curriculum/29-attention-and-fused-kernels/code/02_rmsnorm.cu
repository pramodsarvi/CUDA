// 02_rmsnorm.cu -- RMSNorm and LayerNorm, one block per row (token), warp-shuffle + smem reduction
// Build: nvcc -O3 -arch=native -o rmsnorm 02_rmsnorm.cu
// Run:   ./rmsnorm
// STATUS: verified on GPU (RTX 4070, CUDA 13.0). Expected: both max abs err ~1e-6 (float32 vs double CPU reference).
// RMSNorm:  y = x * rsqrt(mean(x^2) + eps) * w
// LayerNorm: y = (x - mean) * rsqrt(var + eps) * w + b
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <cuda_runtime.h>
#define CK(x) do{cudaError_t err_=(x); if(err_!=cudaSuccess){printf("CUDA error %s at %s:%d\n",cudaGetErrorString(err_),__FILE__,__LINE__);exit(1);}}while(0)

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}
// Sum across the whole block (blockDim.x must be a multiple of 32, <= 1024). All threads get the result.
__device__ float block_sum(float v) {
    __shared__ float warp_part[32];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) warp_part[wid] = v;
    __syncthreads();
    int nwarps = blockDim.x >> 5;
    float r = (threadIdx.x < nwarps) ? warp_part[threadIdx.x] : 0.f;
    if (wid == 0) r = warp_sum(r);
    __shared__ float total;
    if (threadIdx.x == 0) total = r;
    __syncthreads();
    float out = total;
    __syncthreads();                      // so the shared slots can be reused by a later call
    return out;
}

__global__ void rmsnorm(const float* x, const float* w, float* y, int cols, float eps) {
    const float* xr = x + (size_t)blockIdx.x * cols;
    float*       yr = y + (size_t)blockIdx.x * cols;
    float ss = 0.f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) ss += xr[i] * xr[i];
    ss = block_sum(ss);
    float inv = rsqrtf(ss / cols + eps);
    for (int i = threadIdx.x; i < cols; i += blockDim.x) yr[i] = xr[i] * inv * w[i];
}

// LayerNorm: two reductions (mean, then variance). Two-pass variance is numerically safer than E[x^2]-E[x]^2.
__global__ void layernorm(const float* x, const float* w, const float* b, float* y, int cols, float eps) {
    const float* xr = x + (size_t)blockIdx.x * cols;
    float*       yr = y + (size_t)blockIdx.x * cols;
    float s = 0.f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) s += xr[i];
    float mean = block_sum(s) / cols;
    float v = 0.f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) { float d = xr[i] - mean; v += d * d; }
    float inv = rsqrtf(block_sum(v) / cols + eps);
    for (int i = threadIdx.x; i < cols; i += blockDim.x) yr[i] = (xr[i] - mean) * inv * w[i] + b[i];
}

int main() {
    const int rows = 2048, cols = 4096; const float eps = 1e-5f;
    size_t n = (size_t)rows * cols;
    std::vector<float> x(n), w(cols), b(cols), y(n), r1(n), r2(n);
    srand(2);
    for (auto& v : x) v = 4.f * ((float)rand() / RAND_MAX - 0.3f);
    for (int i = 0; i < cols; i++) { w[i] = 0.5f + (float)rand() / RAND_MAX; b[i] = (float)rand() / RAND_MAX - 0.5f; }
    for (int r = 0; r < rows; r++) {
        double s = 0, ss = 0;
        for (int c = 0; c < cols; c++) { double v = x[(size_t)r*cols+c]; s += v; ss += v*v; }
        double mean = s / cols, var = 0;
        for (int c = 0; c < cols; c++) { double d = x[(size_t)r*cols+c] - mean; var += d*d; }
        double ir = 1.0 / sqrt(ss / cols + eps), il = 1.0 / sqrt(var / cols + eps);
        for (int c = 0; c < cols; c++) {
            size_t k = (size_t)r*cols+c;
            r1[k] = (float)(x[k] * ir * w[c]);
            r2[k] = (float)((x[k] - mean) * il * w[c] + b[c]);
        }
    }
    float *dx, *dw, *db, *dy;
    CK(cudaMalloc(&dx, n*4)); CK(cudaMalloc(&dy, n*4)); CK(cudaMalloc(&dw, cols*4)); CK(cudaMalloc(&db, cols*4));
    CK(cudaMemcpy(dx, x.data(), n*4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dw, w.data(), cols*4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(db, b.data(), cols*4, cudaMemcpyHostToDevice));
    auto err = [&](const char* nm, std::vector<float>& ref) {
        CK(cudaMemcpy(y.data(), dy, n*4, cudaMemcpyDeviceToHost));
        double e = 0; for (size_t i = 0; i < n; i++) e = fmax(e, fabs(y[i] - ref[i]));
        printf("%-10s max abs err = %.3e\n", nm, e);
    };
    rmsnorm<<<rows, 256>>>(dx, dw, dy, cols, eps);            CK(cudaGetLastError()); err("rmsnorm", r1);
    layernorm<<<rows, 256>>>(dx, dw, db, dy, cols, eps);      CK(cudaGetLastError()); err("layernorm", r2);
    // Traffic model: each kernel reads x twice-ish (second read hits L2/L1 if row fits) and writes y once.
    printf("Ideal traffic per call: %.1f MB (read x + write y)\n", 2.0 * n * 4 / 1e6);
    cudaFree(dx); cudaFree(dy); cudaFree(dw); cudaFree(db);
    return 0;
}
