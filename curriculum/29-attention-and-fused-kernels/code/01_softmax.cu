// 01_softmax.cu  --  softmax: 3-pass block version vs 1-warp-per-row ONLINE version
// Build: nvcc -O3 -arch=native -o softmax 01_softmax.cu     (older nvcc: -arch=sm_80 etc.)
// Run:   ./softmax
// Verified on GPU (RTX 4070, CUDA 13.0; see results/). (no GPU). Reasoning on expected output is in README lesson 2.
// Expected: both kernels print "max abs err" around 1e-7..1e-6 vs the CPU reference.
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <cuda_runtime.h>
#define CK(x) do{cudaError_t err_=(x); if(err_!=cudaSuccess){printf("CUDA error %s at %s:%d\n",cudaGetErrorString(err_),__FILE__,__LINE__);exit(1);}}while(0)

// ---- Kernel A: one BLOCK per row, three passes over global memory (max, sum, normalise) ----
__global__ void softmax_3pass(const float* x, float* y, int cols) {
    extern __shared__ float red[];                 // blockDim.x floats
    const float* xr = x + (size_t)blockIdx.x * cols;
    float*       yr = y + (size_t)blockIdx.x * cols;
    int t = threadIdx.x;
    // pass 1: row max
    float m = -INFINITY;
    for (int i = t; i < cols; i += blockDim.x) m = fmaxf(m, xr[i]);
    red[t] = m; __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) { if (t < s) red[t] = fmaxf(red[t], red[t + s]); __syncthreads(); }
    m = red[0]; __syncthreads();
    // pass 2: sum of exp(x-m)
    float d = 0.f;
    for (int i = t; i < cols; i += blockDim.x) d += expf(xr[i] - m);
    red[t] = d; __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) { if (t < s) red[t] += red[t + s]; __syncthreads(); }
    d = red[0];
    // pass 3: write
    for (int i = t; i < cols; i += blockDim.x) yr[i] = expf(xr[i] - m) / d;
}

// ---- Kernel B: one WARP per row, ONLINE normaliser (Milakov & Gimelshein) ----
// Each lane keeps (m, d) = running max and running sum of exp(x - m).
// Merging two partial states (m1,d1),(m2,d2):  m=max(m1,m2); d = d1*e^(m1-m) + d2*e^(m2-m)
__device__ __forceinline__ void merge_md(float& m, float& d, float m2, float d2) {
    float nm = fmaxf(m, m2);
    float f1 = (m  == -INFINITY) ? 0.f : expf(m  - nm);   // guard: -inf - -inf = NaN
    float f2 = (m2 == -INFINITY) ? 0.f : expf(m2 - nm);
    d = d * f1 + d2 * f2;
    m = nm;
}
__global__ void softmax_online_warp(const float* x, float* y, int rows, int cols) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp >= rows) return;                      // whole warp exits together, shuffles stay safe
    const float* xr = x + (size_t)warp * cols;
    float*       yr = y + (size_t)warp * cols;
    float m = -INFINITY, d = 0.f;
    for (int i = lane; i < cols; i += 32) merge_md(m, d, xr[i], 1.f);   // single element state = (x, 1)
    for (int off = 16; off > 0; off >>= 1) {                           // warp-wide merge via shuffles
        float m2 = __shfl_xor_sync(0xffffffff, m, off);
        float d2 = __shfl_xor_sync(0xffffffff, d, off);
        merge_md(m, d, m2, d2);
    }
    for (int i = lane; i < cols; i += 32) yr[i] = expf(xr[i] - m) / d;
}

int main() {
    const int rows = 4096, cols = 1000;
    std::vector<float> hx((size_t)rows * cols), hy(hx.size()), ref(hx.size());
    srand(1);
    for (auto& v : hx) v = 10.f * ((float)rand() / RAND_MAX - 0.5f);
    for (int r = 0; r < rows; r++) {               // CPU reference in double
        double m = -1e30, s = 0;
        for (int c = 0; c < cols; c++) m = fmax(m, hx[(size_t)r*cols+c]);
        for (int c = 0; c < cols; c++) s += exp(hx[(size_t)r*cols+c] - m);
        for (int c = 0; c < cols; c++) ref[(size_t)r*cols+c] = (float)(exp(hx[(size_t)r*cols+c] - m) / s);
    }
    float *dx, *dy; size_t bytes = hx.size() * sizeof(float);
    CK(cudaMalloc(&dx, bytes)); CK(cudaMalloc(&dy, bytes));
    CK(cudaMemcpy(dx, hx.data(), bytes, cudaMemcpyHostToDevice));
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    auto check = [&](const char* name) {
        CK(cudaMemcpy(hy.data(), dy, bytes, cudaMemcpyDeviceToHost));
        double e = 0; for (size_t i = 0; i < hy.size(); i++) e = fmax(e, fabs(hy[i] - ref[i]));
        printf("%-22s max abs err = %.3e\n", name, e);
    };
    float ms;
    softmax_3pass<<<rows, 256, 256*sizeof(float)>>>(dx, dy, cols);       // warm-up
    cudaEventRecord(a);
    for (int i = 0; i < 20; i++) softmax_3pass<<<rows, 256, 256*sizeof(float)>>>(dx, dy, cols);
    cudaEventRecord(b); cudaEventSynchronize(b); cudaEventElapsedTime(&ms, a, b);
    printf("3-pass block: %.3f ms/iter\n", ms / 20); check("softmax_3pass");
    int threads = 128, blocks = (rows * 32 + threads - 1) / threads;
    softmax_online_warp<<<blocks, threads>>>(dx, dy, rows, cols);        // warm-up
    cudaEventRecord(a);
    for (int i = 0; i < 20; i++) softmax_online_warp<<<blocks, threads>>>(dx, dy, rows, cols);
    cudaEventRecord(b); cudaEventSynchronize(b); cudaEventElapsedTime(&ms, a, b);
    printf("online warp:  %.3f ms/iter\n", ms / 20); check("softmax_online_warp");
    CK(cudaGetLastError());
    cudaFree(dx); cudaFree(dy);
    return 0;
}
