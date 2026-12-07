// online_softmax.cu -- one-pass (max, denominator) softmax with a parallel merge.
// NOT COMPILED/RUN by the author (no nvcc available when written). Please compile and check.
// Build: nvcc -O2 -std=c++14 -o online_softmax online_softmax.cu
// Run:   ./online_softmax
// One block per row. Each thread streams a strided slice keeping (m,d); the block then merges
// the 256 (m,d) pairs with the ASSOCIATIVE rule  m=max(ma,mb), d=da*e^(ma-m)+db*e^(mb-m).
// The row is read twice from global memory (stats pass + write pass) instead of 3 passes.
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <cuda_runtime.h>
#define T 256
#define CK(x) do{cudaError_t err_=(x); if(err_!=cudaSuccess){printf("CUDA %s @%d\n",cudaGetErrorString(err_),__LINE__);exit(1);}}while(0)

__device__ __forceinline__ void merge(float& m, float& d, float mb, float db) {
    float mn = fmaxf(m, mb);
    float a = (m  == -INFINITY) ? 0.f : d  * expf(m  - mn);
    float b = (mb == -INFINITY) ? 0.f : db * expf(mb - mn);
    m = mn; d = a + b;
}

__global__ void softmax_online(const float* X, float* Y, int cols) {
    __shared__ float sm[T], sd[T];
    const float* x = X + (size_t)blockIdx.x * cols;
    float* y = Y + (size_t)blockIdx.x * cols;
    float m = -INFINITY, d = 0.f;
    for (int i = threadIdx.x; i < cols; i += T) merge(m, d, x[i], 1.f);   // element = pair (x,1)
    sm[threadIdx.x] = m; sd[threadIdx.x] = d; __syncthreads();
    for (int s = T / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) { float mm = sm[threadIdx.x], dd = sd[threadIdx.x]; merge(mm, dd, sm[threadIdx.x + s], sd[threadIdx.x + s]); sm[threadIdx.x] = mm; sd[threadIdx.x] = dd; }
        __syncthreads();
    }
    float M = sm[0], Dn = sd[0];
    for (int i = threadIdx.x; i < cols; i += T) y[i] = expf(x[i] - M) / Dn;
}

int main() {
    const int rows = 64, cols = 1000;       // cols not a multiple of T on purpose
    size_t n = (size_t)rows * cols;
    std::vector<float> X(n), Y(n);
    srand(2); for (auto& v : X) v = (rand() / (float)RAND_MAX - .5f) * 40.f;   // large range tests stability
    float *dX, *dY; CK(cudaMalloc(&dX, n*4)); CK(cudaMalloc(&dY, n*4));
    CK(cudaMemcpy(dX, X.data(), n*4, cudaMemcpyHostToDevice));
    softmax_online<<<rows, T>>>(dX, dY, cols); CK(cudaGetLastError());
    CK(cudaMemcpy(Y.data(), dY, n*4, cudaMemcpyDeviceToHost));
    double err = 0;
    for (int r = 0; r < rows; ++r) {
        double mx = -1e300, z = 0; for (int j = 0; j < cols; ++j) mx = fmax(mx, X[(size_t)r*cols+j]);
        for (int j = 0; j < cols; ++j) z += exp(X[(size_t)r*cols+j] - mx);
        for (int j = 0; j < cols; ++j) err = fmax(err, fabs(exp(X[(size_t)r*cols+j] - mx) / z - Y[(size_t)r*cols+j]));
    }
    printf("max abs err = %.3e  %s\n", err, err < 1e-5 ? "PASS" : "FAIL");
    return 0;
}
