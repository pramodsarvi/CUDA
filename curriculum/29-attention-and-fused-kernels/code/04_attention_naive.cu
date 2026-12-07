// 04_attention_naive.cu -- the baseline: 3 kernels, materialises the full N x N score matrix S in global memory
// Build: nvcc -O3 -arch=native -o attn_naive 04_attention_naive.cu
// Run:   ./attn_naive            (single head, causal, float32)
// STATUS: verified on GPU (RTX 4070, CUDA 13.0). Expected: "max abs err" ~1e-6 vs the CPU double reference.
// Kernel 1: S = Q K^T * scale (+causal mask)   Kernel 2: P = softmax(S) per row   Kernel 3: O = P V
// Traffic: S is written (N*N), read (softmax), written (P), read (PV): ~4*N*N*4 bytes. That is the thing Flash removes.
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <cuda_runtime.h>
#define CK(x) do{cudaError_t err_=(x); if(err_!=cudaSuccess){printf("CUDA error %s at %s:%d\n",cudaGetErrorString(err_),__FILE__,__LINE__);exit(1);}}while(0)

__global__ void scores(const float* Q, const float* K, float* S, int N, int D, float scale, int causal) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;   // key index
    int i = blockIdx.y * blockDim.y + threadIdx.y;   // query index
    if (i >= N || j >= N) return;
    float acc = 0.f;
    for (int c = 0; c < D; c++) acc += Q[(size_t)i*D+c] * K[(size_t)j*D+c];
    S[(size_t)i*N+j] = (causal && j > i) ? -INFINITY : acc * scale;
}
__global__ void row_softmax(float* S, int N) {      // in place, one block per row, 256 threads
    __shared__ float red[256];
    float* r = S + (size_t)blockIdx.x * N; int t = threadIdx.x;
    float m = -INFINITY;
    for (int j = t; j < N; j += 256) m = fmaxf(m, r[j]);
    red[t] = m; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (t < s) red[t] = fmaxf(red[t], red[t+s]); __syncthreads(); }
    m = red[0]; __syncthreads();
    float d = 0.f;
    for (int j = t; j < N; j += 256) d += expf(r[j] - m);   // exp(-inf - m) = 0, fine because m is finite (diagonal always unmasked)
    red[t] = d; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (t < s) red[t] += red[t+s]; __syncthreads(); }
    d = red[0];
    for (int j = t; j < N; j += 256) r[j] = expf(r[j] - m) / d;
}
__global__ void pv(const float* P, const float* V, float* O, int N, int D) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y;
    if (c >= D) return;
    float acc = 0.f;
    for (int j = 0; j < N; j++) acc += P[(size_t)i*N+j] * V[(size_t)j*D+c];
    O[(size_t)i*D+c] = acc;
}

int main() {
    const int N = 1024, D = 64, causal = 1; const float scale = 1.f / sqrtf((float)D);
    std::vector<float> Q((size_t)N*D), K(Q.size()), V(Q.size()), O(Q.size()), R(Q.size());
    srand(4);
    for (auto* v : {&Q, &K, &V}) for (auto& x : *v) x = (float)rand() / RAND_MAX - 0.5f;
    for (int i = 0; i < N; i++) {                      // CPU reference
        std::vector<double> s(N); double m = -1e300;
        for (int j = 0; j < N; j++) {
            if (causal && j > i) { s[j] = -1e300; continue; }
            double a = 0; for (int c = 0; c < D; c++) a += (double)Q[(size_t)i*D+c] * K[(size_t)j*D+c];
            s[j] = a * scale; m = fmax(m, s[j]);
        }
        double d = 0; for (int j = 0; j < N; j++) { s[j] = (causal && j > i) ? 0 : exp(s[j]-m); d += s[j]; }
        for (int c = 0; c < D; c++) { double a = 0; for (int j = 0; j < N; j++) a += s[j]/d * V[(size_t)j*D+c]; R[(size_t)i*D+c] = (float)a; }
    }
    float *dq, *dk, *dv, *dS, *dO;
    size_t b = Q.size()*4;
    CK(cudaMalloc(&dq, b)); CK(cudaMalloc(&dk, b)); CK(cudaMalloc(&dv, b)); CK(cudaMalloc(&dO, b));
    CK(cudaMalloc(&dS, (size_t)N*N*4));
    CK(cudaMemcpy(dq, Q.data(), b, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dk, K.data(), b, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dv, V.data(), b, cudaMemcpyHostToDevice));
    dim3 blk(16, 16), grd((N+15)/16, (N+15)/16);
    scores<<<grd, blk>>>(dq, dk, dS, N, D, scale, causal);
    row_softmax<<<N, 256>>>(dS, N);
    pv<<<dim3((D+63)/64, N), 64>>>(dS, dv, dO, N, D);
    CK(cudaGetLastError());
    CK(cudaMemcpy(O.data(), dO, b, cudaMemcpyDeviceToHost));
    double e = 0; for (size_t i = 0; i < O.size(); i++) e = fmax(e, fabs(O[i]-R[i]));
    printf("naive attention N=%d D=%d: max abs err = %.3e\n", N, D, e);
    printf("S matrix size: %.1f MB (grows as N^2); Q+K+V+O only %.1f MB\n", (double)N*N*4/1e6, 4.0*b/1e6);
    cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dS); cudaFree(dO);
    return 0;
}
