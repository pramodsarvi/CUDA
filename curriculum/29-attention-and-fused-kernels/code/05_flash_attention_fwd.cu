// 05_flash_attention_fwd.cu -- FlashAttention-style forward: tiling over K/V + online softmax, NO N x N matrix
// Build: nvcc -O3 -arch=native -o flash_fwd 05_flash_attention_fwd.cu
// Run:   ./flash_fwd
// STATUS: verified on GPU (RTX 4070, CUDA 13.0). Expected: max abs err ~1e-6 vs CPU, and no N*N allocation anywhere.
//
// TEACHING VERSION: one thread owns one query row (q, o, m, l live in registers). K/V tiles are staged in
// shared memory by the whole block. This shows the ALGORITHM (tiling + rescaling). It does NOT use tensor
// cores / MMA, so it is far slower than real FlashAttention. Real kernels (FlashAttention-2/3, cuDNN,
// CUTLASS) map the two matmuls onto tensor cores with a Q tile per warp group.
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <cuda_runtime.h>
#define CK(x) do{cudaError_t err_=(x); if(err_!=cudaSuccess){printf("CUDA error %s at %s:%d\n",cudaGetErrorString(err_),__FILE__,__LINE__);exit(1);}}while(0)

constexpr int D  = 64;   // head dim (compile-time so q[] and o[] stay in registers)
constexpr int BR = 64;   // query rows per block (= threads per block)
constexpr int BC = 32;   // keys per K/V tile

__global__ void flash_fwd(const float* Q, const float* K, const float* V, float* O, int N, float scale, int causal) {
    __shared__ float Ks[BC][D];
    __shared__ float Vs[BC][D];
    int row = blockIdx.x * BR + threadIdx.x;            // this thread's query row
    bool valid = row < N;
    float q[D], o[D];
    #pragma unroll
    for (int c = 0; c < D; c++) { q[c] = valid ? Q[(size_t)row*D+c] : 0.f; o[c] = 0.f; }
    float m = -INFINITY, l = 0.f;                       // running max and running denominator

    // block-uniform loop bound so __syncthreads() is legal; causal blocks skip tiles right of the diagonal
    int kv_end = causal ? min(N, (int)(blockIdx.x + 1) * BR) : N;
    for (int j0 = 0; j0 < kv_end; j0 += BC) {
        // cooperative load of the K and V tile (zero-pad past N)
        for (int idx = threadIdx.x; idx < BC * D; idx += BR) {
            int r = idx / D, c = idx % D, j = j0 + r;
            Ks[r][c] = (j < N) ? K[(size_t)j*D+c] : 0.f;
            Vs[r][c] = (j < N) ? V[(size_t)j*D+c] : 0.f;
        }
        __syncthreads();
        // 1) scores of this row against the tile
        float s[BC]; float tmax = -INFINITY;
        #pragma unroll
        for (int r = 0; r < BC; r++) {
            float a = 0.f;
            #pragma unroll
            for (int c = 0; c < D; c++) a += q[c] * Ks[r][c];   // all threads read same address -> broadcast, no conflict
            int j = j0 + r;
            a = (j >= N || (causal && j > row)) ? -INFINITY : a * scale;
            s[r] = a; tmax = fmaxf(tmax, a);
        }
        // 2) online softmax update. Skip if the whole tile is masked for this row (avoids -inf - -inf = NaN).
        if (tmax != -INFINITY) {
            float mn = fmaxf(m, tmax);
            float corr = (m == -INFINITY) ? 0.f : expf(m - mn);   // rescale factor for old accumulators
            l *= corr;
            #pragma unroll
            for (int c = 0; c < D; c++) o[c] *= corr;
            #pragma unroll
            for (int r = 0; r < BC; r++) {
                float p = expf(s[r] - mn);                         // exp(-inf)=0 for masked entries
                l += p;
                #pragma unroll
                for (int c = 0; c < D; c++) o[c] += p * Vs[r][c];
            }
            m = mn;
        }
        __syncthreads();                                           // before the next tile overwrites Ks/Vs
    }
    if (valid) {
    #pragma unroll
    for (int c = 0; c < D; c++) O[(size_t)row*D+c] = o[c] / l; }  // final normalisation once
    // (A training kernel would also save logsumexp = m + log(l) per row for the backward pass.)
}

int main() {
    const int N = 1000, causal = 1; const float scale = 1.f / sqrtf((float)D);   // N not a multiple of tiles on purpose
    std::vector<float> Q((size_t)N*D), K(Q.size()), V(Q.size()), O(Q.size()), R(Q.size());
    srand(5);
    for (auto* v : {&Q, &K, &V}) for (auto& x : *v) x = (float)rand() / RAND_MAX - 0.5f;
    for (int i = 0; i < N; i++) {
        std::vector<double> s(N); double m = -1e300;
        for (int j = 0; j < N; j++) {
            if (causal && j > i) { s[j] = -1e300; continue; }
            double a = 0; for (int c = 0; c < D; c++) a += (double)Q[(size_t)i*D+c] * K[(size_t)j*D+c];
            s[j] = a * scale; m = fmax(m, s[j]);
        }
        double d = 0; for (int j = 0; j < N; j++) { s[j] = (causal && j > i) ? 0 : exp(s[j]-m); d += s[j]; }
        for (int c = 0; c < D; c++) { double a = 0; for (int j = 0; j < N; j++) a += s[j]/d * V[(size_t)j*D+c]; R[(size_t)i*D+c] = (float)a; }
    }
    float *dq, *dk, *dv, *dO; size_t b = Q.size()*4;
    CK(cudaMalloc(&dq, b)); CK(cudaMalloc(&dk, b)); CK(cudaMalloc(&dv, b)); CK(cudaMalloc(&dO, b));
    CK(cudaMemcpy(dq, Q.data(), b, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dk, K.data(), b, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dv, V.data(), b, cudaMemcpyHostToDevice));
    flash_fwd<<<(N + BR - 1) / BR, BR>>>(dq, dk, dv, dO, N, scale, causal);
    CK(cudaGetLastError());
    CK(cudaMemcpy(O.data(), dO, b, cudaMemcpyDeviceToHost));
    double e = 0; for (size_t i = 0; i < O.size(); i++) e = fmax(e, fabs(O[i]-R[i]));
    printf("flash fwd N=%d D=%d causal: max abs err = %.3e\n", N, D, e);
    cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dO);
    return 0;
}
