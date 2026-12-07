// flash_attention.cu -- teaching version of tiled attention with ONLINE softmax.
// NOT COMPILED/RUN by the author (no nvcc available when written). Please compile and check.
// Build: nvcc -O2 -std=c++14 -o flash_attention flash_attention.cu
// Run:   ./flash_attention        (prints max |gpu - cpu| and PASS/FAIL)
//
// Mapping: one block per query row. blockDim = BC = 128 threads = one K/V tile of 128 keys.
//   phase A: thread t computes score s_t = q . K[j0+t]   (uncoalesced; teaching simplicity)
//   phase B: block-reduce tile max, update running (m, l)
//   phase C: threads c < D accumulate o[c] += sum_t p_t * V[j0+t][c]  (coalesced over c)
// The N x N score matrix is never stored: only BC scores live in shared memory.
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <cuda_runtime.h>
#define D 64
#define BC 128
#define CK(x) do{cudaError_t err_=(x); if(err_!=cudaSuccess){printf("CUDA %s @%d\n",cudaGetErrorString(err_),__LINE__);exit(1);}}while(0)

__global__ void attn_fwd(const float* Q, const float* K, const float* V, float* O, int N) {
    __shared__ float q[D];
    __shared__ float red[BC];
    __shared__ float p[BC];
    int row = blockIdx.x, t = threadIdx.x;
    if (t < D) q[t] = Q[row * D + t];
    __syncthreads();
    float m = -INFINITY, l = 0.f, o = 0.f;           // m,l replicated in all threads; o valid for t<D
    for (int j0 = 0; j0 < N; j0 += BC) {
        int j = j0 + t;
        float s = -INFINITY;
        if (j < N) { s = 0.f; for (int c = 0; c < D; ++c) s += q[c] * K[j * D + c]; }
        red[t] = s; __syncthreads();
        for (int st = BC / 2; st > 0; st >>= 1) { if (t < st) red[t] = fmaxf(red[t], red[t + st]); __syncthreads(); }
        float tile_max = red[0]; __syncthreads();
        float m_new = fmaxf(m, tile_max);
        float alpha = (m == -INFINITY) ? 0.f : expf(m - m_new);   // rescale old state
        float pj = (j < N) ? expf(s - m_new) : 0.f;
        p[t] = pj; red[t] = pj; __syncthreads();
        for (int st = BC / 2; st > 0; st >>= 1) { if (t < st) red[t] += red[t + st]; __syncthreads(); }
        l = l * alpha + red[0]; m = m_new; __syncthreads();
        if (t < D) {
            float acc = 0.f;
            int cnt = min(BC, N - j0);
            for (int u = 0; u < cnt; ++u) acc += p[u] * V[(j0 + u) * D + t];
            o = o * alpha + acc;
        }
        __syncthreads();
    }
    if (t < D) O[row * D + t] = o / l;
}

static void cpu_ref(const float* Q, const float* K, const float* V, float* O, int N) {
    std::vector<double> s(N);
    for (int r = 0; r < N; ++r) {
        double mx = -1e300;
        for (int j = 0; j < N; ++j) { double a = 0; for (int c = 0; c < D; ++c) a += (double)Q[r*D+c]*K[j*D+c]; s[j] = a; mx = fmax(mx, a); }
        double z = 0; for (int j = 0; j < N; ++j) { s[j] = exp(s[j] - mx); z += s[j]; }
        for (int c = 0; c < D; ++c) { double a = 0; for (int j = 0; j < N; ++j) a += s[j] * V[j*D+c]; O[r*D+c] = (float)(a / z); }
    }
}

int main() {
    const int N = 300;    // deliberately not a multiple of BC to test tail masking
    size_t n = (size_t)N * D;
    std::vector<float> Q(n), K(n), V(n), O(n), R(n);
    srand(1);
    for (size_t i = 0; i < n; ++i) { Q[i] = (rand()/(float)RAND_MAX - .5f) * 0.5f; K[i] = (rand()/(float)RAND_MAX - .5f) * 0.5f; V[i] = rand()/(float)RAND_MAX - .5f; }
    float *dQ, *dK, *dV, *dO;
    CK(cudaMalloc(&dQ, n*4)); CK(cudaMalloc(&dK, n*4)); CK(cudaMalloc(&dV, n*4)); CK(cudaMalloc(&dO, n*4));
    CK(cudaMemcpy(dQ, Q.data(), n*4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dK, K.data(), n*4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dV, V.data(), n*4, cudaMemcpyHostToDevice));
    attn_fwd<<<N, BC>>>(dQ, dK, dV, dO, N);
    CK(cudaGetLastError()); CK(cudaMemcpy(O.data(), dO, n*4, cudaMemcpyDeviceToHost));
    cpu_ref(Q.data(), K.data(), V.data(), R.data(), N);
    double err = 0; for (size_t i = 0; i < n; ++i) err = fmax(err, fabs(O[i] - R[i]));
    printf("max abs err = %.3e  %s\n", err, err < 1e-4 ? "PASS" : "FAIL");
    return 0;
}
