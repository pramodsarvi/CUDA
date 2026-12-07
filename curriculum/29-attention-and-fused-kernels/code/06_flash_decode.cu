// 06_flash_decode.cu -- decode-time attention (1 query token) with GQA and split-KV (Flash-Decoding idea)
// Build: nvcc -O3 -arch=native -o flash_decode 06_flash_decode.cu
// Run:   ./flash_decode
// STATUS: verified on GPU (RTX 4070, CUDA 13.0). Expected: max abs err ~1e-6 vs CPU.
//
// Why split? With 1 query token and few heads, grid = heads blocks -> a big GPU is mostly idle while each block
// streams a long KV cache. Splitting the KV length across blocks gives grid = heads * splits. Each split emits a
// partial (m, l, o_unnormalised); a second kernel merges them with the same rescaling rule as online softmax.
// GQA: Hq query heads share Hkv KV heads; query head h reads KV head h / (Hq/Hkv).
// Layout: Q[Hq][D], K[Hkv][L][D], V[Hkv][L][D].  (Per-key reads in phase 1 are uncoalesced: teaching simplicity.)
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <cuda_runtime.h>
#define CK(x) do{cudaError_t err_=(x); if(err_!=cudaSuccess){printf("CUDA error %s at %s:%d\n",cudaGetErrorString(err_),__FILE__,__LINE__);exit(1);}}while(0)

constexpr int D = 64;
constexpr int CH = 256;        // keys per split == threads per block in phase 1

__global__ void decode_partial(const float* Q, const float* K, const float* V, float* part_m, float* part_l, float* part_o,
                               int Hq, int Hkv, int L, float scale) {
    __shared__ float sc[CH];
    __shared__ float red[CH];
    int h = blockIdx.x, split = blockIdx.y, nsplit = gridDim.y;
    int kvh = h / (Hq / Hkv);
    int j = split * CH + threadIdx.x;
    const float* q = Q + (size_t)h * D;
    const float* Kh = K + ((size_t)kvh * L) * D;
    const float* Vh = V + ((size_t)kvh * L) * D;
    float s = -INFINITY;
    if (j < L) { float a = 0.f; for (int c = 0; c < D; c++) a += q[c] * Kh[(size_t)j*D+c]; s = a * scale; }
    sc[threadIdx.x] = s; red[threadIdx.x] = s; __syncthreads();
    for (int st = CH/2; st > 0; st >>= 1) { if (threadIdx.x < st) red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x+st]); __syncthreads(); }
    float m = red[0]; __syncthreads();                       // finite: every split has >=1 valid key
    float p = (j < L) ? expf(s - m) : 0.f;
    sc[threadIdx.x] = p; red[threadIdx.x] = p; __syncthreads();
    for (int st = CH/2; st > 0; st >>= 1) { if (threadIdx.x < st) red[threadIdx.x] += red[threadIdx.x+st]; __syncthreads(); }
    float l = red[0];
    size_t base = (size_t)h * nsplit + split;
    if (threadIdx.x == 0) { part_m[base] = m; part_l[base] = l; }
    if (threadIdx.x < D) {                                   // thread c accumulates output channel c (coalesced V reads)
        float acc = 0.f;
        int jend = min(CH, L - split * CH);
        for (int r = 0; r < jend; r++) acc += sc[r] * Vh[(size_t)(split*CH + r)*D + threadIdx.x];
        part_o[base * D + threadIdx.x] = acc;                // unnormalised: sum p_j * V_j with p_j = exp(s_j - m_split)
    }
}
__global__ void decode_merge(const float* part_m, const float* part_l, const float* part_o, float* O, int nsplit) {
    int h = blockIdx.x, c = threadIdx.x;                     // blockDim.x == D
    float M = -INFINITY;
    for (int s = 0; s < nsplit; s++) M = fmaxf(M, part_m[(size_t)h*nsplit+s]);
    float Lsum = 0.f, acc = 0.f;
    for (int s = 0; s < nsplit; s++) {
        size_t b = (size_t)h*nsplit+s;
        float w = expf(part_m[b] - M);                       // rescale each split to the global max
        Lsum += part_l[b] * w;
        acc  += part_o[b*D + c] * w;
    }
    O[(size_t)h*D + c] = acc / Lsum;
}

int main() {
    const int Hq = 8, Hkv = 2, L = 3000; const float scale = 1.f / sqrtf((float)D);
    int nsplit = (L + CH - 1) / CH;
    std::vector<float> Q((size_t)Hq*D), K((size_t)Hkv*L*D), V(K.size()), O((size_t)Hq*D), R(O.size());
    srand(6);
    for (auto* v : {&Q, &K, &V}) for (auto& x : *v) x = (float)rand() / RAND_MAX - 0.5f;
    for (int h = 0; h < Hq; h++) {
        int kvh = h / (Hq / Hkv); std::vector<double> s(L); double m = -1e300;
        for (int j = 0; j < L; j++) { double a = 0; for (int c = 0; c < D; c++) a += (double)Q[h*D+c] * K[((size_t)kvh*L+j)*D+c]; s[j] = a*scale; m = fmax(m, s[j]); }
        double d = 0; for (int j = 0; j < L; j++) { s[j] = exp(s[j]-m); d += s[j]; }
        for (int c = 0; c < D; c++) { double a = 0; for (int j = 0; j < L; j++) a += s[j]/d * V[((size_t)kvh*L+j)*D+c]; R[h*D+c] = (float)a; }
    }
    float *dq, *dk, *dv, *dO, *pm, *pl, *po;
    CK(cudaMalloc(&dq, Q.size()*4)); CK(cudaMalloc(&dk, K.size()*4)); CK(cudaMalloc(&dv, V.size()*4)); CK(cudaMalloc(&dO, O.size()*4));
    CK(cudaMalloc(&pm, Hq*nsplit*4)); CK(cudaMalloc(&pl, Hq*nsplit*4)); CK(cudaMalloc(&po, (size_t)Hq*nsplit*D*4));
    CK(cudaMemcpy(dq, Q.data(), Q.size()*4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dk, K.data(), K.size()*4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dv, V.data(), V.size()*4, cudaMemcpyHostToDevice));
    decode_partial<<<dim3(Hq, nsplit), CH>>>(dq, dk, dv, pm, pl, po, Hq, Hkv, L, scale);
    decode_merge<<<Hq, D>>>(pm, pl, po, dO, nsplit);
    CK(cudaGetLastError());
    CK(cudaMemcpy(O.data(), dO, O.size()*4, cudaMemcpyDeviceToHost));
    double e = 0; for (size_t i = 0; i < O.size(); i++) e = fmax(e, fabs(O[i]-R[i]));
    printf("flash-decode Hq=%d Hkv=%d L=%d splits=%d: max abs err = %.3e\n", Hq, Hkv, L, nsplit, e);
    printf("blocks launched in phase 1: %d (vs %d without split-KV)\n", Hq*nsplit, Hq);
    cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dO); cudaFree(pm); cudaFree(pl); cudaFree(po);
    return 0;
}
