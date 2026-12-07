// moe_gating.cu -- top-k expert routing with renormalised gate weights, per-expert load counts,
// and capacity-based slot assignment.   One thread per token (E is tiny, so serial-in-thread is OK).
// NOT COMPILED/RUN by the author (no nvcc available when written). Please compile and check.
// Build: nvcc -O2 -std=c++14 -o moe_gating moe_gating.cu
// Run:   ./moe_gating
// Slot assignment uses atomicAdd on a per-expert counter, so WHICH tokens overflow capacity depends on
// thread scheduling (non-deterministic); counts of routed tokens and top-k ids/weights are deterministic.
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <cuda_runtime.h>
#define E 8
#define KTOP 2
#define CK(x) do{cudaError_t err_=(x); if(err_!=cudaSuccess){printf("CUDA %s @%d\n",cudaGetErrorString(err_),__LINE__);exit(1);}}while(0)

__global__ void route(const float* logits, int T, int cap, int* idx, float* w, int* load, int* kept) {
    int t = blockIdx.x * blockDim.x + threadIdx.x; if (t >= T) return;
    float p[E]; float mx = -INFINITY;
    for (int e = 0; e < E; ++e) { p[e] = logits[t * E + e]; mx = fmaxf(mx, p[e]); }
    float z = 0; for (int e = 0; e < E; ++e) { p[e] = expf(p[e] - mx); z += p[e]; }
    for (int e = 0; e < E; ++e) p[e] /= z;
    float sel = 0; int ids[KTOP]; float ws[KTOP];
    for (int k = 0; k < KTOP; ++k) {
        int b = -1; for (int e = 0; e < E; ++e) { bool u = false; for (int q = 0; q < k; ++q) u |= (ids[q] == e); if (!u && (b < 0 || p[e] > p[b])) b = e; }
        ids[k] = b; ws[k] = p[b]; sel += p[b];
    }
    for (int k = 0; k < KTOP; ++k) {
        idx[t * KTOP + k] = ids[k]; w[t * KTOP + k] = ws[k] / sel;     // renormalise over chosen k
        int slot = atomicAdd(&load[ids[k]], 1);                        // load = routed count (pre-drop)
        kept[t * KTOP + k] = (slot < cap) ? 1 : 0;                     // 0 => dropped by capacity
    }
}

int main() {
    const int T = 1024, cap = 320;      // fair share = T*K/E = 256; capacity factor 1.25 -> 320
    std::vector<float> L((size_t)T * E); srand(4);
    for (int t = 0; t < T; ++t) for (int e = 0; e < E; ++e) L[t*E+e] = (rand()/(float)RAND_MAX - .5f) * 4.f + (e == 0 ? 0.8f : 0.f); // expert 0 is "popular"
    float *dL, *dW; int *dI, *dLoad, *dKept;
    CK(cudaMalloc(&dL, L.size()*4)); CK(cudaMalloc(&dW, T*KTOP*4)); CK(cudaMalloc(&dI, T*KTOP*4)); CK(cudaMalloc(&dLoad, E*4)); CK(cudaMalloc(&dKept, T*KTOP*4));
    CK(cudaMemcpy(dL, L.data(), L.size()*4, cudaMemcpyHostToDevice)); CK(cudaMemset(dLoad, 0, E*4));
    route<<<(T + 127) / 128, 128>>>(dL, T, cap, dI, dW, dLoad, dKept); CK(cudaGetLastError());
    std::vector<int> I(T*KTOP), load(E), kept(T*KTOP); std::vector<float> W(T*KTOP);
    CK(cudaMemcpy(I.data(), dI, T*KTOP*4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(W.data(), dW, T*KTOP*4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(load.data(), dLoad, E*4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(kept.data(), dKept, T*KTOP*4, cudaMemcpyDeviceToHost));
    // CPU reference
    std::vector<int> cl(E, 0); int bad = 0;
    for (int t = 0; t < T; ++t) {
        double p[E], mx = -1e30, z = 0; for (int e = 0; e < E; ++e) mx = fmax(mx, L[t*E+e]);
        for (int e = 0; e < E; ++e) { p[e] = exp(L[t*E+e] - mx); z += p[e]; }
        int i0 = 0; for (int e = 1; e < E; ++e) if (p[e] > p[i0]) i0 = e;
        int i1 = (i0 == 0) ? 1 : 0; for (int e = 0; e < E; ++e) if (e != i0 && p[e] > p[i1]) i1 = e;
        double s = p[i0] + p[i1]; ++cl[i0]; ++cl[i1];
        if (I[t*2] != i0 || I[t*2+1] != i1 || fabs(W[t*2] - p[i0]/s) > 1e-5 || fabs(W[t*2+1] - p[i1]/s) > 1e-5) ++bad;
    }
    int lb = 0; for (int e = 0; e < E; ++e) if (cl[e] != load[e]) ++lb;
    long dropped = 0; for (int i = 0; i < T*KTOP; ++i) dropped += (kept[i] == 0);
    printf("route mismatches=%d load mismatches=%d  %s\n", bad, lb, (bad == 0 && lb == 0) ? "PASS" : "FAIL");
    printf("per-expert load:"); for (int e = 0; e < E; ++e) printf(" %d", load[e]);
    printf("\ndropped (over capacity %d) = %ld of %d assignments\n", cap, dropped, T*KTOP);
    return 0;
}
