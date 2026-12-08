// 024 - FlashAttention 1 / 2 (and why 3 needs Hopper)
//
// Single-precision attention O = softmax(Q K^T / sqrt(d)) V for BH heads,
// N = 1024 tokens, d = 64, computed three ways and checked against a CPU reference:
//   (a) naive  : S = QK^T written to HBM (N x N per head), row softmax in HBM, O = P V
//   (b) FA1    : outer loop over K/V blocks (one launch per block j), inner over Q blocks;
//                O, m, l are read from and written back to HBM at every outer step
//   (c) FA2    : one thread block per Q block; inner loop streams K/V tiles through shared
//                memory; O, m, l stay in registers; division by l is deferred to the end
// FlashAttention-3 (TMA, WGMMA, warp specialisation, FP8) is Hopper sm_90 only: not run here.
//
// Build: nvcc -O2 -std=c++17 -arch=native -o flash_attention flash_attention.cu
// Run  : ./flash_attention
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <cuda_runtime.h>

#define CK(call) do { cudaError_t err_ = (call); if (err_ != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(err_), __FILE__, __LINE__); exit(1); } } while (0)

constexpr int N = 1024, D = 64, BH = 8;   // tokens, head dim, batch*heads
constexpr int BR = 64;                    // query rows per block (one thread per row)
constexpr int BC = 32;                    // keys per K/V tile

// ---------------- (a) naive ----------------
// S[h][i][j] = scale * Q[h][i] . K[h][j]   (16x16 shared tiles)
__global__ void qk_naive(const float* Q, const float* K, float* S, float scale) {
    __shared__ float Qs[16][17], Ks[16][17];
    int h = blockIdx.z, i = blockIdx.y * 16 + threadIdx.y, j = blockIdx.x * 16 + threadIdx.x;
    const float* q = Q + (size_t)h * N * D; const float* k = K + (size_t)h * N * D;
    float acc = 0.f;
    for (int t = 0; t < D; t += 16) {
        Qs[threadIdx.y][threadIdx.x] = q[(size_t)i * D + t + threadIdx.x];
        Ks[threadIdx.y][threadIdx.x] = k[(size_t)(blockIdx.x * 16 + threadIdx.y) * D + t + threadIdx.x];
        __syncthreads();
        for (int u = 0; u < 16; u++) acc += Qs[threadIdx.y][u] * Ks[threadIdx.x][u];
        __syncthreads();
    }
    S[(size_t)h * N * N + (size_t)i * N + j] = acc * scale;
}
// in-place row softmax, one 256-thread block per row
__global__ void softmax_rows(float* S) {
    float* row = S + (size_t)blockIdx.x * N;
    __shared__ float red[256];
    float m = -INFINITY;
    for (int j = threadIdx.x; j < N; j += 256) m = fmaxf(m, row[j]);
    red[threadIdx.x] = m; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (threadIdx.x < s) red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + s]); __syncthreads(); }
    m = red[0]; __syncthreads();
    float l = 0.f;
    for (int j = threadIdx.x; j < N; j += 256) { float p = __expf(row[j] - m); row[j] = p; l += p; }
    red[threadIdx.x] = l; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s]; __syncthreads(); }
    float inv = 1.f / red[0];
    for (int j = threadIdx.x; j < N; j += 256) row[j] *= inv;
}
// O[h][i][c] = sum_j P[h][i][j] V[h][j][c]
__global__ void pv_naive(const float* P, const float* V, float* O) {
    __shared__ float Ps[16][17], Vs[16][17];
    int h = blockIdx.z, i = blockIdx.y * 16 + threadIdx.y, c = blockIdx.x * 16 + threadIdx.x;
    const float* p = P + (size_t)h * N * N; const float* v = V + (size_t)h * N * D;
    float acc = 0.f;
    for (int t = 0; t < N; t += 16) {
        Ps[threadIdx.y][threadIdx.x] = p[(size_t)i * N + t + threadIdx.x];
        Vs[threadIdx.y][threadIdx.x] = v[(size_t)(t + threadIdx.y) * D + c];
        __syncthreads();
        for (int u = 0; u < 16; u++) acc += Ps[threadIdx.y][u] * Vs[u][threadIdx.x];
        __syncthreads();
    }
    O[(size_t)h * N * D + (size_t)i * D + c] = acc;
}

// load a BC x D tile of K and V into shared memory (BR threads cooperate, coalesced)
__device__ void load_kv(const float* K, const float* V, float (*Ks)[D], float (*Vs)[D], int j0) {
    for (int e = threadIdx.x; e < BC * D; e += BR) {
        int r = e / D, c = e % D;
        Ks[r][c] = K[(size_t)(j0 + r) * D + c];
        Vs[r][c] = V[(size_t)(j0 + r) * D + c];
    }
}

// ---------------- (b) FlashAttention-1 style ----------------
// One launch per K/V block j (the OUTER loop lives on the host); every Q block (the inner loop,
// run in parallel here) re-reads its O row and (m,l) from HBM, updates them, writes them back.
__global__ void fa1_step(const float* Q, const float* K, const float* V, float* O, float* M, float* L,
                         int j0, float scale) {
    __shared__ float Ks[BC][D], Vs[BC][D];
    int h = blockIdx.y, i = blockIdx.x * BR + threadIdx.x;
    size_t hb = (size_t)h * N * D;
    load_kv(K + hb, V + hb, Ks, Vs, j0);
    __syncthreads();
    float q[D], o[D], s[BC];
    for (int c = 0; c < D; c++) q[c] = Q[hb + (size_t)i * D + c];
    float m_old = M[h * N + i], l_old = L[h * N + i];           // HBM read of running stats
    float mt = -INFINITY;
#pragma unroll
    for (int j = 0; j < BC; j++) { float a = 0.f;
#pragma unroll
        for (int c = 0; c < D; c++) a += q[c] * Ks[j][c];
        s[j] = a * scale; mt = fmaxf(mt, s[j]); }
    float lt = 0.f;
#pragma unroll
    for (int j = 0; j < BC; j++) { s[j] = __expf(s[j] - mt); lt += s[j]; }
    float m_new = fmaxf(m_old, mt);
    float a_old = __expf(m_old - m_new), a_new = __expf(mt - m_new);
    float l_new = a_old * l_old + a_new * lt;
    for (int c = 0; c < D; c++) o[c] = O[hb + (size_t)i * D + c];  // HBM read of O
#pragma unroll
    for (int c = 0; c < D; c++) { float pv = 0.f;
#pragma unroll
        for (int j = 0; j < BC; j++) pv += s[j] * Vs[j][c];
        o[c] = (l_old * a_old * o[c] + a_new * pv) / l_new; }      // normalised every step
    for (int c = 0; c < D; c++) O[hb + (size_t)i * D + c] = o[c]; // HBM write of O
    M[h * N + i] = m_new; L[h * N + i] = l_new;
}

// ---------------- (c) FlashAttention-2 style ----------------
__global__ void fa2(const float* Q, const float* K, const float* V, float* O, float scale) {
    __shared__ float Ks[BC][D], Vs[BC][D];
    int h = blockIdx.y, i = blockIdx.x * BR + threadIdx.x;
    size_t hb = (size_t)h * N * D;
    float q[D], o[D], s[BC];
#pragma unroll
    for (int c = 0; c < D; c++) { q[c] = Q[hb + (size_t)i * D + c] * scale; o[c] = 0.f; }
    float m = -INFINITY, l = 0.f;                                  // registers, never in HBM
    for (int j0 = 0; j0 < N; j0 += BC) {
        __syncthreads();
        load_kv(K + hb, V + hb, Ks, Vs, j0);                       // HBM -> shared, once per block
        __syncthreads();
        float mt = m;
#pragma unroll
        for (int j = 0; j < BC; j++) { float a = 0.f;
#pragma unroll
            for (int c = 0; c < D; c++) a += q[c] * Ks[j][c];     // S tile in registers
            s[j] = a; mt = fmaxf(mt, a); }
        float alpha = __expf(m - mt);                              // rescale old O once per tile
        l *= alpha;
#pragma unroll
        for (int c = 0; c < D; c++) o[c] *= alpha;
#pragma unroll
        for (int j = 0; j < BC; j++) { float p = __expf(s[j] - mt); l += p;
#pragma unroll
            for (int c = 0; c < D; c++) o[c] += p * Vs[j][c]; }
        m = mt;
    }
    float inv = 1.f / l;                                           // deferred normalisation
#pragma unroll
    for (int c = 0; c < D; c++) O[hb + (size_t)i * D + c] = o[c] * inv;  // written once
}

static void cpu_attention(const float* Q, const float* K, const float* V, float* O) {
    std::vector<double> s(N);
    double scale = 1.0 / sqrt((double)D);
    for (int h = 0; h < BH; h++) for (int i = 0; i < N; i++) {
        const float* q = Q + ((size_t)h * N + i) * D; double m = -1e300;
        for (int j = 0; j < N; j++) { const float* k = K + ((size_t)h * N + j) * D; double a = 0;
            for (int c = 0; c < D; c++) a += (double)q[c] * k[c]; s[j] = a * scale; m = fmax(m, s[j]); }
        double l = 0; for (int j = 0; j < N; j++) { s[j] = exp(s[j] - m); l += s[j]; }
        for (int c = 0; c < D; c++) { double a = 0;
            for (int j = 0; j < N; j++) a += s[j] * V[((size_t)h * N + j) * D + c];
            O[((size_t)h * N + i) * D + c] = (float)(a / l); }
    }
}
static bool check(const char* name, const std::vector<float>& g, const std::vector<float>& r) {
    double mx = 0; for (size_t i = 0; i < g.size(); i++) mx = fmax(mx, fabs((double)g[i] - r[i]));
    bool ok = mx < 1e-4;
    printf("%s %-6s max|gpu-cpu| = %.2e\n", ok ? "PASS" : "FAIL", name, mx);
    return ok;
}

int main() {
    const size_t nqkv = (size_t)BH * N * D, ns = (size_t)BH * N * N;
    std::vector<float> hQ(nqkv), hK(nqkv), hV(nqkv), ref(nqkv), out(nqkv);
    srand(1);
    for (size_t i = 0; i < nqkv; i++) { hQ[i] = rand() / (float)RAND_MAX * 2 - 1; hK[i] = rand() / (float)RAND_MAX * 2 - 1; hV[i] = rand() / (float)RAND_MAX * 2 - 1; }
    printf("Attention: BH=%d heads, N=%d, d=%d, fp32. Br=%d, Bc=%d\n", BH, N, D, BR, BC);
    cpu_attention(hQ.data(), hK.data(), hV.data(), ref.data());

    float *Q, *K, *V, *O, *S, *M, *L;
    CK(cudaMalloc(&Q, nqkv * 4)); CK(cudaMalloc(&K, nqkv * 4)); CK(cudaMalloc(&V, nqkv * 4));
    CK(cudaMalloc(&O, nqkv * 4)); CK(cudaMalloc(&S, ns * 4));
    CK(cudaMalloc(&M, BH * N * 4)); CK(cudaMalloc(&L, BH * N * 4));
    CK(cudaMemcpy(Q, hQ.data(), nqkv * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(K, hK.data(), nqkv * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(V, hV.data(), nqkv * 4, cudaMemcpyHostToDevice));
    const float scale = 1.f / sqrtf((float)D);
    std::vector<float> hInit(BH * N, -INFINITY), hZero(BH * N, 0.f);

    auto naive = [&]() {
        qk_naive<<<dim3(N / 16, N / 16, BH), dim3(16, 16)>>>(Q, K, S, scale);
        softmax_rows<<<BH * N, 256>>>(S);
        pv_naive<<<dim3(D / 16, N / 16, BH), dim3(16, 16)>>>(S, V, O);
    };
    auto fa1 = [&]() {
        CK(cudaMemcpyAsync(M, hInit.data(), BH * N * 4, cudaMemcpyHostToDevice));
        CK(cudaMemsetAsync(L, 0, BH * N * 4)); CK(cudaMemsetAsync(O, 0, nqkv * 4));
        for (int j0 = 0; j0 < N; j0 += BC) fa1_step<<<dim3(N / BR, BH), BR>>>(Q, K, V, O, M, L, j0, scale);
    };
    auto fa2run = [&]() { fa2<<<dim3(N / BR, BH), BR>>>(Q, K, V, O, scale); };

    const double flops = 4.0 * BH * N * N * D;
    // HBM bytes (model, compulsory traffic per variant)
    const double b_naive = 4.0 * (4.0 * nqkv + 7.0 * ns);   // S: write, softmax 3R+2W, read by PV
    const double b_fa1 = 4.0 * (N / BC) * (3.0 * nqkv /*Q read, O read+write*/ + 4.0 * BH * N /*m,l r+w*/
                                           + 2.0 * BH * BC * D * (N / BR) /*K_j,V_j per Q block*/);
    const double b_fa2 = 4.0 * (2.0 * nqkv + 2.0 * nqkv * (N / BR)); // Q,O once; K,V once per Q block
    cudaEvent_t t0, t1; CK(cudaEventCreate(&t0)); CK(cudaEventCreate(&t1));
    bool ok = true;
    auto bench = [&](const char* nm, auto fn, double bytes) {
        fn(); CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(out.data(), O, nqkv * 4, cudaMemcpyDeviceToHost));
        ok &= check(nm, out, ref);
        const int it = 10; CK(cudaEventRecord(t0));
        for (int r = 0; r < it; r++) fn();
        CK(cudaEventRecord(t1)); CK(cudaEventSynchronize(t1));
        float ms; CK(cudaEventElapsedTime(&ms, t0, t1)); ms /= it;
        printf("  %-6s %8.3f ms  %7.1f GFLOP/s  ~%7.1f MB HBM traffic  %6.1f GB/s\n", nm, ms, flops / ms / 1e6, bytes / 1e6, bytes / ms / 1e6);
    };
    bench("naive", naive, b_naive);
    bench("FA1", fa1, b_fa1);
    bench("FA2", fa2run, b_fa2);
    printf("FlashAttention-3 needs sm_90 (TMA + WGMMA + FP8); this GPU is not Hopper, so it is explained, not run.\n");
    CK(cudaFree(Q)); CK(cudaFree(K)); CK(cudaFree(V)); CK(cudaFree(O)); CK(cudaFree(S)); CK(cudaFree(M)); CK(cudaFree(L));
    printf(ok ? "ALL PASS\n" : "SOME FAILED\n");
    return ok ? 0 : 1;
}
