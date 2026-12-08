// 023 - Kernel fusion: out = LayerNorm( GELU(X*W + b) + R )   (a transformer MLP/residual block tail)
//   V1 unfused      : 5 kernels  gemm -> T1, +bias -> T2, GELU -> T3, +R -> T4, LayerNorm -> out
//                     every intermediate is written to HBM and read back by the next kernel
//   V2 epilogue     : gemm with bias+GELU+residual applied while the tile is still in registers -> Y,
//                     then a LayerNorm kernel (Y round-trips HBM once)
//   V3 fully fused  : one block owns whole rows (BM x 256), so LayerNorm statistics are reduced
//                     in-block and only `out` is written
// All variants share the same GEMM main loop (X tile in shared memory, W streamed, 16 accumulators/thread).
// Build/run: nvcc -O2 -std=c++17 -arch=native -o fusion fusion.cu && ./fusion
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <cuda_runtime.h>

#define CK(call) do { cudaError_t err_ = (call); if (err_ != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(err_), __FILE__, __LINE__); exit(1);} } while (0)

constexpr int M = 16384, K = 128, NC = 256;   // X[M,K] * W[K,NC]; LayerNorm over each row of NC
constexpr int BM = 16, BK = 32;              // block = BM rows x all NC columns, 256 threads (1 column each)
constexpr float EPS = 1e-5f;

__device__ __forceinline__ float gelu(float v) { return 0.5f * v * (1.f + erff(v * 0.70710678f)); }

enum Epi { EPI_NONE = 0, EPI_BGR = 1, EPI_FULL = 2 };

template <int EPI>
__global__ void __launch_bounds__(NC) gemm_rows(const float* __restrict__ X, const float* __restrict__ Wt,
        const float* __restrict__ b, const float* __restrict__ R, const float* __restrict__ gam,
        const float* __restrict__ bet, float* __restrict__ out) {
    __shared__ float xs[BM][BK];
    __shared__ float2 red[BM][NC / 32];
    const int t = threadIdx.x, row0 = blockIdx.x * BM;
    float acc[BM];
#pragma unroll
    for (int r = 0; r < BM; r++) acc[r] = 0.f;
    for (int k0 = 0; k0 < K; k0 += BK) {
        for (int i = t; i < BM * BK; i += NC) xs[i / BK][i % BK] = X[(size_t)(row0 + i / BK) * K + k0 + i % BK];  // HBM -> smem
        __syncthreads();
#pragma unroll 8
        for (int kk = 0; kk < BK; kk++) {
            float w = Wt[(size_t)(k0 + kk) * NC + t];                 // coalesced row of W (L2-resident)
#pragma unroll
            for (int r = 0; r < BM; r++) acc[r] += xs[r][kk] * w;     // smem broadcast * register
        }
        __syncthreads();
    }
    if (EPI == EPI_NONE) {                                            // write raw T1 to HBM
#pragma unroll
        for (int r = 0; r < BM; r++) out[(size_t)(row0 + r) * NC + t] = acc[r];
        return;
    }
    // epilogue in registers: bias + GELU + residual
    const float bt = b[t];
#pragma unroll
    for (int r = 0; r < BM; r++) acc[r] = gelu(acc[r] + bt) + R[(size_t)(row0 + r) * NC + t];
    if (EPI == EPI_BGR) {
#pragma unroll
        for (int r = 0; r < BM; r++) out[(size_t)(row0 + r) * NC + t] = acc[r];
        return;
    }
    // EPI_FULL: LayerNorm per row; this block holds every column of its BM rows
    const int lane = t % 32, wp = t / 32;
#pragma unroll
    for (int r = 0; r < BM; r++) {
        float s = acc[r], q = acc[r] * acc[r];
        for (int o = 16; o > 0; o >>= 1) { s += __shfl_xor_sync(0xffffffffu, s, o); q += __shfl_xor_sync(0xffffffffu, q, o); }
        if (lane == 0) red[r][wp] = make_float2(s, q);
    }
    __syncthreads();
    const float g = gam[t], be = bet[t];
#pragma unroll
    for (int r = 0; r < BM; r++) {
        float s = 0.f, q = 0.f;
#pragma unroll
        for (int i = 0; i < NC / 32; i++) { s += red[r][i].x; q += red[r][i].y; }
        float mean = s / NC, inv = rsqrtf(fmaxf(q / NC - mean * mean, 0.f) + EPS);
        out[(size_t)(row0 + r) * NC + t] = (acc[r] - mean) * inv * g + be;
    }
}
// ---- separate elementwise kernels for V1 ----
__global__ void k_bias(const float* in, const float* b, float* o, size_t n) { size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; if (i < n) o[i] = in[i] + b[i % NC]; }
__global__ void k_gelu(const float* in, float* o, size_t n) { size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; if (i < n) o[i] = gelu(in[i]); }
__global__ void k_add(const float* in, const float* R, float* o, size_t n) { size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; if (i < n) o[i] = in[i] + R[i]; }
// LayerNorm: one block (NC threads) per row
__global__ void k_layernorm(const float* in, const float* gam, const float* bet, float* o) {
    __shared__ float2 red[NC / 32];
    const int t = threadIdx.x; const size_t a = (size_t)blockIdx.x * NC + t;
    float v = in[a], s = v, q = v * v;
    for (int off = 16; off > 0; off >>= 1) { s += __shfl_xor_sync(0xffffffffu, s, off); q += __shfl_xor_sync(0xffffffffu, q, off); }
    if (t % 32 == 0) red[t / 32] = make_float2(s, q);
    __syncthreads();
    s = 0.f; q = 0.f;
    for (int i = 0; i < NC / 32; i++) { s += red[i].x; q += red[i].y; }
    float mean = s / NC, inv = rsqrtf(fmaxf(q / NC - mean * mean, 0.f) + EPS);
    o[a] = (v - mean) * inv * gam[t] + bet[t];
}

int main() {
    const size_t nx = (size_t)M * K, nw = (size_t)K * NC, ny = (size_t)M * NC, by = ny * 4;
    std::vector<float> X(nx), Wt(nw), b(NC), R(ny), gam(NC), bet(NC);
    srand(23);
    auto rnd = [] { return rand() / (float)RAND_MAX - 0.5f; };
    for (auto& v : X) v = rnd();
    for (auto& v : Wt) v = rnd() * 0.3f;
    for (auto& v : b) v = rnd() * 0.2f;
    for (auto& v : R) v = rnd();
    for (int i = 0; i < NC; i++) { gam[i] = 1.f + 0.002f * i; bet[i] = 0.001f * i; }
    // CPU reference (double)
    std::vector<double> ref(ny); std::vector<double> row(NC);
    for (int m = 0; m < M; m++) {
        double s = 0, q = 0;
        for (int n = 0; n < NC; n++) {
            double acc = 0; for (int k = 0; k < K; k++) acc += (double)X[(size_t)m * K + k] * Wt[(size_t)k * NC + n];
            double v = acc + b[n]; v = 0.5 * v * (1 + erf(v / sqrt(2.0))) + R[(size_t)m * NC + n];
            row[n] = v; s += v;
        }
        double mean = s / NC; for (int n = 0; n < NC; n++) q += (row[n] - mean) * (row[n] - mean);
        double inv = 1 / sqrt(q / NC + EPS);
        for (int n = 0; n < NC; n++) ref[(size_t)m * NC + n] = (row[n] - mean) * inv * gam[n] + bet[n];
    }
    float *dX, *dW, *db, *dR, *dg, *dbe, *T1, *T2, *T3, *T4, *dO;
    CK(cudaMalloc(&dX, nx * 4)); CK(cudaMalloc(&dW, nw * 4)); CK(cudaMalloc(&db, NC * 4)); CK(cudaMalloc(&dR, by));
    CK(cudaMalloc(&dg, NC * 4)); CK(cudaMalloc(&dbe, NC * 4));
    CK(cudaMalloc(&T1, by)); CK(cudaMalloc(&T2, by)); CK(cudaMalloc(&T3, by)); CK(cudaMalloc(&T4, by)); CK(cudaMalloc(&dO, by));
    CK(cudaMemcpy(dX, X.data(), nx * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dW, Wt.data(), nw * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(db, b.data(), NC * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dR, R.data(), by, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dg, gam.data(), NC * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dbe, bet.data(), NC * 4, cudaMemcpyHostToDevice));
    cudaEvent_t ea, eb; CK(cudaEventCreate(&ea)); CK(cudaEventCreate(&eb));
    const int gG = M / BM, eT = 256, eG = (int)((ny + eT - 1) / eT);
    const double flops = 2.0 * M * K * NC;
    const double inMB = (nx + nw) * 4.0, Y = (double)by;
    printf("out = LayerNorm(GELU(X[%d x %d] * W[%d x %d] + b) + R)   intermediate tensor = %.1f MB\n", M, K, K, NC, Y / 1e6);
    bool ok = true; std::vector<float> out(ny);
    auto run = [&](const char* name, int kernels, double hbm, auto launch) {
        CK(cudaMemset(dO, 0, by));
        launch(); CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
        const int reps = 20;
        CK(cudaEventRecord(ea)); for (int i = 0; i < reps; i++) launch(); CK(cudaEventRecord(eb)); CK(cudaEventSynchronize(eb));
        float ms; CK(cudaEventElapsedTime(&ms, ea, eb)); ms /= reps;
        CK(cudaMemcpy(out.data(), dO, by, cudaMemcpyDeviceToHost));
        double worst = 0; for (size_t i = 0; i < ny; i++) worst = fmax(worst, fabs(out[i] - ref[i]));
        bool pass = worst < 2e-3; ok &= pass;
        printf("%-26s %d kernel(s)  HBM %6.1f MB  %7.3f ms  %6.1f GFLOP/s  %6.1f GB/s  %s (max abs err %.1e)\n",
               name, kernels, hbm / 1e6, ms, flops / ms / 1e6, hbm / ms / 1e6, pass ? "PASS" : "FAIL", worst);
    };
    // HBM bytes (ideal, compulsory): inputs X,W once; R once; each Y-sized tensor write/read counted
    run("V1 unfused chain", 5, inMB + Y /*T1 w*/ + 2 * Y /*T1 r,T2 w*/ + 2 * Y /*T3*/ + 3 * Y /*T3 r,R r,T4 w*/ + 2 * Y /*T4 r,out w*/, [&] {
        gemm_rows<EPI_NONE><<<gG, NC>>>(dX, dW, db, dR, dg, dbe, T1);
        k_bias<<<eG, eT>>>(T1, db, T2, ny);
        k_gelu<<<eG, eT>>>(T2, T3, ny);
        k_add<<<eG, eT>>>(T3, dR, T4, ny);
        k_layernorm<<<M, NC>>>(T4, dg, dbe, dO); });
    run("V2 fused epilogue + LN", 2, inMB + Y /*R r*/ + Y /*Y w*/ + 2 * Y /*Y r,out w*/, [&] {
        gemm_rows<EPI_BGR><<<gG, NC>>>(dX, dW, db, dR, dg, dbe, T1);
        k_layernorm<<<M, NC>>>(T1, dg, dbe, dO); });
    run("V3 fully fused (+LN)", 1, inMB + Y /*R r*/ + Y /*out w*/, [&] {
        gemm_rows<EPI_FULL><<<gG, NC>>>(dX, dW, db, dR, dg, dbe, dO); });
    for (float* p : {dX, dW, db, dR, dg, dbe, T1, T2, T3, T4, dO}) CK(cudaFree(p));
    printf(ok ? "ALL PASS\n" : "SOME FAILED\n");
    return ok ? 0 : 1;
}
