// 022 - BatchNorm, InstanceNorm, LayerNorm, GroupNorm and RMSNorm on an NCHW tensor.
// Every norm is the same two-step kernel: (1) a block-level reduction of sum and sum-of-squares
// (per-thread partials -> warp shuffle -> shared memory), (2) normalise + per-channel affine.
// They differ ONLY in which elements a block reduces over:
//   BatchNorm    : one block per channel c, over (N,H,W)  -> N strided segments of H*W floats
//   InstanceNorm : one block per (n,c),     over (H,W)    -> 1 contiguous segment of H*W
//   LayerNorm    : one block per n,         over (C,H,W)  -> 1 contiguous segment of C*H*W
//   GroupNorm    : one block per (n,g),     over (C/G,H,W)-> 1 contiguous segment of (C/G)*H*W
//   RMSNorm      : like LayerNorm, but y = x / sqrt(mean(x^2)+eps) (no mean subtraction)
// Address of x[n][c][h][w] in NCHW = ((n*C + c)*H + h)*W + w.
// Build/run: nvcc -O2 -std=c++17 -arch=native -o norms norms.cu && ./norms
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <cuda_runtime.h>

#define CK(call) do { cudaError_t err_ = (call); if (err_ != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(err_), __FILE__, __LINE__); exit(1);} } while (0)

constexpr int N = 8, C = 32, H = 16, W = 16, HW = H * W, G = 8;
constexpr int THREADS = 256;
constexpr float EPS = 1e-5f;

// A "group" = the elements one block normalises together:
// nseg segments of seglen contiguous floats, segment s starts at base + s*stride.

__device__ __forceinline__ float2 block_sum2(float s, float q) {     // returns (sum, sumsq) to all threads
    __shared__ float2 part[THREADS / 32];
    for (int o = 16; o > 0; o >>= 1) { s += __shfl_xor_sync(0xffffffffu, s, o); q += __shfl_xor_sync(0xffffffffu, q, o); }
    int lane = threadIdx.x % 32, w = threadIdx.x / 32;
    if (lane == 0) part[w] = make_float2(s, q);
    __syncthreads();
    if (w == 0) {
        float2 p = lane < THREADS / 32 ? part[lane] : make_float2(0.f, 0.f);
        for (int o = 16; o > 0; o >>= 1) { p.x += __shfl_xor_sync(0xffffffffu, p.x, o); p.y += __shfl_xor_sync(0xffffffffu, p.y, o); }
        if (lane == 0) part[0] = p;
    }
    __syncthreads();
    return part[0];
}

// mode: 0 BN, 1 IN, 2 LN, 3 GN, 4 RMS. base(g) computed per mode.
__global__ void norm_kernel(const float* __restrict__ x, float* __restrict__ y, const float* gamma, const float* beta,
                            int mode, int nseg, int seglen, long stride) {
    int g = blockIdx.x;
    long base;
    switch (mode) {
        case 0:  base = (long)g * HW; break;                       // channel c = g, segment n at +n*C*HW
        case 1:  base = (long)g * HW; break;                       // (n,c) = g -> contiguous plane
        case 3:  base = (long)g * (C / G) * HW; break;             // (n,grp)
        default: base = (long)g * C * HW; break;                   // LN / RMS: sample n
    }
    const int total = nseg * seglen;
    float s = 0.f, q = 0.f;
    for (int i = threadIdx.x; i < total; i += blockDim.x) {        // step 1: HBM -> registers, partial sums
        float v = x[base + (long)(i / seglen) * stride + i % seglen];
        s += v; q += v * v;
    }
    float2 r = block_sum2(s, q);                                   // warp shuffle + shared memory
    float mean = r.x / total;
    float var  = fmaxf(r.y / total - mean * mean, 0.f);
    float inv  = rsqrtf((mode == 4 ? r.y / total : var) + EPS);
    if (mode == 4) mean = 0.f;
    for (int i = threadIdx.x; i < total; i += blockDim.x) {        // step 2: normalise + affine
        long a = base + (long)(i / seglen) * stride + i % seglen;
        int c = (int)((a / HW) % C);
        y[a] = (x[a] - mean) * inv * gamma[c] + beta[c];
    }
}

int main() {
    const long n = (long)N * C * HW; const size_t bytes = n * sizeof(float);
    std::vector<float> h(n), gam(C), bet(C);
    srand(22);
    for (long i = 0; i < n; i++) {                                 // per-channel offset makes BN != IN != LN
        int c = (i / HW) % C;
        h[i] = 3.f + 0.2f * c + 2.f * (rand() / (float)RAND_MAX - 0.5f);
    }
    for (int c = 0; c < C; c++) { gam[c] = 1.f + 0.01f * c; bet[c] = 0.05f * c - 0.5f; }
    struct Cfg { const char* name; int mode, blocks, nseg, seglen; long stride; };
    const Cfg cfgs[] = {
        {"BatchNorm    (per c over N,H,W)",   0, C,     N, HW,            (long)C * HW},
        {"InstanceNorm (per n,c over H,W)",   1, N * C, 1, HW,            0},
        {"LayerNorm    (per n over C,H,W)",   2, N,     1, C * HW,        0},
        {"GroupNorm G=8 (per n,g)",           3, N * G, 1, (C / G) * HW,  0},
        {"RMSNorm      (per n over C,H,W)",   4, N,     1, C * HW,        0},
    };
    float *dx, *dy, *dg, *db;
    CK(cudaMalloc(&dx, bytes)); CK(cudaMalloc(&dy, bytes)); CK(cudaMalloc(&dg, C * 4)); CK(cudaMalloc(&db, C * 4));
    CK(cudaMemcpy(dx, h.data(), bytes, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dg, gam.data(), C * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(db, bet.data(), C * 4, cudaMemcpyHostToDevice));
    cudaEvent_t ea, eb; CK(cudaEventCreate(&ea)); CK(cudaEventCreate(&eb));
    printf("NCHW tensor N=%d C=%d H=%d W=%d (%ld floats, %.0f KB)\n", N, C, H, W, n, bytes / 1024.0);
    bool ok = true; std::vector<float> out(n);
    for (const Cfg& k : cfgs) {
        auto launch = [&] { norm_kernel<<<k.blocks, THREADS>>>(dx, dy, dg, db, k.mode, k.nseg, k.seglen, k.stride); };
        launch(); CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
        const int reps = 200;
        CK(cudaEventRecord(ea)); for (int i = 0; i < reps; i++) launch(); CK(cudaEventRecord(eb)); CK(cudaEventSynchronize(eb));
        float ms; CK(cudaEventElapsedTime(&ms, ea, eb)); ms /= reps;
        CK(cudaMemcpy(out.data(), dy, bytes, cudaMemcpyDeviceToHost));
        // CPU reference (double, two-pass mean/var) using the same grouping
        double worst = 0;
        for (int g = 0; g < k.blocks; g++) {
            long base = k.mode <= 1 ? (long)g * HW : k.mode == 3 ? (long)g * (C / G) * HW : (long)g * C * HW;
            long tot = (long)k.nseg * k.seglen; double s = 0, q = 0;
            auto addr = [&](long i) { return base + (i / k.seglen) * k.stride + i % k.seglen; };
            for (long i = 0; i < tot; i++) s += h[addr(i)];
            double mean = s / tot;
            for (long i = 0; i < tot; i++) { double d = h[addr(i)] - (k.mode == 4 ? 0 : mean); q += d * d; }
            double inv = 1.0 / sqrt(q / tot + EPS); if (k.mode == 4) mean = 0;
            for (long i = 0; i < tot; i++) { long a = addr(i); int c = (a / HW) % C;
                double ref = (h[a] - mean) * inv * gam[c] + bet[c]; worst = fmax(worst, fabs(ref - out[a])); }
        }
        bool pass = worst < 2e-3; ok &= pass;
        printf("%-34s blocks=%3d elems/block=%5d  %7.4f ms  %6.1f GB/s  %s (max abs err %.1e)\n", k.name, k.blocks,
               k.nseg * k.seglen, ms, 3.0 * bytes / ms / 1e6, pass ? "PASS" : "FAIL", worst);
    }
    CK(cudaFree(dx)); CK(cudaFree(dy)); CK(cudaFree(dg)); CK(cudaFree(db));
    printf(ok ? "ALL PASS\n" : "SOME FAILED\n");
    return ok ? 0 : 1;
}
