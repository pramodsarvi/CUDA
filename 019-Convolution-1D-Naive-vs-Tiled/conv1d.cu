// 019 — 1D convolution, four ways:
//   1) naive        : mask in global memory, each thread reads 2R+1 inputs from global
//   2) const mask   : same loads, but the mask lives in __constant__ (warp-wide broadcast)
//   3) tiled + halo : block loads its tile AND left/right halo into shared memory, __syncthreads
//   4) L1-halo      : shared tile holds only the interior; halo reads go to global (hit in L1/L2)
// Build: nvcc -O2 -std=c++17 -arch=native -o conv1d conv1d.cu      Run: ./conv1d
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <cuda_runtime.h>

#define CK(call) do { cudaError_t err_ = (call); if (err_ != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(err_), __FILE__, __LINE__); exit(1); } } while (0)

constexpr int R = 8;                 // radius -> 17 taps
constexpr int W = 2 * R + 1;
constexpr int BLOCK = 256;
__constant__ float c_mask[W];

__global__ void convNaive(const float* in, const float* mask, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float s = 0.f;
    for (int k = -R; k <= R; k++) { int j = i + k; if (j >= 0 && j < n) s += mask[k + R] * in[j]; }
    out[i] = s;
}
__global__ void convConst(const float* in, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float s = 0.f;
    for (int k = -R; k <= R; k++) { int j = i + k; if (j >= 0 && j < n) s += c_mask[k + R] * in[j]; }
    out[i] = s;
}
__global__ void convTiled(const float* in, float* out, int n) {
    __shared__ float tile[BLOCK + 2 * R];
    int tid = threadIdx.x, i = blockIdx.x * BLOCK + tid;
    tile[tid + R] = (i < n) ? in[i] : 0.f;                     // interior
    if (tid < R) {                                              // left halo (first R threads)
        int l = i - R; tile[tid] = (l >= 0 && l < n) ? in[l] : 0.f;
    }
    if (tid >= BLOCK - R) {                                     // right halo (last R threads)
        int r = i + R; tile[tid + 2 * R] = (r < n) ? in[r] : 0.f;
    }
    __syncthreads();
    if (i >= n) return;
    float s = 0.f;
    #pragma unroll
    for (int k = 0; k < W; k++) s += c_mask[k] * tile[tid + k];
    out[i] = s;
}
__global__ void convL1Halo(const float* in, float* out, int n) {
    __shared__ float tile[BLOCK];
    int tid = threadIdx.x, i = blockIdx.x * BLOCK + tid;
    tile[tid] = (i < n) ? in[i] : 0.f;                          // interior only
    __syncthreads();
    if (i >= n) return;
    float s = 0.f;
    #pragma unroll
    for (int k = -R; k <= R; k++) {
        int j = i + k, t = tid + k;
        float v;
        if (t >= 0 && t < BLOCK) v = tile[t];                   // inside the tile: shared
        else v = (j >= 0 && j < n) ? in[j] : 0.f;               // halo: global, served by L1/L2
        s += c_mask[k + R] * v;
    }
    out[i] = s;
}

int main() {
    const int N = 1 << 24;
    std::vector<float> h(N), mask(W), ref(N), g(N);
    srand(7);
    for (int i = 0; i < N; i++) h[i] = (rand() % 1000) / 100.f;
    float ms_ = 0; for (int k = 0; k < W; k++) { mask[k] = 1.f + (k < R ? k : W - 1 - k); ms_ += mask[k]; }
    for (int k = 0; k < W; k++) mask[k] /= ms_;               // triangular smoothing kernel
    for (int i = 0; i < N; i++) {                               // CPU reference, zero padding
        double s = 0; for (int k = -R; k <= R; k++) { int j = i + k; if (j >= 0 && j < N) s += mask[k + R] * h[j]; }
        ref[i] = (float)s;
    }
    float *din, *dout, *dmask;
    CK(cudaMalloc(&din, N * 4)); CK(cudaMalloc(&dout, N * 4)); CK(cudaMalloc(&dmask, W * 4));
    CK(cudaMemcpy(din, h.data(), N * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dmask, mask.data(), W * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpyToSymbol(c_mask, mask.data(), W * 4));
    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    int grid = (N + BLOCK - 1) / BLOCK;
    bool ok = true;
    printf("N = %d floats, R = %d (%d taps), block = %d, grid = %d\n", N, R, W, BLOCK, grid);
    auto run = [&](const char* name, auto launch) {
        launch(); CK(cudaGetLastError());
        CK(cudaEventRecord(a));
        const int REP = 20; for (int k = 0; k < REP; k++) launch();
        CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
        float ms; CK(cudaEventElapsedTime(&ms, a, b)); ms /= REP;
        CK(cudaMemcpy(g.data(), dout, N * 4, cudaMemcpyDeviceToHost));
        double maxErr = 0; for (int i = 0; i < N; i++) maxErr = fmax(maxErr, fabs(g[i] - ref[i]));
        double gbs = 2.0 * N * 4 / ms / 1e6, gfl = 2.0 * W * N / ms / 1e6;
        printf("%-22s %7.3f ms  %7.1f GB/s  %7.1f GFLOP/s\n", name, ms, gbs, gfl);
        bool p = maxErr < 1e-3; ok &= p;
        printf("%s %-22s (max abs err %.2e)\n", p ? "PASS" : "FAIL", name, maxErr);
        CK(cudaMemset(dout, 0, N * 4));
    };
    run("naive (global mask)", [&] { convNaive<<<grid, BLOCK>>>(din, dmask, dout, N); });
    run("naive + __constant__", [&] { convConst<<<grid, BLOCK>>>(din, dout, N); });
    run("tiled + smem halo", [&] { convTiled<<<grid, BLOCK>>>(din, dout, N); });
    run("tiled, halo via L1/L2", [&] { convL1Halo<<<grid, BLOCK>>>(din, dout, N); });
    printf("global loads issued per output: naive %d, tiled %.3f\n", W, (BLOCK + 2.0 * R) / BLOCK);
    CK(cudaFree(din)); CK(cudaFree(dout)); CK(cudaFree(dmask));
    printf(ok ? "ALL PASS\n" : "SOME FAILED\n");
    return ok ? 0 : 1;
}
