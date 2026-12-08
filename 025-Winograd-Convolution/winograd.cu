// 025 - Winograd F(2x2, 3x3) convolution vs direct convolution
//
// "Convolution" here is the CNN kind (cross-correlation, valid padding, stride 1):
//   y[k][i][j] = sum_c sum_{u,v<3} x[c][i+u][j+v] * g[k][c][u][v]
// Winograd computes each 2x2 output tile from a 4x4 input tile (tiles overlap by 2):
//   U = G g G^T   (4x4, filter transform, precomputed once by its own kernel)
//   V = B^T d B   (4x4, input transform, done in registers)
//   M = sum_c U .* V   (16 multiplies per channel instead of 2*2*9 = 36)
//   Y = A^T M A   (2x2 output, inverse transform)
// Variants: single channel (4096x4096 image) and multi channel (C=K=64, 128x128 output).
//
// Build: nvcc -O2 -std=c++17 -arch=native -o winograd winograd.cu
// Run  : ./winograd
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <cuda_runtime.h>

#define CK(call) do { cudaError_t err_ = (call); if (err_ != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(err_), __FILE__, __LINE__); exit(1); } } while (0)

// ---- transforms (the actual F(2x2,3x3) matrices) ----
//      B^T = [1  0 -1  0]     G = [ 1    0    0 ]     A^T = [1 1  1  0]
//            [0  1  1  0]         [1/2  1/2  1/2]           [0 1 -1 -1]
//            [0 -1  1  0]         [1/2 -1/2  1/2]
//            [0  1  0 -1]         [ 0    0    1 ]
__host__ __device__ inline void filter_tf(const float g[9], float U[16]) {   // U = G g G^T
    float t[4][3];
    for (int v = 0; v < 3; v++) {
        float g0 = g[v], g1 = g[3 + v], g2 = g[6 + v];
        t[0][v] = g0; t[1][v] = 0.5f * (g0 + g1 + g2); t[2][v] = 0.5f * (g0 - g1 + g2); t[3][v] = g2;
    }
    for (int r = 0; r < 4; r++) {
        U[r * 4 + 0] = t[r][0]; U[r * 4 + 1] = 0.5f * (t[r][0] + t[r][1] + t[r][2]);
        U[r * 4 + 2] = 0.5f * (t[r][0] - t[r][1] + t[r][2]); U[r * 4 + 3] = t[r][2];
    }
}
__device__ inline void input_tf(const float d[16], float V[16]) {           // V = B^T d B
    float t[16];
    for (int c = 0; c < 4; c++) {
        t[0 * 4 + c] = d[0 * 4 + c] - d[2 * 4 + c]; t[1 * 4 + c] = d[1 * 4 + c] + d[2 * 4 + c];
        t[2 * 4 + c] = d[2 * 4 + c] - d[1 * 4 + c]; t[3 * 4 + c] = d[1 * 4 + c] - d[3 * 4 + c];
    }
    for (int r = 0; r < 4; r++) {
        V[r * 4 + 0] = t[r * 4 + 0] - t[r * 4 + 2]; V[r * 4 + 1] = t[r * 4 + 1] + t[r * 4 + 2];
        V[r * 4 + 2] = t[r * 4 + 2] - t[r * 4 + 1]; V[r * 4 + 3] = t[r * 4 + 1] - t[r * 4 + 3];
    }
}
__device__ inline void output_tf(const float M[16], float Y[4]) {           // Y = A^T M A
    float t[2][4];
    for (int c = 0; c < 4; c++) { t[0][c] = M[c] + M[4 + c] + M[8 + c]; t[1][c] = M[4 + c] - M[8 + c] - M[12 + c]; }
    for (int r = 0; r < 2; r++) { Y[r * 2 + 0] = t[r][0] + t[r][1] + t[r][2]; Y[r * 2 + 1] = t[r][1] - t[r][2] - t[r][3]; }
}

// ---------------- single channel ----------------
constexpr int H1 = 4098, W1 = 4098, OH1 = H1 - 2, OW1 = W1 - 2;   // 4096 x 4096 output
__constant__ float c_g[9];
__constant__ float c_U[16];

__global__ void direct1(const float* x, float* y) {
    int j = blockIdx.x * 16 + threadIdx.x, i = blockIdx.y * 16 + threadIdx.y;
    if (i >= OH1 || j >= OW1) return;
    float s = 0.f;
#pragma unroll
    for (int u = 0; u < 3; u++)
#pragma unroll
        for (int v = 0; v < 3; v++) s += x[(size_t)(i + u) * W1 + j + v] * c_g[u * 3 + v];
    y[(size_t)i * OW1 + j] = s;
}
__global__ void filter_tf_kernel1(const float* g, float* U) { if (threadIdx.x == 0) filter_tf(g, U); }

// block = 16x16 threads = 16x16 tiles = 32x32 outputs; input patch 34x34 staged in shared memory
__global__ void wino1(const float* x, float* y) {
    __shared__ float patch[34][35];
    int tx = threadIdx.x, ty = threadIdx.y, ox = blockIdx.x * 32, oy = blockIdx.y * 32;
    for (int e = ty * 16 + tx; e < 34 * 34; e += 256) {
        int r = e / 34, c = e % 34, gi = oy + r, gj = ox + c;
        patch[r][c] = (gi < H1 && gj < W1) ? x[(size_t)gi * W1 + gj] : 0.f;
    }
    __syncthreads();
    float d[16], V[16], M[16], Y[4];
#pragma unroll
    for (int r = 0; r < 4; r++)
#pragma unroll
        for (int c = 0; c < 4; c++) d[r * 4 + c] = patch[2 * ty + r][2 * tx + c];   // overlap of 2
    input_tf(d, V);
#pragma unroll
    for (int e = 0; e < 16; e++) M[e] = c_U[e] * V[e];                              // 16 multiplies
    output_tf(M, Y);
    int i = oy + 2 * ty, j = ox + 2 * tx;
    if (i < OH1 && j < OW1) {
        y[(size_t)i * OW1 + j] = Y[0]; y[(size_t)i * OW1 + j + 1] = Y[1];
        y[(size_t)(i + 1) * OW1 + j] = Y[2]; y[(size_t)(i + 1) * OW1 + j + 1] = Y[3];
    }
}

// ---------------- multi channel ----------------
constexpr int C = 64, KO = 64, OH = 128, OW = 128, IH = OH + 2, IW = OW + 2;
constexpr int TPB = 8;     // 8x8 tiles per block (16x16 outputs)
constexpr int KB = 4;      // output channels per block

__global__ void directC(const float* x, const float* g, float* y) {
    int j = blockIdx.x * 16 + threadIdx.x, i = blockIdx.y * 16 + threadIdx.y, k = blockIdx.z;
    float s = 0.f;
    for (int c = 0; c < C; c++) {
        const float* xc = x + (size_t)c * IH * IW; const float* gk = g + ((size_t)k * C + c) * 9;
#pragma unroll
        for (int u = 0; u < 3; u++)
#pragma unroll
            for (int v = 0; v < 3; v++) s += xc[(i + u) * IW + j + v] * gk[u * 3 + v];
    }
    y[((size_t)k * OH + i) * OW + j] = s;
}
__global__ void filter_tfC(const float* g, float* U) {          // U[k][c][16], run once per filter set
    int kc = blockIdx.x * blockDim.x + threadIdx.x;
    if (kc < KO * C) filter_tf(g + (size_t)kc * 9, U + (size_t)kc * 16);
}
// block: 64 tiles (threadIdx.x) x KB output channels (threadIdx.y). Per input channel the 18x18 patch
// is loaded once, the 64 tiles are transformed ONCE (V shared by all KB output channels), then every
// thread does its 16-element product with U[k][c].
__global__ void winoC(const float* x, const float* U, float* y) {
    __shared__ float patch[18][19];
    __shared__ float Vs[16][TPB * TPB];
    int t = threadIdx.x, ky = threadIdx.y, tid = ky * 64 + t;
    int k = blockIdx.z * KB + ky, ox = blockIdx.x * 2 * TPB, oy = blockIdx.y * 2 * TPB;
    int tr = t / TPB, tc = t % TPB;
    float M[16];
#pragma unroll
    for (int e = 0; e < 16; e++) M[e] = 0.f;
    for (int c = 0; c < C; c++) {
        const float* xc = x + (size_t)c * IH * IW;
        for (int e = tid; e < 18 * 18; e += 64 * KB) { int r = e / 18, q = e % 18; patch[r][q] = xc[(oy + r) * IW + ox + q]; }
        __syncthreads();
        if (ky == 0) {
            float d[16], V[16];
#pragma unroll
            for (int r = 0; r < 4; r++)
#pragma unroll
                for (int q = 0; q < 4; q++) d[r * 4 + q] = patch[2 * tr + r][2 * tc + q];
            input_tf(d, V);
#pragma unroll
            for (int e = 0; e < 16; e++) Vs[e][t] = V[e];
        }
        __syncthreads();
        const float* u = U + ((size_t)k * C + c) * 16;
#pragma unroll
        for (int e = 0; e < 16; e++) M[e] += u[e] * Vs[e][t];
        __syncthreads();
    }
    float Y[4]; output_tf(M, Y);
    int i = oy + 2 * tr, j = ox + 2 * tc; float* yk = y + (size_t)k * OH * OW;
    yk[i * OW + j] = Y[0]; yk[i * OW + j + 1] = Y[1]; yk[(i + 1) * OW + j] = Y[2]; yk[(i + 1) * OW + j + 1] = Y[3];
}

static bool check(const char* nm, const std::vector<float>& a, const std::vector<float>& r, double tol) {
    double mx = 0; for (size_t i = 0; i < a.size(); i++) mx = fmax(mx, fabs((double)a[i] - r[i]));
    bool ok = mx < tol; printf("%s %-22s max|gpu-cpu| = %.2e\n", ok ? "PASS" : "FAIL", nm, mx); return ok;
}
static float frand() { return rand() / (float)RAND_MAX * 2 - 1; }

int main() {
    bool ok = true; srand(7);
    cudaEvent_t t0, t1; CK(cudaEventCreate(&t0)); CK(cudaEventCreate(&t1));
    auto timeit = [&](auto fn) { fn(); CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
        const int it = 20; CK(cudaEventRecord(t0)); for (int r = 0; r < it; r++) fn();
        CK(cudaEventRecord(t1)); CK(cudaEventSynchronize(t1)); float ms; CK(cudaEventElapsedTime(&ms, t0, t1)); return ms / it; };

    // ---- single channel ----
    {
        std::vector<float> hx((size_t)H1 * W1), hg(9), ref((size_t)OH1 * OW1), out(ref.size());
        for (auto& v : hx) v = frand(); for (auto& v : hg) v = frand();
        for (int i = 0; i < OH1; i++) for (int j = 0; j < OW1; j++) { double s = 0;
            for (int u = 0; u < 3; u++) for (int v = 0; v < 3; v++) s += (double)hx[(size_t)(i + u) * W1 + j + v] * hg[u * 3 + v];
            ref[(size_t)i * OW1 + j] = (float)s; }
        float *x, *y, *g, *U; CK(cudaMalloc(&x, hx.size() * 4)); CK(cudaMalloc(&y, ref.size() * 4));
        CK(cudaMalloc(&g, 36)); CK(cudaMalloc(&U, 64));
        CK(cudaMemcpy(x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(g, hg.data(), 36, cudaMemcpyHostToDevice));
        CK(cudaMemcpyToSymbol(c_g, hg.data(), 36));
        filter_tf_kernel1<<<1, 32>>>(g, U); CK(cudaGetLastError());               // precompute U = G g G^T
        CK(cudaMemcpyToSymbol(c_U, U, 64, 0, cudaMemcpyDeviceToDevice));
        float hU[16]; CK(cudaMemcpy(hU, U, 64, cudaMemcpyDeviceToHost));
        printf("Single channel %dx%d input, 3x3 filter -> %dx%d output\n  U = G g G^T =", H1, W1, OH1, OW1);
        for (int e = 0; e < 16; e++) printf("%s%7.3f", e % 4 ? " " : "\n   ", hU[e]); printf("\n");
        const double flop = 2.0 * 9 * OH1 * OW1, bytes = 4.0 * ((double)H1 * W1 + (double)OH1 * OW1);
        dim3 b(16, 16);
        float ms = timeit([&] { direct1<<<dim3((OW1 + 15) / 16, (OH1 + 15) / 16), b>>>(x, y); });
        CK(cudaMemcpy(out.data(), y, out.size() * 4, cudaMemcpyDeviceToHost)); ok &= check("direct 1ch", out, ref, 1e-4);
        printf("  direct   %7.3f ms  %7.1f GB/s  %7.1f GFLOP/s (direct-equivalent)\n", ms, bytes / ms / 1e6, flop / ms / 1e6);
        CK(cudaMemset(y, 0, out.size() * 4));
        ms = timeit([&] { wino1<<<dim3(OW1 / 32, OH1 / 32), b>>>(x, y); });
        CK(cudaMemcpy(out.data(), y, out.size() * 4, cudaMemcpyDeviceToHost)); ok &= check("winograd 1ch", out, ref, 1e-4);
        printf("  winograd %7.3f ms  %7.1f GB/s  %7.1f GFLOP/s (direct-equivalent)\n", ms, bytes / ms / 1e6, flop / ms / 1e6);
        CK(cudaFree(x)); CK(cudaFree(y)); CK(cudaFree(g)); CK(cudaFree(U));
    }
    // ---- multi channel ----
    {
        std::vector<float> hx((size_t)C * IH * IW), hg((size_t)KO * C * 9), ref((size_t)KO * OH * OW), out(ref.size());
        for (auto& v : hx) v = frand(); for (auto& v : hg) v = frand() * 0.2f;
        for (int k = 0; k < KO; k++) for (int i = 0; i < OH; i++) for (int j = 0; j < OW; j++) { double s = 0;
            for (int c = 0; c < C; c++) for (int u = 0; u < 3; u++) for (int v = 0; v < 3; v++)
                s += (double)hx[((size_t)c * IH + i + u) * IW + j + v] * hg[((size_t)k * C + c) * 9 + u * 3 + v];
            ref[((size_t)k * OH + i) * OW + j] = (float)s; }
        float *x, *y, *g, *U; CK(cudaMalloc(&x, hx.size() * 4)); CK(cudaMalloc(&y, ref.size() * 4));
        CK(cudaMalloc(&g, hg.size() * 4)); CK(cudaMalloc(&U, (size_t)KO * C * 16 * 4));
        CK(cudaMemcpy(x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(g, hg.data(), hg.size() * 4, cudaMemcpyHostToDevice));
        printf("Multi channel C=%d -> K=%d, %dx%d output\n", C, KO, OH, OW);
        const double flop = 2.0 * 9 * C * KO * OH * OW;
        float ms = timeit([&] { directC<<<dim3(OW / 16, OH / 16, KO), dim3(16, 16)>>>(x, g, y); });
        CK(cudaMemcpy(out.data(), y, out.size() * 4, cudaMemcpyDeviceToHost)); ok &= check("direct C=64,K=64", out, ref, 2e-3);
        printf("  direct   %7.3f ms  %7.1f GFLOP/s\n", ms, flop / ms / 1e6);
        float mf = timeit([&] { filter_tfC<<<(KO * C + 255) / 256, 256>>>(g, U); });
        printf("  filter transform (precomputed once) %7.3f ms\n", mf);
        CK(cudaMemset(y, 0, out.size() * 4));
        ms = timeit([&] { winoC<<<dim3(OW / (2 * TPB), OH / (2 * TPB), KO / KB), dim3(64, KB)>>>(x, U, y); });
        CK(cudaMemcpy(out.data(), y, out.size() * 4, cudaMemcpyDeviceToHost)); ok &= check("winograd C=64,K=64", out, ref, 2e-3);
        printf("  winograd %7.3f ms  %7.1f GFLOP/s (direct-equivalent; %.2fx fewer multiplies)\n", ms, flop / ms / 1e6, 36.0 / 16.0);
        CK(cudaFree(x)); CK(cudaFree(y)); CK(cudaFree(g)); CK(cudaFree(U));
    }
    printf(ok ? "ALL PASS\n" : "SOME FAILED\n");
    return ok ? 0 : 1;
}
