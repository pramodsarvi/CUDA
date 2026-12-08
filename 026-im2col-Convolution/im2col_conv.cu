// 026 - Convolution as GEMM: direct vs im2col + tiled GEMM vs implicit GEMM
//
// conv2d, NCHW, stride 1, zero padding 1, 3x3 filters:
//   y[n][k][oh][ow] = sum_{c,kh,kw} w[k][c][kh][kw] * x[n][c][oh+kh-1][ow+kw-1]
// (a) direct   : one thread per output, loops over C*3*3 (reads x and w straight from global/L1)
// (b) im2col   : kernel 1 unrolls every receptive field into a column of
//                cols[C*KH*KW][N*OH*OW] in HBM (9x the input size!), then kernel 2 is a
//                16x16 shared-memory tiled GEMM  W[K x C*9] * cols[C*9 x N*OH*OW]
// (c) implicit : the same tiled GEMM, but the B-tile loader computes the im2col index on the
//                fly from (row r, column p) and reads x directly - no materialised matrix
//
// Build: nvcc -O2 -std=c++17 -arch=native -o im2col_conv im2col_conv.cu
// Run  : ./im2col_conv
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <cuda_runtime.h>

#define CK(call) do { cudaError_t err_ = (call); if (err_ != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(err_), __FILE__, __LINE__); exit(1); } } while (0)

constexpr int NB = 4, C = 64, H = 56, W = 56, KO = 128, KH = 3, KW = 3, PAD = 1;
constexpr int OH = H, OW = W;                      // stride 1, pad 1
constexpr int KDIM = C * KH * KW;                  // 576  = GEMM reduction dim
constexpr int P = NB * OH * OW;                    // 12544 = GEMM columns
constexpr int T = 16;                              // GEMM tile

__global__ void conv_direct(const float* x, const float* w, float* y) {
    int ow = blockIdx.x * 16 + threadIdx.x, oh = blockIdx.y * 16 + threadIdx.y;
    int k = blockIdx.z % KO, n = blockIdx.z / KO;
    if (oh >= OH || ow >= OW) return;
    float s = 0.f;
    for (int c = 0; c < C; c++)
        for (int kh = 0; kh < KH; kh++) {
            int ih = oh + kh - PAD; if (ih < 0 || ih >= H) continue;
            for (int kw = 0; kw < KW; kw++) {
                int iw = ow + kw - PAD; if (iw < 0 || iw >= W) continue;
                s += w[((k * C + c) * KH + kh) * KW + kw] * x[((size_t)(n * C + c) * H + ih) * W + iw];
            }
        }
    y[((size_t)(n * KO + k) * OH + oh) * OW + ow] = s;
}

// value of the virtual im2col matrix at (row r, column p)
__device__ __forceinline__ float im2col_at(const float* x, int r, int p) {
    int c = r / (KH * KW), kh = (r / KW) % KH, kw = r % KW;
    int n = p / (OH * OW), oh = (p / OW) % OH, ow = p % OW;
    int ih = oh + kh - PAD, iw = ow + kw - PAD;
    return (ih >= 0 && ih < H && iw >= 0 && iw < W) ? x[((size_t)(n * C + c) * H + ih) * W + iw] : 0.f;
}
// (b) step 1: materialise cols[KDIM][P]; one thread per element, consecutive threads = consecutive p
__global__ void im2col(const float* x, float* cols) {
    size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= (size_t)KDIM * P) return;
    int r = (int)(e / P), p = (int)(e % P);
    cols[e] = im2col_at(x, r, p);
}
// out[k][p] = sum_r W[k][r] * B[r][p], written into NCHW y. IMPLICIT=true reads B from x on the fly.
template <bool IMPLICIT>
__global__ void gemm_conv(const float* Wm, const float* B, const float* x, float* y) {
    __shared__ float As[T][T + 1], Bs[T][T + 1];
    int tx = threadIdx.x, ty = threadIdx.y;
    int k = blockIdx.y * T + ty, p = blockIdx.x * T + tx;
    float acc = 0.f;
    for (int r0 = 0; r0 < KDIM; r0 += T) {
        As[ty][tx] = Wm[(size_t)k * KDIM + r0 + tx];                          // filter tile
        Bs[ty][tx] = IMPLICIT ? im2col_at(x, r0 + ty, p)                       // computed index
                              : B[(size_t)(r0 + ty) * P + p];                  // materialised column
        __syncthreads();
#pragma unroll
        for (int u = 0; u < T; u++) acc += As[ty][u] * Bs[u][tx];
        __syncthreads();
    }
    int n = p / (OH * OW), q = p % (OH * OW);
    y[((size_t)n * KO + k) * OH * OW + q] = acc;
}

static bool check(const char* nm, const std::vector<float>& a, const std::vector<float>& r) {
    double mx = 0; for (size_t i = 0; i < a.size(); i++) mx = fmax(mx, fabs((double)a[i] - r[i]));
    bool ok = mx < 1e-3; printf("%s %-9s max|gpu-cpu| = %.2e\n", ok ? "PASS" : "FAIL", nm, mx); return ok;
}

int main() {
    const size_t nx = (size_t)NB * C * H * W, nw = (size_t)KO * KDIM, ny = (size_t)NB * KO * OH * OW, ncol = (size_t)KDIM * P;
    std::vector<float> hx(nx), hw(nw), ref(ny), out(ny);
    srand(3);
    for (auto& v : hx) v = rand() / (float)RAND_MAX * 2 - 1;
    for (auto& v : hw) v = (rand() / (float)RAND_MAX * 2 - 1) * 0.1f;
    printf("conv2d N=%d C=%d %dx%d -> K=%d, 3x3, pad 1.  GEMM: [%d x %d] x [%d x %d]\n", NB, C, H, W, KO, KO, KDIM, KDIM, P);
    printf("input %.2f MB, im2col matrix %.2f MB (%.1fx blow-up)\n", nx * 4 / 1e6, ncol * 4 / 1e6, (double)ncol / nx);
    for (int n = 0; n < NB; n++) for (int k = 0; k < KO; k++) for (int oh = 0; oh < OH; oh++) for (int ow = 0; ow < OW; ow++) {
        double s = 0;
        for (int c = 0; c < C; c++) for (int kh = 0; kh < KH; kh++) for (int kw = 0; kw < KW; kw++) {
            int ih = oh + kh - PAD, iw = ow + kw - PAD; if (ih < 0 || ih >= H || iw < 0 || iw >= W) continue;
            s += (double)hw[((k * C + c) * KH + kh) * KW + kw] * hx[((size_t)(n * C + c) * H + ih) * W + iw]; }
        ref[((size_t)(n * KO + k) * OH + oh) * OW + ow] = (float)s; }

    float *x, *w, *y, *cols;
    CK(cudaMalloc(&x, nx * 4)); CK(cudaMalloc(&w, nw * 4)); CK(cudaMalloc(&y, ny * 4)); CK(cudaMalloc(&cols, ncol * 4));
    CK(cudaMemcpy(x, hx.data(), nx * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(w, hw.data(), nw * 4, cudaMemcpyHostToDevice));
    cudaEvent_t t0, t1; CK(cudaEventCreate(&t0)); CK(cudaEventCreate(&t1));
    auto timeit = [&](auto fn) { fn(); CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
        const int it = 20; CK(cudaEventRecord(t0)); for (int r = 0; r < it; r++) fn();
        CK(cudaEventRecord(t1)); CK(cudaEventSynchronize(t1)); float ms; CK(cudaEventElapsedTime(&ms, t0, t1)); return ms / it; };
    const double flop = 2.0 * KO * KDIM * P;
    bool ok = true;
    auto run = [&](const char* nm, auto fn, double bytes) {
        CK(cudaMemset(y, 0, ny * 4)); float ms = timeit(fn);
        CK(cudaMemcpy(out.data(), y, ny * 4, cudaMemcpyDeviceToHost)); ok &= check(nm, out, ref);
        printf("  %-9s %7.3f ms  %7.1f GFLOP/s  ~%6.1f MB compulsory HBM  %6.1f GB/s\n", nm, ms, flop / ms / 1e6, bytes / 1e6, bytes / ms / 1e6);
        return ms;
    };
    const double b_direct = 4.0 * (nx + nw + ny), b_im2col = 4.0 * (nx + 2.0 * ncol + nw + ny);
    run("direct", [&] { conv_direct<<<dim3((OW + 15) / 16, (OH + 15) / 16, NB * KO), dim3(16, 16)>>>(x, w, y); }, b_direct);
    float ms_i = timeit([&] { im2col<<<(unsigned)((ncol + 255) / 256), 256>>>(x, cols); });
    printf("  im2col kernel alone %7.3f ms  (%.1f GB/s writing %.1f MB)\n", ms_i, 4.0 * ncol / ms_i / 1e6, 4.0 * ncol / 1e6);
    run("im2col+GEMM", [&] { im2col<<<(unsigned)((ncol + 255) / 256), 256>>>(x, cols);
                              gemm_conv<false><<<dim3(P / T, KO / T), dim3(T, T)>>>(w, cols, x, y); }, b_im2col);
    run("implicit", [&] { gemm_conv<true><<<dim3(P / T, KO / T), dim3(T, T)>>>(w, nullptr, x, y); }, b_direct);
    CK(cudaFree(x)); CK(cudaFree(w)); CK(cudaFree(y)); CK(cudaFree(cols));
    printf(ok ? "ALL PASS\n" : "SOME FAILED\n");
    return ok ? 0 : 1;
}
