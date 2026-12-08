// 021 - Online softmax: row softmax three ways.
//   A) 3-pass safe softmax : kernel 1 = row max, kernel 2 = sum exp(x-max), kernel 3 = normalise
//   B) 2-pass online       : kernel 1 = running (m,d) with d = d*exp(m_old-m_new)+exp(x-m_new),
//                            kernel 2 = normalise
//   C) 1-pass fused        : one block per row, the row lives in registers, (m,d) pairs are merged
//                            across lanes with warp shuffles and across warps in shared memory.
// HBM traffic per element: A = 3 reads + 1 write, B = 2 reads + 1 write, C = 1 read + 1 write.
// Build/run: nvcc -O2 -std=c++17 -arch=native -o online_softmax online_softmax.cu && ./online_softmax
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <cuda_runtime.h>

#define CK(call) do { cudaError_t err_ = (call); if (err_ != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(err_), __FILE__, __LINE__); exit(1);} } while (0)

constexpr int ROWS = 16384, COLS = 1024;     // 64 MB of logits: bigger than L2, so passes really hit HBM
constexpr int WARPS_PER_BLOCK = 8;           // variants A/B: one warp per row
constexpr int FUSED_THREADS = 256;           // variant C: one block per row, 4 floats per thread

struct MD { float m, d; };
__device__ __forceinline__ MD md_merge(MD a, MD b) {      // the online-softmax merge rule
    float m = fmaxf(a.m, b.m);
    return { m, a.d * __expf(a.m - m) + b.d * __expf(b.m - m) };
}
__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ MD warp_md(MD v) {
    for (int o = 16; o > 0; o >>= 1) {
        MD w{ __shfl_xor_sync(0xffffffffu, v.m, o), __shfl_xor_sync(0xffffffffu, v.d, o) };
        v = md_merge(v, w);
    }
    return v;
}

// ---------- A: three passes ----------
__global__ void k_rowmax(const float* x, float* mx, int rows, int cols) {
    int row = blockIdx.x * WARPS_PER_BLOCK + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (row >= rows) return;
    const float* r = x + (size_t)row * cols;
    float m = -INFINITY;
    for (int j = lane; j < cols; j += 32) m = fmaxf(m, r[j]);          // pass 1 over HBM
    m = warp_max(m);
    if (lane == 0) mx[row] = m;
}
__global__ void k_rowsum(const float* x, const float* mx, float* den, int rows, int cols) {
    int row = blockIdx.x * WARPS_PER_BLOCK + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (row >= rows) return;
    const float* r = x + (size_t)row * cols;
    float m = mx[row], s = 0.f;
    for (int j = lane; j < cols; j += 32) s += __expf(r[j] - m);        // pass 2 over HBM
    s = warp_sum(s);
    if (lane == 0) den[row] = s;
}
__global__ void k_normalise(const float* x, const float* mx, const float* den, float* y, int rows, int cols) {
    int row = blockIdx.x * WARPS_PER_BLOCK + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (row >= rows) return;
    const float* r = x + (size_t)row * cols;
    float m = mx[row], inv = 1.f / den[row];
    for (int j = lane; j < cols; j += 32) y[(size_t)row * cols + j] = __expf(r[j] - m) * inv;   // last pass
}
// ---------- B: online (m,d) in one pass, then normalise ----------
__global__ void k_online_stats(const float* x, float* mx, float* den, int rows, int cols) {
    int row = blockIdx.x * WARPS_PER_BLOCK + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (row >= rows) return;
    const float* r = x + (size_t)row * cols;
    float m = -INFINITY, d = 0.f;
    for (int j = lane; j < cols; j += 32) {
        float v = r[j], mn = fmaxf(m, v);
        d = d * __expf(m - mn) + __expf(v - mn);                        // rescale old sum, add new term
        m = mn;
    }
    MD t = warp_md({m, d});
    if (lane == 0) { mx[row] = t.m; den[row] = t.d; }
}
// ---------- C: one block per row, row kept in registers ----------
__global__ void k_fused(const float* x, float* y, int cols) {
    __shared__ MD part[FUSED_THREADS / 32];
    __shared__ MD total;
    const float4* r4 = reinterpret_cast<const float4*>(x + (size_t)blockIdx.x * cols);
    float4 v = r4[threadIdx.x];                                       // the only HBM read: 4 logits -> registers
    float m = fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w));
    float d = __expf(v.x - m) + __expf(v.y - m) + __expf(v.z - m) + __expf(v.w - m);
    MD t = warp_md({m, d});                                           // merge 32 lanes
    int lane = threadIdx.x % 32, w = threadIdx.x / 32;
    if (lane == 0) part[w] = t;
    __syncthreads();
    if (w == 0) {
        // idle lanes get (m of warp 0, d = 0): finite m and zero weight, so no exp(-inf - -inf) = NaN
        MD p = lane < FUSED_THREADS / 32 ? part[lane] : MD{part[0].m, 0.f};
        p = warp_md(p);
        if (lane == 0) total = p;
    }
    __syncthreads();
    float mm = total.m, inv = 1.f / total.d;
    float4 o = { __expf(v.x - mm) * inv, __expf(v.y - mm) * inv, __expf(v.z - mm) * inv, __expf(v.w - mm) * inv };
    reinterpret_cast<float4*>(y + (size_t)blockIdx.x * cols)[threadIdx.x] = o;
}

static bool check(const char* name, const std::vector<float>& g, const std::vector<double>& ref) {
    double worst = 0; for (size_t i = 0; i < g.size(); i++) worst = fmax(worst, fabs(g[i] - ref[i]) / (ref[i] + 1e-6));
    bool ok = worst < 1e-3;
    printf("%s %-28s max rel err %.2e\n", ok ? "PASS" : "FAIL", name, worst);
    return ok;
}

int main() {
    static_assert(COLS == FUSED_THREADS * 4, "fused variant keeps 4 logits per thread");
    const size_t n = (size_t)ROWS * COLS, bytes = n * sizeof(float);
    std::vector<float> h(n);
    srand(21);
    for (auto& v : h) v = (rand() / (float)RAND_MAX) * 16.f - 8.f;   // logits in [-8, 8]
    h[5] = 30.f;                                                       // a large logit: exp(30) overflows nothing in safe softmax
    // CPU reference in double
    std::vector<double> ref(n);
    for (int r = 0; r < ROWS; r++) {
        const float* x = &h[(size_t)r * COLS]; double m = -1e300, s = 0;
        for (int j = 0; j < COLS; j++) m = fmax(m, x[j]);
        for (int j = 0; j < COLS; j++) s += exp(x[j] - m);
        for (int j = 0; j < COLS; j++) ref[(size_t)r * COLS + j] = exp(x[j] - m) / s;
    }
    float *dx, *dy, *dm, *dd;
    CK(cudaMalloc(&dx, bytes)); CK(cudaMalloc(&dy, bytes));
    CK(cudaMalloc(&dm, ROWS * sizeof(float))); CK(cudaMalloc(&dd, ROWS * sizeof(float)));
    CK(cudaMemcpy(dx, h.data(), bytes, cudaMemcpyHostToDevice));
    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    const int gridW = ROWS / WARPS_PER_BLOCK, blk = WARPS_PER_BLOCK * 32;
    std::vector<float> out(n); bool ok = true;
    printf("softmax over %d rows x %d cols (%.0f MB of logits)\n", ROWS, COLS, bytes / 1e6);

    auto run = [&](const char* name, int passes, auto launch) {
        CK(cudaMemset(dy, 0, bytes));
        launch(); CK(cudaGetLastError()); CK(cudaDeviceSynchronize());       // warm-up
        const int reps = 20;
        CK(cudaEventRecord(a));
        for (int i = 0; i < reps; i++) launch();
        CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
        float ms; CK(cudaEventElapsedTime(&ms, a, b)); ms /= reps;
        double moved = (double)bytes * (passes + 1);                         // `passes` reads + 1 write
        printf("%-28s %d HBM read pass(es) + 1 write  %7.3f ms  %7.1f GB/s effective\n", name, passes, ms, moved / ms / 1e6);
        CK(cudaMemcpy(out.data(), dy, bytes, cudaMemcpyDeviceToHost));
        ok &= check(name, out, ref);
    };
    run("A 3-pass safe softmax", 3, [&] {
        k_rowmax<<<gridW, blk>>>(dx, dm, ROWS, COLS);
        k_rowsum<<<gridW, blk>>>(dx, dm, dd, ROWS, COLS);
        k_normalise<<<gridW, blk>>>(dx, dm, dd, dy, ROWS, COLS); });
    run("B 2-pass online softmax", 2, [&] {
        k_online_stats<<<gridW, blk>>>(dx, dm, dd, ROWS, COLS);
        k_normalise<<<gridW, blk>>>(dx, dm, dd, dy, ROWS, COLS); });
    run("C 1-pass block/row shuffle", 1, [&] { k_fused<<<ROWS, FUSED_THREADS>>>(dx, dy, COLS); });

    CK(cudaFree(dx)); CK(cudaFree(dy)); CK(cudaFree(dm)); CK(cudaFree(dd));
    printf(ok ? "ALL PASS\n" : "SOME FAILED\n");
    return ok ? 0 : 1;
}
