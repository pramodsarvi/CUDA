// 018 — Prefix scan: Hillis-Steele (inclusive, O(n log n) work) vs Blelloch
// (exclusive, work-efficient O(n), with and without CONFLICT_FREE_OFFSET padding),
// each extended to any n with the multi-block recipe:
//   1) scan each block's tile in shared memory, write the tile total to sums[]
//   2) scan sums[] (recursively, same kernel)  3) add the scanned offset to every element.
// Build: nvcc -O2 -std=c++17 -arch=native -o scan scan.cu      Run: ./scan
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cuda_runtime.h>

#define CK(call) do { cudaError_t err_ = (call); if (err_ != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(err_), __FILE__, __LINE__); exit(1); } } while (0)

constexpr int HS_BLOCK = 1024;          // Hillis-Steele: 1 element per thread
constexpr int BL_THREADS = 512;         // Blelloch: 2 elements per thread
constexpr int BL_ELEMS = 2 * BL_THREADS;
#define LOG_NUM_BANKS 5
#define CONFLICT_FREE_OFFSET(i) ((i) >> LOG_NUM_BANKS)   // one pad word every 32 words

// ---- Hillis-Steele: inclusive, double-buffered so reads and writes of a level never alias
__global__ void hillisSteele(const int* in, int* out, int* sums, int n) {
    __shared__ int buf[2][HS_BLOCK];
    int tid = threadIdx.x, i = blockIdx.x * HS_BLOCK + tid;
    int pout = 0, pin = 1;
    buf[pout][tid] = (i < n) ? in[i] : 0;
    __syncthreads();
    for (int off = 1; off < HS_BLOCK; off <<= 1) {       // log2(1024) = 10 levels, ~n adds each
        pout = 1 - pout; pin = 1 - pout;
        int v = buf[pin][tid];
        if (tid >= off) v += buf[pin][tid - off];
        buf[pout][tid] = v;
        __syncthreads();
    }
    if (i < n) out[i] = buf[pout][tid];
    if (sums && tid == HS_BLOCK - 1) sums[blockIdx.x] = buf[pout][tid];
}

// ---- Blelloch: exclusive, up-sweep (reduce) then down-sweep; PAD adds CONFLICT_FREE_OFFSET
template <bool PAD>
__global__ void blelloch(const int* in, int* out, int* sums, int n) {
    __shared__ int t[BL_ELEMS + BL_ELEMS / 32];
    int tid = threadIdx.x, base = blockIdx.x * BL_ELEMS;
    int ai = tid, bi = tid + BL_ELEMS / 2;
    int oa = PAD ? CONFLICT_FREE_OFFSET(ai) : 0, ob = PAD ? CONFLICT_FREE_OFFSET(bi) : 0;
    t[ai + oa] = (base + ai < n) ? in[base + ai] : 0;
    t[bi + ob] = (base + bi < n) ? in[base + bi] : 0;
    int offset = 1;
    for (int d = BL_ELEMS >> 1; d > 0; d >>= 1) {        // up-sweep: n-1 adds total
        __syncthreads();
        if (tid < d) {
            int a = offset * (2 * tid + 1) - 1, b = offset * (2 * tid + 2) - 1;
            if (PAD) { a += CONFLICT_FREE_OFFSET(a); b += CONFLICT_FREE_OFFSET(b); }
            t[b] += t[a];
        }
        offset <<= 1;
    }
    if (tid == 0) {
        int last = BL_ELEMS - 1 + (PAD ? CONFLICT_FREE_OFFSET(BL_ELEMS - 1) : 0);
        if (sums) sums[blockIdx.x] = t[last];             // tile total for the multi-block pass
        t[last] = 0;                                      // identity at the root
    }
    for (int d = 1; d < BL_ELEMS; d <<= 1) {             // down-sweep: swap + add
        offset >>= 1;
        __syncthreads();
        if (tid < d) {
            int a = offset * (2 * tid + 1) - 1, b = offset * (2 * tid + 2) - 1;
            if (PAD) { a += CONFLICT_FREE_OFFSET(a); b += CONFLICT_FREE_OFFSET(b); }
            int x = t[a]; t[a] = t[b]; t[b] += x;
        }
    }
    __syncthreads();
    if (base + ai < n) out[base + ai] = t[ai + oa];
    if (base + bi < n) out[base + bi] = t[bi + ob];
}

__global__ void addOffsets(int* data, const int* offs, int n, int per) {
    int i = blockIdx.x * per + threadIdx.x;
    int o = offs[blockIdx.x];
    for (int k = i; k < (blockIdx.x + 1) * per && k < n; k += blockDim.x) data[k] += o;
}

// Pre-allocated sums buffers per recursion level, so timing excludes cudaMalloc.
struct Levels { std::vector<int*> sums, scanned; };
static Levels makeLevels(int n, int per) {
    Levels L;
    while (n > 1) { int nb = (n + per - 1) / per; int *a, *b;
        CK(cudaMalloc(&a, nb * sizeof(int))); CK(cudaMalloc(&b, nb * sizeof(int)));
        L.sums.push_back(a); L.scanned.push_back(b); if (nb == 1) break; n = nb; }
    return L;
}
template <bool PAD>
static void blellochScan(const int* in, int* out, int n, Levels& L, int lvl = 0) {
    int nb = (n + BL_ELEMS - 1) / BL_ELEMS;
    blelloch<PAD><<<nb, BL_THREADS>>>(in, out, nb > 1 ? L.sums[lvl] : nullptr, n);
    CK(cudaGetLastError());
    if (nb > 1) {
        blellochScan<PAD>(L.sums[lvl], L.scanned[lvl], nb, L, lvl + 1);
        addOffsets<<<nb, 256>>>(out, L.scanned[lvl], n, BL_ELEMS);
        CK(cudaGetLastError());
    }
}
static void hillisScan(const int* in, int* out, int n, Levels& HL, Levels& BLL) {
    int nb = (n + HS_BLOCK - 1) / HS_BLOCK;
    hillisSteele<<<nb, HS_BLOCK>>>(in, out, nb > 1 ? HL.sums[0] : nullptr, n);
    CK(cudaGetLastError());
    if (nb > 1) {                    // exclusive scan of tile totals = offset of each tile
        blellochScan<true>(HL.sums[0], HL.scanned[0], nb, BLL);
        addOffsets<<<nb, 256>>>(out, HL.scanned[0], n, HS_BLOCK);
        CK(cudaGetLastError());
    }
}

static bool check(const char* name, const std::vector<int>& g, const std::vector<int>& ref) {
    for (size_t i = 0; i < ref.size(); i++)
        if (g[i] != ref[i]) { printf("FAIL %-28s at %zu: gpu %d cpu %d\n", name, i, g[i], ref[i]); return false; }
    printf("PASS %-28s (%zu elements)\n", name, ref.size());
    return true;
}

int main() {
    // 1) The 16-element example used on the handbook page.
    {
        int h[16] = {3, 1, 7, 0, 4, 1, 6, 3, 2, 5, 1, 4, 0, 2, 3, 1}, r[16];
        int *di, *dout; CK(cudaMalloc(&di, 64)); CK(cudaMalloc(&dout, 64));
        CK(cudaMemcpy(di, h, 64, cudaMemcpyHostToDevice));
        hillisSteele<<<1, HS_BLOCK>>>(di, dout, nullptr, 16); CK(cudaGetLastError());
        CK(cudaMemcpy(r, dout, 64, cudaMemcpyDeviceToHost));
        printf("in        :"); for (int v : h) printf("%3d", v); printf("\n");
        printf("inclusive :"); for (int v : r) printf("%3d", v); printf("   (Hillis-Steele)\n");
        blelloch<true><<<1, BL_THREADS>>>(di, dout, nullptr, 16); CK(cudaGetLastError());
        CK(cudaMemcpy(r, dout, 64, cudaMemcpyDeviceToHost));
        printf("exclusive :"); for (int v : r) printf("%3d", v); printf("   (Blelloch)\n\n");
        CK(cudaFree(di)); CK(cudaFree(dout));
    }
    // 2) Large multi-block scan.
    const int N = 1 << 24;
    std::vector<int> h(N), incl(N), excl(N), g(N);
    srand(1);
    for (int i = 0; i < N; i++) h[i] = rand() % 10;
    long long s = 0;                                       // CPU reference (sum < 2^31)
    for (int i = 0; i < N; i++) { excl[i] = (int)s; s += h[i]; incl[i] = (int)s; }

    int *din, *dout; CK(cudaMalloc(&din, N * sizeof(int))); CK(cudaMalloc(&dout, N * sizeof(int)));
    CK(cudaMemcpy(din, h.data(), N * sizeof(int), cudaMemcpyHostToDevice));
    Levels HL = makeLevels(N, HS_BLOCK), BLL = makeLevels(N, BL_ELEMS);
    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    const double bytes = 2.0 * N * sizeof(int);           // ideal: read once, write once
    bool ok = true;
    auto run = [&](const char* name, auto fn, const std::vector<int>& ref) {
        fn();                                              // warm-up
        CK(cudaEventRecord(a));
        const int R = 20; for (int k = 0; k < R; k++) fn();
        CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
        float ms; CK(cudaEventElapsedTime(&ms, a, b)); ms /= R;
        CK(cudaMemcpy(g.data(), dout, N * sizeof(int), cudaMemcpyDeviceToHost));
        printf("%-30s %8.3f ms  %7.1f GB/s effective\n", name, ms, bytes / ms / 1e6);
        ok &= check(name, g, ref);
    };
    printf("N = %d ints (%.0f MB)\n", N, N * 4 / 1048576.0);
    run("Hillis-Steele (inclusive)", [&] { hillisScan(din, dout, N, HL, BLL); }, incl);
    run("Blelloch no padding (excl)", [&] { blellochScan<false>(din, dout, N, BLL); }, excl);
    run("Blelloch + CONFLICT_FREE pad", [&] { blellochScan<true>(din, dout, N, BLL); }, excl);

    for (int* p : HL.sums) CK(cudaFree(p)); for (int* p : HL.scanned) CK(cudaFree(p));
    for (int* p : BLL.sums) CK(cudaFree(p)); for (int* p : BLL.scanned) CK(cudaFree(p));
    CK(cudaFree(din)); CK(cudaFree(dout));
    printf(ok ? "ALL PASS\n" : "SOME FAILED\n");
    return ok ? 0 : 1;
}
