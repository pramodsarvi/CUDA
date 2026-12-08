// 020 — Coalescing in matrix multiply C = A·B (N×N, row-major floats).
//   1) bad mapping  : row = threadIdx.x  -> a warp reads A down a COLUMN (32 sectors / load)
//                     and writes C strided (32 sectors / store); B[k][col] is a broadcast.
//   2) coalesced    : col = threadIdx.x  -> A[row][k] broadcast (1 sector), B[k][col..col+31]
//                     is 128 contiguous bytes (4 sectors), C store is 4 sectors.
//   3) tiled TILE=32: coalesced tile loads into shared memory, each element reused 32×.
// Build: nvcc -O2 -std=c++17 -arch=native -o matmul matmul.cu      Run: ./matmul
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <cuda_runtime.h>

#define CK(call) do { cudaError_t err_ = (call); if (err_ != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(err_), __FILE__, __LINE__); exit(1); } } while (0)

constexpr int TILE = 32;

__global__ void mmBadMap(const float* A, const float* B, float* C, int n) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;   // consecutive lanes -> consecutive ROWS
    int col = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= n || col >= n) return;
    float acc = 0.f;
    for (int k = 0; k < n; k++) acc += A[row * n + k] * B[k * n + col];  // A: stride n*4 bytes across lanes
    C[row * n + col] = acc;                                              // C: strided store
}
__global__ void mmCoalesced(const float* A, const float* B, float* C, int n) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;   // consecutive lanes -> consecutive COLUMNS
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= n || col >= n) return;
    float acc = 0.f;
    for (int k = 0; k < n; k++) acc += A[row * n + k] * B[k * n + col];  // A broadcast, B contiguous
    C[row * n + col] = acc;
}
__global__ void mmTiled(const float* A, const float* B, float* C, int n) {
    __shared__ float As[TILE][TILE], Bs[TILE][TILE];
    int tx = threadIdx.x, ty = threadIdx.y;
    int row = blockIdx.y * TILE + ty, col = blockIdx.x * TILE + tx;
    float acc = 0.f;
    for (int t = 0; t < (n + TILE - 1) / TILE; t++) {
        int ak = t * TILE + tx, bk = t * TILE + ty;
        As[ty][tx] = (row < n && ak < n) ? A[row * n + ak] : 0.f;   // coalesced row segment of A
        Bs[ty][tx] = (bk < n && col < n) ? B[bk * n + col] : 0.f;   // coalesced row segment of B
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < TILE; k++) acc += As[ty][k] * Bs[k][tx]; // As broadcast, Bs conflict-free
        __syncthreads();
    }
    if (row < n && col < n) C[row * n + col] = acc;
}

int main() {
    const int N = 1024;
    const size_t bytes = (size_t)N * N * sizeof(float);
    std::vector<float> A(N * N), B(N * N), ref(N * N, 0.f), g(N * N);
    srand(3);
    for (auto& v : A) v = (rand() % 200 - 100) / 100.f;
    for (auto& v : B) v = (rand() % 200 - 100) / 100.f;
    for (int i = 0; i < N; i++)                                  // CPU reference (i-k-j order)
        for (int k = 0; k < N; k++) { float a = A[i * N + k]; for (int j = 0; j < N; j++) ref[i * N + j] += a * B[k * N + j]; }

    float *dA, *dB, *dC;
    CK(cudaMalloc(&dA, bytes)); CK(cudaMalloc(&dB, bytes)); CK(cudaMalloc(&dC, bytes));
    CK(cudaMemcpy(dA, A.data(), bytes, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dB, B.data(), bytes, cudaMemcpyHostToDevice));
    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    dim3 blk(32, 8), grd((N + 31) / 32, (N + 7) / 8), tb(TILE, TILE), tg(N / TILE, N / TILE);
    bool ok = true;
    printf("N = %d, %.2f GFLOP per multiply\n", N, 2.0 * N * N * N / 1e9);
    printf("sectors (32 B) touched per warp per k-step:  bad A=32 B=1 | coalesced A=1 B=4 | C store: bad 32, coalesced 4\n");
    auto run = [&](const char* name, auto launch) {
        CK(cudaMemset(dC, 0, bytes));
        launch(); CK(cudaGetLastError());
        CK(cudaEventRecord(a));
        const int REP = 5; for (int k = 0; k < REP; k++) launch();
        CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
        float ms; CK(cudaEventElapsedTime(&ms, a, b)); ms /= REP;
        CK(cudaMemcpy(g.data(), dC, bytes, cudaMemcpyDeviceToHost));
        double maxErr = 0; for (int i = 0; i < N * N; i++) maxErr = fmax(maxErr, fabs(g[i] - ref[i]));
        printf("%-24s %8.3f ms  %8.1f GFLOP/s\n", name, ms, 2.0 * N * N * N / ms / 1e6);
        bool p = maxErr < 1e-2; ok &= p;
        printf("%s %-24s (max abs err %.2e)\n", p ? "PASS" : "FAIL", name, maxErr);
    };
    run("bad map (x->row)", [&] { mmBadMap<<<grd, blk>>>(dA, dB, dC, N); });
    run("coalesced (x->col)", [&] { mmCoalesced<<<grd, blk>>>(dA, dB, dC, N); });
    run("smem tiled TILE=32", [&] { mmTiled<<<tg, tb>>>(dA, dB, dC, N); });
    CK(cudaFree(dA)); CK(cudaFree(dB)); CK(cudaFree(dC));
    printf(ok ? "ALL PASS\n" : "SOME FAILED\n");
    return ok ? 0 : 1;
}
