// floyd_warshall.cu -- all-pairs shortest paths: naive per-k kernel vs BLOCKED (tiled, 3-phase) Floyd-Warshall.
// Build: nvcc -O2 -std=c++14 -o floyd_warshall floyd_warshall.cu
// Run:   ./floyd_warshall
// NOTE: written without access to nvcc; not compiled by the author. Fix typos if your compiler complains.
//
// Requirements: dist[i][i] = 0, no negative cycles, N a multiple of BS (pad with INF rows/cols otherwise).
// INF = 1<<29 so INF+INF = 2^30 still fits in int (no overflow).
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>

#define CUDA_CHECK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1);} } while (0)

#define BS 32
static const int INF = 1 << 29;

// ---- Naive: N launches (one per intermediate vertex k); each reads row k and column k from global memory.
__global__ void fw_naive(int* d, int N, int k) {
  int j = blockIdx.x * blockDim.x + threadIdx.x, i = blockIdx.y * blockDim.y + threadIdx.y;
  if (i >= N || j >= N) return;
  int v = d[i * N + k] + d[k * N + j];
  if (v < d[i * N + j]) d[i * N + j] = v;
}

// ---- Blocked: for each diagonal tile index kb, three phases (3 launches). Tile (a,b) = rows a*BS.., cols b*BS..

// Phase 1: the diagonal tile (kb,kb) is a self-contained FW on a BS x BS matrix.
__global__ void phase1(int* d, int N, int kb) {
  __shared__ int t[BS][BS];
  int ty = threadIdx.y, tx = threadIdx.x;
  int gi = kb * BS + ty, gj = kb * BS + tx;
  t[ty][tx] = d[gi * N + gj];
  __syncthreads();
  for (int k = 0; k < BS; ++k) {
    int v = t[ty][k] + t[k][tx];
    __syncthreads();                       // everyone has read before anyone writes
    if (v < t[ty][tx]) t[ty][tx] = v;
    __syncthreads();
  }
  d[gi * N + gj] = t[ty][tx];
}

// Phase 2: tiles in row kb and column kb. They depend on the (final) diagonal tile.
// blockIdx.y == 0 : row tile    (kb, b)  -> d[i][j] = min(d[i][j], diag[i][k] + self[k][j])
// blockIdx.y == 1 : column tile (a, kb)  -> d[i][j] = min(d[i][j], self[i][k] + diag[k][j])
__global__ void phase2(int* d, int N, int kb) {
  int b = blockIdx.x;
  if (b == kb) return;
  __shared__ int diag[BS][BS], self[BS][BS];
  int ty = threadIdx.y, tx = threadIdx.x;
  bool isRow = (blockIdx.y == 0);
  int gi_d = kb * BS + ty, gj_d = kb * BS + tx;
  int gi = isRow ? kb * BS + ty : b * BS + ty;
  int gj = isRow ? b * BS + tx : kb * BS + tx;
  diag[ty][tx] = d[gi_d * N + gj_d];
  self[ty][tx] = d[gi * N + gj];
  __syncthreads();
  for (int k = 0; k < BS; ++k) {
    int v = isRow ? diag[ty][k] + self[k][tx] : self[ty][k] + diag[k][tx];
    __syncthreads();
    if (v < self[ty][tx]) self[ty][tx] = v;
    __syncthreads();
  }
  d[gi * N + gj] = self[ty][tx];
}

// Phase 3: all remaining tiles (a,b), a!=kb, b!=kb: pure (min,+) matrix-multiply update using the finished
// column tile (a,kb) and row tile (kb,b). No in-tile dependency, so no inner-loop barriers are needed.
__global__ void phase3(int* d, int N, int kb) {
  int bj = blockIdx.x, bi = blockIdx.y;
  if (bi == kb || bj == kb) return;
  __shared__ int colT[BS][BS], rowT[BS][BS];
  int ty = threadIdx.y, tx = threadIdx.x;
  int gi = bi * BS + ty, gj = bj * BS + tx;
  colT[ty][tx] = d[gi * N + (kb * BS + tx)];        // tile (bi,kb)
  rowT[ty][tx] = d[(kb * BS + ty) * N + gj];        // tile (kb,bj)
  __syncthreads();
  int best = d[gi * N + gj];
#pragma unroll
  for (int k = 0; k < BS; ++k) best = min(best, colT[ty][k] + rowT[k][tx]);
  d[gi * N + gj] = best;
}

static void cpu_fw(std::vector<int>& d, int N) {
  for (int k = 0; k < N; ++k) for (int i = 0; i < N; ++i) for (int j = 0; j < N; ++j) {
    int v = d[i * N + k] + d[k * N + j];
    if (v < d[i * N + j]) d[i * N + j] = v;
  }
}

int main() {
  const int N = 512, nb = N / BS;
  std::vector<int> g(N * N, INF);
  srand(9);
  for (int i = 0; i < N; ++i) {
    g[i * N + i] = 0;
    for (int j = 0; j < N; ++j) if (i != j && rand() % 10 == 0) g[i * N + j] = 1 + rand() % 20;
  }
  std::vector<int> ref = g;
  cpu_fw(ref, N);

  int* d; CUDA_CHECK(cudaMalloc(&d, N * N * sizeof(int)));
  std::vector<int> out(N * N);

  // naive
  CUDA_CHECK(cudaMemcpy(d, g.data(), N * N * sizeof(int), cudaMemcpyHostToDevice));
  dim3 blk(BS, BS), grid2(nb, nb);
  for (int k = 0; k < N; ++k) fw_naive<<<grid2, blk>>>(d, N, k);
  CUDA_CHECK(cudaMemcpy(out.data(), d, N * N * sizeof(int), cudaMemcpyDeviceToHost));
  printf("naive   : %s\n", out == ref ? "PASS" : "FAIL");

  // blocked
  CUDA_CHECK(cudaMemcpy(d, g.data(), N * N * sizeof(int), cudaMemcpyHostToDevice));
  for (int kb = 0; kb < nb; ++kb) {            // phases must run in order: stream order on the default stream guarantees it
    phase1<<<1, blk>>>(d, N, kb);
    phase2<<<dim3(nb, 2), blk>>>(d, N, kb);
    phase3<<<grid2, blk>>>(d, N, kb);
  }
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaMemcpy(out.data(), d, N * N * sizeof(int), cudaMemcpyDeviceToHost));
  printf("blocked : %s\n", out == ref ? "PASS" : "FAIL");
  cudaFree(d);
  return 0;
}
