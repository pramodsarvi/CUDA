// matrix_chain.cu -- matrix-chain multiplication order DP, parallelised over chain length (diagonal of the DP table).
// Build: nvcc -O2 -std=c++14 -o matrix_chain matrix_chain.cu
// Run:   ./matrix_chain
// NOTE: written without access to nvcc; not compiled by the author. Fix typos if your compiler complains.
//
// Matrices M_0..M_{n-1}; M_i is p[i] x p[i+1].  cost[i][j] = min over k in [i,j-1] of
//     cost[i][k] + cost[k+1][j] + p[i]*p[k+1]*p[j+1],     cost[i][i] = 0.
// cost[i][j] needs only entries of SHORTER chains, so all cells with the same length L=j-i+1 are independent.
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>

#define CUDA_CHECK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1);} } while (0)

// One thread per cell (i, j=i+L-1); each loops over its L-1 split points.
// Simple, but late diagonals (large L) have few cells and long loops -> poor occupancy (see README pitfalls).
__global__ void chain_len_kernel(const long long* p, long long* cost, int n, int L) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i > n - L) return;
  int j = i + L - 1;
  long long best = (1LL << 62);
  for (int k = i; k < j; ++k) {
    long long c = cost[(size_t)i * n + k] + cost[(size_t)(k + 1) * n + j] + p[i] * p[k + 1] * p[j + 1];
    best = min(best, c);
  }
  cost[(size_t)i * n + j] = best;
}

int main() {
  // Hand-traced example: p = [10,30,5,60] (3 matrices) -> optimal cost 4500 via (M0 M1) M2.
  auto run = [](const std::vector<long long>& p, bool gpu) -> long long {
    int n = (int)p.size() - 1;
    std::vector<long long> cost((size_t)n * n, 0);
    if (!gpu) {
      for (int L = 2; L <= n; ++L) for (int i = 0; i + L - 1 < n; ++i) {
        int j = i + L - 1; long long best = (1LL << 62);
        for (int k = i; k < j; ++k) best = std::min(best, cost[(size_t)i*n+k] + cost[(size_t)(k+1)*n+j] + p[i]*p[k+1]*p[j+1]);
        cost[(size_t)i * n + j] = best;
      }
      return cost[(size_t)0 * n + (n - 1)];
    }
    long long *dp, *dc;
    CUDA_CHECK(cudaMalloc(&dp, p.size() * sizeof(long long)));
    CUDA_CHECK(cudaMalloc(&dc, cost.size() * sizeof(long long)));
    CUDA_CHECK(cudaMemcpy(dp, p.data(), p.size() * sizeof(long long), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(dc, 0, cost.size() * sizeof(long long)));
    for (int L = 2; L <= n; ++L) {                       // kernel boundary = global barrier between chain lengths
      int cells = n - L + 1;
      chain_len_kernel<<<(cells + 127) / 128, 128>>>(dp, dc, n, L);
    }
    CUDA_CHECK(cudaGetLastError());
    long long ans;
    CUDA_CHECK(cudaMemcpy(&ans, dc + (n - 1), sizeof(long long), cudaMemcpyDeviceToHost));  // cost[0][n-1]
    cudaFree(dp); cudaFree(dc);
    return ans;
  };

  std::vector<long long> tiny = {10, 30, 5, 60};
  printf("tiny: gpu=%lld cpu=%lld expected=4500\n", run(tiny, true), run(tiny, false));

  srand(5);
  std::vector<long long> p(513);
  for (auto& v : p) v = 10 + rand() % 41;
  long long g = run(p, true), c = run(p, false);
  printf("n=512: gpu=%lld cpu=%lld -> %s\n", g, c, g == c ? "PASS" : "FAIL");
  return 0;
}
