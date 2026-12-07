// 01_sorting_networks.cu - odd-even transposition sort and bitonic sort on the GPU.
// NOT COMPILED OR RUN by the author (no GPU/nvcc available when written). Read errors
// from nvcc as part of the exercise; the algorithms are checked in trace_examples.py.
//
// Build: nvcc -O2 -std=c++14 -o sorting_networks 01_sorting_networks.cu
// Run:   ./sorting_networks
//
// Design points shown here:
//  * a sorting NETWORK has a data-independent sequence of compare-exchange pairs,
//    so every thread knows its partner from its index alone (no divergence on data,
//    no atomics, no inter-thread communication within a step).
//  * one kernel launch (or one __syncthreads) = one step of the network.
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t err_ = (x); if (err_ != cudaSuccess) { \
  fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(err_), __FILE__, __LINE__); exit(1);} } while (0)

// ---------- odd-even transposition: n phases, each compares disjoint neighbours ----------
__global__ void oddEvenPhase(unsigned* a, int n, int start) {
  int idx = 2 * (blockIdx.x * blockDim.x + threadIdx.x) + start;   // thread -> pair (idx, idx+1)
  if (idx + 1 < n && a[idx] > a[idx + 1]) { unsigned t = a[idx]; a[idx] = a[idx + 1]; a[idx + 1] = t; }
}

void oddEvenSort(unsigned* d, int n) {
  int pairs = n / 2, threads = 256, blocks = (pairs + threads - 1) / threads;
  for (int phase = 0; phase < n; ++phase)            // n phases: span O(n), work O(n^2)
    oddEvenPhase<<<blocks, threads>>>(d, n, phase & 1);
}

// ---------- bitonic sort: log2(n)*(log2(n)+1)/2 steps, n a power of two ----------
// k = size of the bitonic sequences being built (2,4,8,...,n); j = compare distance.
__global__ void bitonicStep(unsigned* a, int n, int j, int k) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  int p = i ^ j;                                      // partner index: flip bit j
  if (p > i) {                                        // only the lower index does the swap
    bool asc = ((i & k) == 0);                        // direction alternates per k-block
    if ((a[i] > a[p]) == asc) { unsigned t = a[i]; a[i] = a[p]; a[p] = t; }
  }
}

void bitonicSortGlobal(unsigned* d, int n) {          // one launch per step: simple, traffic-heavy
  int threads = 256, blocks = (n + threads - 1) / threads;
  for (int k = 2; k <= n; k <<= 1)
    for (int j = k >> 1; j >= 1; j >>= 1)
      bitonicStep<<<blocks, threads>>>(d, n, j, k);
}

// Whole sort inside ONE block's shared memory (n <= 1024, blockDim.x == n):
// global traffic is 1 read + 1 write per element regardless of the number of steps.
__global__ void bitonicSortShared(unsigned* a, int n) {
  extern __shared__ unsigned s[];
  int i = threadIdx.x;
  s[i] = a[i];
  __syncthreads();
  for (int k = 2; k <= n; k <<= 1)
    for (int j = k >> 1; j >= 1; j >>= 1) {
      int p = i ^ j;
      if (p > i) {
        bool asc = ((i & k) == 0);
        if ((s[i] > s[p]) == asc) { unsigned t = s[i]; s[i] = s[p]; s[p] = t; }
      }
      __syncthreads();                                // end of one network step
    }
  a[i] = s[i];
}

static bool check(const char* name, const std::vector<unsigned>& ref, const unsigned* d, int n) {
  std::vector<unsigned> out(n);
  CK(cudaMemcpy(out.data(), d, n * sizeof(unsigned), cudaMemcpyDeviceToHost));
  bool ok = (out == ref);
  printf("%-28s n=%-8d %s\n", name, n, ok ? "OK" : "MISMATCH");
  return ok;
}

int main() {
  srand(42);
  bool all = true;
  struct Case { const char* name; int n; int kind; } cases[] = {
    {"odd-even transposition", 4096, 0}, {"bitonic (global steps)", 1 << 16, 1}, {"bitonic (shared, 1 block)", 1024, 2}};
  for (auto& c : cases) {
    std::vector<unsigned> h(c.n); for (auto& x : h) x = rand() % 1000;      // duplicates on purpose
    std::vector<unsigned> ref = h; std::sort(ref.begin(), ref.end());        // CPU reference
    unsigned* d; CK(cudaMalloc(&d, c.n * sizeof(unsigned)));
    CK(cudaMemcpy(d, h.data(), c.n * sizeof(unsigned), cudaMemcpyHostToDevice));
    if (c.kind == 0) oddEvenSort(d, c.n);
    else if (c.kind == 1) bitonicSortGlobal(d, c.n);
    else bitonicSortShared<<<1, c.n, c.n * sizeof(unsigned)>>>(d, c.n);
    CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
    all &= check(c.name, ref, d, c.n);
    CK(cudaFree(d));
  }
  printf(all ? "ALL OK\n" : "FAILED\n");
  return all ? 0 : 1;
}
