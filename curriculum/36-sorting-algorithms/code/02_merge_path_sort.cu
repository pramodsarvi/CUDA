// 02_merge_path_sort.cu - bottom-up merge sort whose merges are load-balanced by MERGE PATH.
// NOT COMPILED OR RUN by the author (no nvcc/GPU available). Algorithm verified in trace_examples.py.
//
// Build: nvcc -O2 -std=c++14 -o merge_path_sort 02_merge_path_sort.cu
// Run:   ./merge_path_sort
//
// Design: to merge sorted A and B in parallel, split the OUTPUT evenly (each thread gets
// ITEMS outputs). For output position `diag`, a binary search on the cross-diagonal finds
// how many of those outputs come from A (i) and B (diag - i). Then threads merge
// independent, equal-sized pieces serially. Simplifications vs production code (CUB/Thrust/
// ModernGPU): no shared-memory staging, no initial in-block sort, one thread per ITEMS outputs.
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t err_ = (x); if (err_ != cudaSuccess) { \
  fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(err_), __FILE__, __LINE__); exit(1);} } while (0)

// Returns i = how many of the first `diag` merged outputs come from A. Ties go to A (stable).
__host__ __device__ inline int mergePath(const unsigned* A, int lenA, const unsigned* B, int lenB, int diag) {
  int lo = max(0, diag - lenB), hi = min(diag, lenA);
  while (lo < hi) {
    int mid = (lo + hi) >> 1;
    if (A[mid] <= B[diag - 1 - mid]) lo = mid + 1;   // A[mid] is among the first diag outputs
    else hi = mid;
  }
  return lo;
}

// One pass: merge adjacent runs of length `width` from src into dst.
template <int ITEMS>
__global__ void mergePass(const unsigned* src, unsigned* dst, int n, int width) {
  long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  long long d0 = t * ITEMS;                          // this thread's first global output index
  if (d0 >= n) return;
  int pair = (int)(d0 / (2LL * width));
  int base = pair * 2 * width;                       // start of this pair of runs
  int lenA = min(width, n - base);                   // last pair may be short / lone
  int lenB = max(0, min(width, n - base - width));
  const unsigned* A = src + base;
  const unsigned* B = src + base + width;
  int ld0 = (int)(d0 - base);
  int ld1 = min(ld0 + ITEMS, lenA + lenB);           // pieces never cross a pair boundary
  int i = mergePath(A, lenA, B, lenB, ld0), j = ld0 - i;
  int i1 = mergePath(A, lenA, B, lenB, ld1), j1 = ld1 - i1;
  for (int o = ld0; o < ld1; ++o) {                  // serial merge of a small independent piece
    bool takeA = (i < i1) && (j >= j1 || A[i] <= B[j]);
    dst[base + o] = takeA ? A[i++] : B[j++];
  }
}

// Pieces must not straddle two pairs: ITEMS must divide 2*width. We start at width = ITEMS/2
// after sorting tiles with a tiny serial insertion sort per thread (kept simple on purpose).
template <int ITEMS>
__global__ void sortTiles(unsigned* a, int n) {      // each thread insertion-sorts ITEMS/2 elements
  const int W = ITEMS / 2;
  long long s = ((long long)blockIdx.x * blockDim.x + threadIdx.x) * W;
  if (s >= n) return;
  long long e64 = s + W; if (e64 > n) e64 = n;   // avoid min<T>() template-call ambiguity in device code
  int e = (int)e64;
  for (int x = (int)s + 1; x < e; ++x) {
    unsigned v = a[x]; int y = x - 1;
    while (y >= s && a[y] > v) { a[y + 1] = a[y]; --y; }
    a[y + 1] = v;
  }
}

int main() {
  const int ITEMS = 8, W0 = ITEMS / 2;               // runs of 4 after the tile sort
  const int sizes[] = {1, 5, 1000, 1 << 20, (1 << 20) + 12345};   // includes non-power-of-two
  bool all = true;
  for (int n : sizes) {
    std::vector<unsigned> h(n); for (auto& x : h) x = (rand() * 7u) % 5000;   // many duplicates
    std::vector<unsigned> ref = h; std::stable_sort(ref.begin(), ref.end());  // CPU reference
    unsigned *a, *b; CK(cudaMalloc(&a, n * 4)); CK(cudaMalloc(&b, n * 4));
    CK(cudaMemcpy(a, h.data(), n * 4, cudaMemcpyHostToDevice));
    const int T = 256;
    long long tiles = (n + W0 - 1) / W0;
    sortTiles<ITEMS><<<(int)((tiles + T - 1) / T), T>>>(a, n);
    for (long long w = W0; w < n; w *= 2) {          // log2(n/W0) passes, each reads+writes n elements
      long long th = ((long long)n + ITEMS - 1) / ITEMS;
      mergePass<ITEMS><<<(int)((th + T - 1) / T), T>>>(a, b, n, (int)w);
      std::swap(a, b);
    }
    CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
    std::vector<unsigned> out(n); CK(cudaMemcpy(out.data(), a, n * 4, cudaMemcpyDeviceToHost));
    bool ok = (out == ref); all &= ok;
    printf("merge-path sort n=%-9d %s\n", n, ok ? "OK" : "MISMATCH");
    CK(cudaFree(a)); CK(cudaFree(b));
  }
  printf(all ? "ALL OK\n" : "FAILED\n");
  return all ? 0 : 1;
}
