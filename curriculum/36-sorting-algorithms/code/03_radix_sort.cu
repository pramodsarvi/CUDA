// 03_radix_sort.cu - LSD radix sort: per-block histogram -> scan -> stable scatter.
// NOT COMPILED OR RUN by the author (no nvcc/GPU available). Algorithm verified in trace_examples.py.
//
// Build: nvcc -O2 -std=c++14 -o radix_sort 03_radix_sort.cu
// Run:   ./radix_sort
//
// Design: for each 4-bit digit (8 passes for 32-bit keys, low digit first):
//   1. histKernel   : each block counts digits in its tile  -> hist[digit * numBlocks + block]
//   2. exclusive scan over the whole hist array (DIGIT-MAJOR order!) -> start position of
//      "digit d, block b" in the output. Digit-major order = all of digit 0 (blocks 0..B-1),
//      then all of digit 1, ... which is exactly the final layout and keeps the sort STABLE.
//   3. scatterKernel: each key goes to  offset[digit][block] + (# earlier keys in the tile with
//      the same digit).
// Simplification: the in-tile rank uses an O(TILE) loop per thread. Production code uses
// warp ballot/match + a scan so the cost is O(1)-ish per key. Scan uses Thrust (ships with CUDA).
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>
#include <thrust/device_ptr.h>
#include <thrust/scan.h>

#define CK(x) do { cudaError_t err_ = (x); if (err_ != cudaSuccess) { \
  fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(err_), __FILE__, __LINE__); exit(1);} } while (0)

constexpr int BITS = 4, R = 1 << BITS, TILE = 256;   // one key per thread, one tile per block

__global__ void histKernel(const unsigned* keys, int n, int shift, unsigned* hist) {
  __shared__ unsigned h[R];
  if (threadIdx.x < R) h[threadIdx.x] = 0;
  __syncthreads();
  int i = blockIdx.x * TILE + threadIdx.x;
  if (i < n) atomicAdd(&h[(keys[i] >> shift) & (R - 1)], 1u);   // cheap shared-memory atomics
  __syncthreads();
  if (threadIdx.x < R) hist[threadIdx.x * gridDim.x + blockIdx.x] = h[threadIdx.x];  // digit-major
}

__global__ void scatterKernel(const unsigned* in, unsigned* out, int n, int shift, const unsigned* offs) {
  __shared__ unsigned dig[TILE];
  int t = threadIdx.x, i = blockIdx.x * TILE + t;
  unsigned key = 0, d = 0xFFFFFFFFu;                  // 0xFFFFFFFF = "no key" for padding threads
  if (i < n) { key = in[i]; d = (key >> shift) & (R - 1); }
  dig[t] = d;
  __syncthreads();
  if (i < n) {
    unsigned rank = 0;                                // keys before me in this tile with my digit
    for (int j = 0; j < t; ++j) rank += (dig[j] == d);   // keeps stability
    out[offs[d * gridDim.x + blockIdx.x] + rank] = key;
  }
}

void radixSort(unsigned* d_a, unsigned* d_b, int n) {  // result ends in d_a (8 passes = even)
  int nb = (n + TILE - 1) / TILE;
  unsigned* d_hist; CK(cudaMalloc(&d_hist, (size_t)R * nb * sizeof(unsigned)));
  thrust::device_ptr<unsigned> hp(d_hist);
  for (int shift = 0; shift < 32; shift += BITS) {
    histKernel<<<nb, TILE>>>(d_a, n, shift, d_hist);
    thrust::exclusive_scan(hp, hp + (size_t)R * nb, hp);          // in-place exclusive scan
    scatterKernel<<<nb, TILE>>>(d_a, d_b, n, shift, d_hist);
    std::swap(d_a, d_b);                                           // ping-pong (local copies)
  }
  CK(cudaFree(d_hist));
}

int main() {
  const int sizes[] = {1, 7, 1000, 1 << 20, (1 << 20) + 777};
  bool all = true;
  for (int n : sizes) {
    std::vector<unsigned> h(n);
    for (auto& x : h) x = ((unsigned)rand() << 16) ^ (unsigned)rand();
    std::vector<unsigned> ref = h; std::sort(ref.begin(), ref.end());   // CPU reference
    unsigned *a, *b; CK(cudaMalloc(&a, n * 4)); CK(cudaMalloc(&b, n * 4));
    CK(cudaMemcpy(a, h.data(), n * 4, cudaMemcpyHostToDevice));
    radixSort(a, b, n);
    CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
    std::vector<unsigned> out(n); CK(cudaMemcpy(out.data(), a, n * 4, cudaMemcpyDeviceToHost));
    bool ok = (out == ref); all &= ok;
    printf("radix sort n=%-9d %s\n", n, ok ? "OK" : "MISMATCH");
    CK(cudaFree(a)); CK(cudaFree(b));
  }
  printf(all ? "ALL OK\n" : "FAILED\n");
  return all ? 0 : 1;
}
