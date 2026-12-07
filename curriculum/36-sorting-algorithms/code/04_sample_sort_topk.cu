// 04_sample_sort_topk.cu - (A) sample sort, (B) top-k by radix SELECT. 
// NOT COMPILED OR RUN by the author (no nvcc/GPU available). Algorithms verified in trace_examples.py.
//
// Build: nvcc -O2 -std=c++14 -o sample_sort_topk 04_sample_sort_topk.cu
// Run:   ./sample_sort_topk
//
// (A) Sample sort: pick p-1 splitters from a sorted random sample, classify each key into one
//     of p buckets by binary search, scatter (same hist/scan/scatter skeleton as radix sort,
//     with "bucket id" replacing "digit"), then sort each bucket independently. Here each
//     bucket is sorted with thrust::sort for brevity; real implementations sort buckets
//     in shared memory. Splitters are sampled on the HOST copy for brevity.
// (B) Top-k (k smallest): radix select finds the k-th value in 8 histogram passes, then one
//     gather pass collects everything smaller (plus enough ties). No full sort needed.
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>
#include <thrust/device_ptr.h>
#include <thrust/scan.h>
#include <thrust/sort.h>

#define CK(x) do { cudaError_t err_ = (x); if (err_ != cudaSuccess) { \
  fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(err_), __FILE__, __LINE__); exit(1);} } while (0)

constexpr int TILE = 256, P = 16;                    // P buckets -> P-1 splitters

// ---------------- (A) sample sort ----------------
__device__ inline int bucketOf(unsigned key, const unsigned* sp) {   // # splitters < key
  int lo = 0, hi = P - 1;                            // binary search over P-1 sorted splitters
  while (lo < hi) { int mid = (lo + hi) >> 1; if (sp[mid] < key) lo = mid + 1; else hi = mid; }
  return lo;                                         // keys equal to splitter s go to the bucket of s
}

__global__ void bucketHist(const unsigned* keys, int n, const unsigned* spG, unsigned* hist) {
  __shared__ unsigned sp[P - 1], h[P];
  int t = threadIdx.x;
  if (t < P - 1) sp[t] = spG[t];
  if (t < P) h[t] = 0;
  __syncthreads();
  int i = blockIdx.x * TILE + t;
  if (i < n) atomicAdd(&h[bucketOf(keys[i], sp)], 1u);
  __syncthreads();
  if (t < P) hist[t * gridDim.x + blockIdx.x] = h[t];            // bucket-major, like radix sort
}

__global__ void bucketScatter(const unsigned* in, unsigned* out, int n, const unsigned* spG, const unsigned* offs) {
  __shared__ unsigned sp[P - 1], bk[TILE];
  int t = threadIdx.x, i = blockIdx.x * TILE + t;
  if (t < P - 1) sp[t] = spG[t];
  __syncthreads();
  unsigned key = 0, b = 0xFFFFFFFFu;
  if (i < n) { key = in[i]; b = bucketOf(key, sp); }
  bk[t] = b;
  __syncthreads();
  if (i < n) {
    unsigned rank = 0;
    for (int j = 0; j < t; ++j) rank += (bk[j] == b);
    out[offs[b * gridDim.x + blockIdx.x] + rank] = key;
  }
}

bool testSampleSort(int n) {
  std::vector<unsigned> h(n);
  for (auto& x : h) x = ((unsigned)rand() << 16) ^ (unsigned)rand();
  std::vector<unsigned> ref = h; std::sort(ref.begin(), ref.end());
  // splitters: sample 8 keys per bucket, sort, take every 8th
  const int S = 8; std::vector<unsigned> samp(P * S);
  for (auto& x : samp) x = h[rand() % n];
  std::sort(samp.begin(), samp.end());
  std::vector<unsigned> sp(P - 1); for (int i = 0; i < P - 1; ++i) sp[i] = samp[(i + 1) * S - 1];

  int nb = (n + TILE - 1) / TILE;
  unsigned *a, *b, *dsp, *dh; CK(cudaMalloc(&a, n * 4)); CK(cudaMalloc(&b, n * 4));
  CK(cudaMalloc(&dsp, (P - 1) * 4)); CK(cudaMalloc(&dh, (size_t)P * nb * 4));
  CK(cudaMemcpy(a, h.data(), n * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dsp, sp.data(), (P - 1) * 4, cudaMemcpyHostToDevice));
  bucketHist<<<nb, TILE>>>(a, n, dsp, dh);
  // bucket boundaries = scan value at (bucket, block 0); read before/after scan
  thrust::device_ptr<unsigned> hp(dh);
  thrust::exclusive_scan(hp, hp + (size_t)P * nb, hp);
  std::vector<unsigned> starts(P);                                // start of each bucket in output
  for (int q = 0; q < P; ++q) CK(cudaMemcpy(&starts[q], dh + (size_t)q * nb, 4, cudaMemcpyDeviceToHost));
  bucketScatter<<<nb, TILE>>>(a, b, n, dsp, dh);
  CK(cudaDeviceSynchronize());
  unsigned maxBucket = 0;
  for (int q = 0; q < P; ++q) {                                   // sort each bucket independently
    unsigned s = starts[q], e = (q + 1 < P) ? starts[q + 1] : (unsigned)n;
    maxBucket = std::max(maxBucket, e - s);
    thrust::sort(thrust::device_ptr<unsigned>(b) + s, thrust::device_ptr<unsigned>(b) + e);
  }
  std::vector<unsigned> out(n); CK(cudaMemcpy(out.data(), b, n * 4, cudaMemcpyDeviceToHost));
  bool ok = (out == ref);
  printf("sample sort n=%-9d largest bucket=%u (ideal %d) %s\n", n, maxBucket, n / P, ok ? "OK" : "MISMATCH");
  CK(cudaFree(a)); CK(cudaFree(b)); CK(cudaFree(dsp)); CK(cudaFree(dh));
  return ok;
}

// ---------------- (B) top-k smallest via radix select ----------------
__global__ void selHist(const unsigned* keys, int n, unsigned prefix, unsigned mask, int shift, unsigned* gh) {
  __shared__ unsigned h[16];
  if (threadIdx.x < 16) h[threadIdx.x] = 0;
  __syncthreads();
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    unsigned x = keys[i];
    if ((x & mask) == prefix) atomicAdd(&h[(x >> shift) & 15], 1u);   // only keys matching chosen prefix
  }
  __syncthreads();
  if (threadIdx.x < 16 && h[threadIdx.x]) atomicAdd(&gh[threadIdx.x], h[threadIdx.x]);
}

__global__ void gather(const unsigned* keys, int n, unsigned kth, unsigned below, unsigned need,
                       unsigned* out, unsigned* cntLess, unsigned* cntEq) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    unsigned x = keys[i];
    if (x < kth) out[atomicAdd(cntLess, 1u)] = x;                 // output order is NOT deterministic
    else if (x == kth) { unsigned p = atomicAdd(cntEq, 1u); if (p < need) out[below + p] = x; }
  }
}

bool testTopK(int n, int k) {
  std::vector<unsigned> h(n);
  for (auto& x : h) x = (unsigned)rand() % 100000;                // duplicates likely
  std::vector<unsigned> ref = h; std::sort(ref.begin(), ref.end()); ref.resize(k);   // CPU reference
  unsigned *d, *gh, *out, *cnt; CK(cudaMalloc(&d, n * 4)); CK(cudaMalloc(&gh, 16 * 4));
  CK(cudaMalloc(&out, k * 4)); CK(cudaMalloc(&cnt, 8));
  CK(cudaMemcpy(d, h.data(), n * 4, cudaMemcpyHostToDevice));
  int blocks = 256, T = 256;
  unsigned prefix = 0, mask = 0, kk = k;
  for (int shift = 28; shift >= 0; shift -= 4) {                  // MSD digit first
    CK(cudaMemset(gh, 0, 16 * 4));
    selHist<<<blocks, T>>>(d, n, prefix, mask, shift, gh);
    unsigned hh[16]; CK(cudaMemcpy(hh, gh, 64, cudaMemcpyDeviceToHost));   // tiny D2H each pass
    unsigned acc = 0; int dg = 0;
    for (; dg < 16; ++dg) { if (acc + hh[dg] >= kk) break; acc += hh[dg]; }
    kk -= acc; prefix |= (unsigned)dg << shift; mask |= 15u << shift;
  }
  unsigned kth = prefix, need = kk, below = k - kk;                // kk = how many copies of kth we need
  CK(cudaMemset(cnt, 0, 8));
  gather<<<blocks, T>>>(d, n, kth, below, need, out, cnt, cnt + 1);
  CK(cudaDeviceSynchronize());
  std::vector<unsigned> res(k); CK(cudaMemcpy(res.data(), out, k * 4, cudaMemcpyDeviceToHost));
  std::sort(res.begin(), res.end());                              // sort only the k results
  bool ok = (res == ref);
  printf("top-%d of %d: kth value %u %s\n", k, n, kth, ok ? "OK" : "MISMATCH");
  CK(cudaFree(d)); CK(cudaFree(gh)); CK(cudaFree(out)); CK(cudaFree(cnt));
  return ok;
}

int main() {
  bool all = true;
  all &= testSampleSort(1 << 20);
  all &= testSampleSort(100000 + 13);
  all &= testTopK(1 << 20, 100);
  all &= testTopK(1 << 20, 1);
  all &= testTopK(50000, 50000);
  printf(all ? "ALL OK\n" : "FAILED\n");
  return all ? 0 : 1;
}
