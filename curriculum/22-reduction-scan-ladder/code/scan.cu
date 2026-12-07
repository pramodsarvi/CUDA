// scan.cu -- prefix sums: warp shuffle scan, block scan, 3-phase multi-block
//            scan, and a Blelloch (work-efficient) shared-memory scan.
// UNTESTED HERE (no GPU/compiler available when written).
//
// Build:  nvcc -O3 -std=c++17 -arch=native scan.cu -o scan
// Run:    ./scan
//
// Definitions:  input  [3 1 7 0]
//   inclusive scan -> [3 4 11 11]   (element i includes itself)
//   exclusive scan -> [0 3 4 11]    (element i excludes itself)

#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cmath>
#include <cuda_runtime.h>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1);} } while (0)

// Inclusive scan inside one warp (Hillis-Steele with shuffles).
// Step offset o: lane i adds the value held by lane i-o (if it exists).
// 5 steps for 32 lanes: log2(32).
__device__ __forceinline__ float warp_inclusive_scan(float v) {
  int lane = threadIdx.x & 31;
  #pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    float t = __shfl_up_sync(0xffffffffu, v, o);  // value from lane (lane-o)
    if (lane >= o) v += t;                         // lanes < o keep their value
  }
  return v;
}

// Phase 1: each block scans its own tile (1 element/thread) and records its
// total in bsum[blockIdx.x]. blockDim.x must be a multiple of 32, <= 1024.
__global__ void scan_tile(const float* in, float* out, float* bsum, int n) {
  __shared__ float wtot[32];
  int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  int i = blockIdx.x * blockDim.x + tid;
  float v = (i < n) ? in[i] : 0.f;
  v = warp_inclusive_scan(v);                 // scan within each warp
  if (lane == 31) wtot[w] = v;                // warp total = last lane's value
  __syncthreads();
  if (w == 0) {                               // warp 0 scans the warp totals
    float x = (lane < (blockDim.x >> 5)) ? wtot[lane] : 0.f;
    x = warp_inclusive_scan(x);
    wtot[lane] = x;                           // inclusive prefix of warp totals
  }
  __syncthreads();
  if (w > 0) v += wtot[w - 1];                // add total of all earlier warps
  if (i < n) out[i] = v;
  if (bsum && tid == blockDim.x - 1) bsum[blockIdx.x] = v;  // tile total
}

// Phase 3: add the scanned total of all previous tiles to every element.
__global__ void add_offsets(float* out, const float* bsum_scanned, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (blockIdx.x > 0 && i < n) out[i] += bsum_scanned[blockIdx.x - 1];
}

// Blelloch work-efficient EXCLUSIVE scan of 2*blockDim.x elements in smem
// (GPU Gems 3, chapter "Parallel Prefix Sum (Scan) with CUDA").
// up-sweep builds partial sums in a tree, we zero the root, down-sweep
// distributes. O(n) additions vs O(n log n) for Hillis-Steele.
// NOTE: no bank-conflict padding here (see README exercise).
__global__ void scan_blelloch(const float* in, float* out, int n2) {
  extern __shared__ float s[];
  int t = threadIdx.x;
  s[2 * t]     = in[2 * t];
  s[2 * t + 1] = in[2 * t + 1];
  int off = 1;
  for (int d = n2 >> 1; d > 0; d >>= 1) {        // up-sweep (reduce)
    __syncthreads();
    if (t < d) {
      int ai = off * (2 * t + 1) - 1, bi = off * (2 * t + 2) - 1;
      s[bi] += s[ai];
    }
    off <<= 1;
  }
  if (t == 0) s[n2 - 1] = 0.f;                   // clear the root
  for (int d = 1; d < n2; d <<= 1) {             // down-sweep
    off >>= 1;
    __syncthreads();
    if (t < d) {
      int ai = off * (2 * t + 1) - 1, bi = off * (2 * t + 2) - 1;
      float tmp = s[ai]; s[ai] = s[bi]; s[bi] += tmp;
    }
  }
  __syncthreads();
  out[2 * t]     = s[2 * t];
  out[2 * t + 1] = s[2 * t + 1];
}

int main() {
  const int T = 1024;                 // threads per tile
  const int n = (1 << 20) - 123;      // deliberately not a multiple of T
  const int blocks = (n + T - 1) / T; // 1024 tiles -> fits one block of 1024
  if (blocks > 1024) { printf("n too large for this simple 3-phase demo\n"); return 1; }

  std::vector<float> h(n), ref(n);
  // Use small integers so float sums stay exact and comparison is clean.
  for (int i = 0; i < n; ++i) h[i] = (float)(rand() % 3);
  double acc = 0; for (int i = 0; i < n; ++i) { acc += h[i]; ref[i] = (float)acc; }
  // (prefix sums up to ~1M are exactly representable in float: < 2^24)

  float *d_in, *d_out, *d_bsum, *d_bscan;
  CK(cudaMalloc(&d_in, n * 4)); CK(cudaMalloc(&d_out, n * 4));
  CK(cudaMalloc(&d_bsum, blocks * 4)); CK(cudaMalloc(&d_bscan, blocks * 4));
  CK(cudaMemcpy(d_in, h.data(), n * 4, cudaMemcpyHostToDevice));

  scan_tile<<<blocks, T>>>(d_in, d_out, d_bsum, n);           // phase 1
  scan_tile<<<1, T>>>(d_bsum, d_bscan, nullptr, blocks);      // phase 2: scan the tile totals
  add_offsets<<<blocks, T>>>(d_out, d_bscan, n);              // phase 3
  CK(cudaGetLastError()); CK(cudaDeviceSynchronize());

  std::vector<float> got(n);
  CK(cudaMemcpy(got.data(), d_out, n * 4, cudaMemcpyDeviceToHost));
  int bad = 0; for (int i = 0; i < n; ++i) if (got[i] != ref[i]) { if (bad++ < 5) printf("mismatch i=%d got=%f want=%f\n", i, got[i], ref[i]); }
  printf("3-phase inclusive scan: %s (%d mismatches)\n", bad ? "FAIL" : "PASS", bad);

  // ---- Blelloch single-block exclusive scan, 1024 elements, 512 threads
  const int n2 = 1024;
  std::vector<float> hb(n2), rb(n2), gb(n2);
  float run = 0; for (int i = 0; i < n2; ++i) { hb[i] = (float)(rand() % 3); rb[i] = run; run += hb[i]; }
  float *d_b, *d_bo; CK(cudaMalloc(&d_b, n2 * 4)); CK(cudaMalloc(&d_bo, n2 * 4));
  CK(cudaMemcpy(d_b, hb.data(), n2 * 4, cudaMemcpyHostToDevice));
  scan_blelloch<<<1, n2 / 2, n2 * sizeof(float)>>>(d_b, d_bo, n2);
  CK(cudaGetLastError()); CK(cudaMemcpy(gb.data(), d_bo, n2 * 4, cudaMemcpyDeviceToHost));
  bad = 0; for (int i = 0; i < n2; ++i) if (gb[i] != rb[i]) bad++;
  printf("Blelloch exclusive scan: %s (%d mismatches)\n", bad ? "FAIL" : "PASS", bad);
  return 0;
}
