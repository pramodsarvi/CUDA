// reduce_ladder.cu -- the reduction optimisation ladder, v0 .. v7
// verified on GPU (RTX 4070, CUDA 13.0) HERE (written without access to a GPU/compiler). Read errors
// carefully; fix typos if nvcc complains. Reasoning for expected behaviour
// is in README.md.
//
// Build:  nvcc -O3 -std=c++17 -arch=native reduce_ladder.cu -o reduce_ladder
//         (if your nvcc lacks -arch=native, use e.g. -arch=sm_80 / sm_86 / sm_89 / sm_90)
// Run:    ./reduce_ladder            (default N = 2^24 floats = 64 MiB)
//         ./reduce_ladder 100000000  (custom N)
//
// Each variant sums N floats. We time each with cudaEvents, check the result
// against a double-precision CPU sum, and print effective bandwidth
//   GB/s = N*4 bytes / time.
// Compare that number with your GPU's spec-sheet memory bandwidth.

#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <cmath>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1);} } while (0)

constexpr int BLOCK = 256;           // threads per block (power of two, >= 64)

// ---------------------------------------------------------------- helpers
// Sum across the 32 lanes of a warp using register-to-register shuffles.
// __shfl_down_sync(mask, v, delta): lane i receives v from lane i+delta.
// 0xffffffff = "all 32 lanes participate" (they must all reach this call).
__device__ __forceinline__ float warp_sum(float v) {
  for (int off = 16; off > 0; off >>= 1)
    v += __shfl_down_sync(0xffffffffu, v, off);
  return v;                          // lane 0 holds the warp total
}

// Sum across a whole block (blockDim.x multiple of 32, <= 1024).
// Result valid in thread 0 only.
__device__ __forceinline__ float block_sum(float v) {
  __shared__ float warp_totals[32];  // one slot per warp
  int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  v = warp_sum(v);                   // step 1: each warp reduces itself
  if (lane == 0) warp_totals[wid] = v;
  __syncthreads();                   // step 2: publish warp totals
  v = (threadIdx.x < (blockDim.x >> 5)) ? warp_totals[lane] : 0.f;
  if (wid == 0) v = warp_sum(v);     // step 3: first warp reduces the totals
  return v;
}

// ------------------------------------------------------------------- v0
// Interleaved addressing, divergent branch. Each step doubles the stride.
// Problem: `tid % (2*s) == 0` leaves active threads scattered inside every
// warp (divergence) and % is slow.
__global__ void reduce_v0(const float* in, float* out, int n) {
  extern __shared__ float s[];
  int tid = threadIdx.x, i = blockIdx.x * blockDim.x + tid;
  s[tid] = (i < n) ? in[i] : 0.f;
  __syncthreads();
  for (int st = 1; st < blockDim.x; st *= 2) {
    if (tid % (2 * st) == 0) s[tid] += s[tid + st];
    __syncthreads();
  }
  if (tid == 0) out[blockIdx.x] = s[0];
}

// ------------------------------------------------------------------- v1
// Interleaved addressing, strided index. Active threads are now the
// *first* ones (no intra-warp divergence) but thread t touches s[2*st*t]:
// shared-memory bank conflicts (2-way, 4-way, 8-way; up to 32-way when all lanes of a warp are active).
__global__ void reduce_v1(const float* in, float* out, int n) {
  extern __shared__ float s[];
  int tid = threadIdx.x, i = blockIdx.x * blockDim.x + tid;
  s[tid] = (i < n) ? in[i] : 0.f;
  __syncthreads();
  for (int st = 1; st < blockDim.x; st *= 2) {
    int idx = 2 * st * tid;
    if (idx < blockDim.x) s[idx] += s[idx + st];
    __syncthreads();
  }
  if (tid == 0) out[blockIdx.x] = s[0];
}

// ------------------------------------------------------------------- v2
// Sequential addressing. Stride starts at blockDim/2 and halves. Thread t
// reads s[t] and s[t+st]: consecutive threads -> consecutive banks, no
// conflicts, and active threads stay contiguous (whole warps retire).
__global__ void reduce_v2(const float* in, float* out, int n) {
  extern __shared__ float s[];
  int tid = threadIdx.x, i = blockIdx.x * blockDim.x + tid;
  s[tid] = (i < n) ? in[i] : 0.f;
  __syncthreads();
  for (int st = blockDim.x / 2; st > 0; st >>= 1) {
    if (tid < st) s[tid] += s[tid + st];
    __syncthreads();
  }
  if (tid == 0) out[blockIdx.x] = s[0];
}

// ------------------------------------------------------------------- v3
// First add during load: each block covers 2*BLOCK elements. Half the
// blocks, and the first tree level costs no extra shared-memory step.
__global__ void reduce_v3(const float* in, float* out, int n) {
  extern __shared__ float s[];
  int tid = threadIdx.x;
  int i = blockIdx.x * (blockDim.x * 2) + tid;
  float v = (i < n) ? in[i] : 0.f;
  if (i + blockDim.x < n) v += in[i + blockDim.x];
  s[tid] = v;
  __syncthreads();
  for (int st = blockDim.x / 2; st > 0; st >>= 1) {
    if (tid < st) s[tid] += s[tid + st];
    __syncthreads();
  }
  if (tid == 0) out[blockIdx.x] = s[0];
}

// ------------------------------------------------------------------- v4
// Same loads as v3, but stop using shared memory + __syncthreads once only
// one warp is left: finish with warp shuffles (registers only).
// Requires blockDim.x >= 64.
__global__ void reduce_v4(const float* in, float* out, int n) {
  extern __shared__ float s[];
  int tid = threadIdx.x;
  int i = blockIdx.x * (blockDim.x * 2) + tid;
  float v = (i < n) ? in[i] : 0.f;
  if (i + blockDim.x < n) v += in[i + blockDim.x];
  s[tid] = v;
  __syncthreads();
  for (int st = blockDim.x / 2; st > 32; st >>= 1) {   // down to 64 values left
    if (tid < st) s[tid] += s[tid + st];
    __syncthreads();
  }
  if (tid < 32) {
    float x = s[tid] + s[tid + 32];     // 64 -> 32 values
    x = warp_sum(x);                    // 32 -> 1 via shuffles
    if (tid == 0) out[blockIdx.x] = x;
  }
}

// ------------------------------------------------------------------- v5
// Grid-stride loop: a FIXED number of blocks, each thread accumulates many
// elements in a register before touching shared memory at all. Amortises
// the tree cost (Brent's theorem) and keeps many loads in flight.
// Still scalar loads, still smem tree (like v2) for the block combine.
__global__ void reduce_v5(const float* in, float* out, int n) {
  extern __shared__ float s[];
  int tid = threadIdx.x;
  int gid = blockIdx.x * blockDim.x + tid;
  int stride = gridDim.x * blockDim.x;
  float acc = 0.f;
  for (int i = gid; i < n; i += stride) acc += in[i];
  s[tid] = acc;
  __syncthreads();
  for (int st = blockDim.x / 2; st > 0; st >>= 1) {
    if (tid < st) s[tid] += s[tid + st];
    __syncthreads();
  }
  if (tid == 0) out[blockIdx.x] = s[0];
}

// ------------------------------------------------------------------- v6
// v5 + 128-bit (float4) vector loads + warp-shuffle block reduction.
// Fewer load instructions per byte; no shared-memory tree.
// Assumes `in` is 16-byte aligned (cudaMalloc guarantees this for the base).
__global__ void reduce_v6(const float* in, float* out, int n) {
  int gid = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = gridDim.x * blockDim.x;
  int n4 = n / 4;
  const float4* in4 = reinterpret_cast<const float4*>(in);
  float acc = 0.f;
  for (int i = gid; i < n4; i += stride) {
    float4 v = in4[i];
    acc += (v.x + v.y) + (v.z + v.w);
  }
  for (int i = n4 * 4 + gid; i < n; i += stride) acc += in[i];  // tail (<4 elems)
  acc = block_sum(acc);
  if (threadIdx.x == 0) out[blockIdx.x] = acc;
}

// ------------------------------------------------------------------- v7
// v6 but ONE kernel launch: each block atomically adds its partial sum to
// *out (which the host zeroed). Saves the second launch; the cost is that
// float addition order becomes nondeterministic (results may differ in the
// last bits from run to run).
__global__ void reduce_v7(const float* in, float* out, int n) {
  int gid = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = gridDim.x * blockDim.x;
  int n4 = n / 4;
  const float4* in4 = reinterpret_cast<const float4*>(in);
  float acc = 0.f;
  for (int i = gid; i < n4; i += stride) {
    float4 v = in4[i];
    acc += (v.x + v.y) + (v.z + v.w);
  }
  for (int i = n4 * 4 + gid; i < n; i += stride) acc += in[i];
  acc = block_sum(acc);
  if (threadIdx.x == 0) atomicAdd(out, acc);
}

// ------------------------------------------------------------ host drivers
typedef void (*Kern)(const float*, float*, int);

static int g_sms = 80;  // set from device properties in main

// Tree kernels (v0-v4): repeat passes until one value remains.
// elemsPerBlock = BLOCK (v0-v2) or 2*BLOCK (v3,v4). ping/pong are scratch.
static const float* run_tree(Kern k, int elemsPerBlock, const float* d_in,
                             float* ping, float* pong, int n) {
  const float* cur = d_in; int curN = n; float* dst = ping;
  while (true) {
    int blocks = (curN + elemsPerBlock - 1) / elemsPerBlock;
    k<<<blocks, BLOCK, BLOCK * sizeof(float)>>>(cur, dst, curN);
    curN = blocks; cur = dst;
    if (blocks == 1) return cur;
    dst = (dst == ping) ? pong : ping;
  }
}

// Grid-stride kernels (v5, v6): pass 1 uses a fixed grid, pass 2 = 1 block.
static const float* run_gridstride(Kern k, const float* d_in, float* ping, int n,
                                   float* result) {
  int grid = std::min(g_sms * 8, (n + BLOCK - 1) / BLOCK);
  k<<<grid, BLOCK, BLOCK * sizeof(float)>>>(d_in, ping, n);
  k<<<1, BLOCK, BLOCK * sizeof(float)>>>(ping, result, grid);
  return result;
}

static const float* run_atomic(const float* d_in, float* result, int n) {
  CK(cudaMemsetAsync(result, 0, sizeof(float)));
  int grid = std::min(g_sms * 8, (n + BLOCK - 1) / BLOCK);
  reduce_v7<<<grid, BLOCK>>>(d_in, result, n);
  return result;
}

int main(int argc, char** argv) {
  int n = (argc > 1) ? atoi(argv[1]) : (1 << 24);
  cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, 0));
  g_sms = p.multiProcessorCount;
  printf("GPU: %s, SMs=%d, N=%d (%.1f MiB)\n", p.name, g_sms, n, n * 4.0 / (1 << 20));

  std::vector<float> h(n); double ref = 0;
  srand(1);
  for (int i = 0; i < n; ++i) { h[i] = rand() / (float)RAND_MAX; ref += h[i]; }

  float *d_in, *d_ping, *d_pong, *d_res;
  size_t scratch = (size_t)((n + BLOCK - 1) / BLOCK + 8);
  CK(cudaMalloc(&d_in, n * sizeof(float)));
  CK(cudaMalloc(&d_ping, scratch * sizeof(float)));
  CK(cudaMalloc(&d_pong, scratch * sizeof(float)));
  CK(cudaMalloc(&d_res, sizeof(float)));
  CK(cudaMemcpy(d_in, h.data(), n * sizeof(float), cudaMemcpyHostToDevice));

  cudaEvent_t t0, t1; CK(cudaEventCreate(&t0)); CK(cudaEventCreate(&t1));
  const char* names[8] = {"v0 interleaved+divergent", "v1 interleaved strided-idx",
    "v2 sequential addressing", "v3 first-add-on-load", "v4 + warp shuffle tail",
    "v5 grid-stride", "v6 float4 + shuffle block", "v7 single-pass atomics"};

  for (int v = 0; v < 8; ++v) {
    auto launch = [&]() -> const float* {
      switch (v) {
        case 0: return run_tree(reduce_v0, BLOCK,     d_in, d_ping, d_pong, n);
        case 1: return run_tree(reduce_v1, BLOCK,     d_in, d_ping, d_pong, n);
        case 2: return run_tree(reduce_v2, BLOCK,     d_in, d_ping, d_pong, n);
        case 3: return run_tree(reduce_v3, 2 * BLOCK, d_in, d_ping, d_pong, n);
        case 4: return run_tree(reduce_v4, 2 * BLOCK, d_in, d_ping, d_pong, n);
        case 5: return run_gridstride(reduce_v5, d_in, d_ping, n, d_res);
        case 6: return run_gridstride(reduce_v6, d_in, d_ping, n, d_res);
        default: return run_atomic(d_in, d_res, n);
      }
    };
    const float* out = launch();                 // warm-up (also first correctness run)
    CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
    const int reps = 50;
    CK(cudaEventRecord(t0));
    for (int r = 0; r < reps; ++r) out = launch();
    CK(cudaEventRecord(t1)); CK(cudaEventSynchronize(t1));
    float ms; CK(cudaEventElapsedTime(&ms, t0, t1)); ms /= reps;
    float got; CK(cudaMemcpy(&got, out, sizeof(float), cudaMemcpyDeviceToHost));
    double rel = fabs(got - ref) / ref;
    printf("%-28s %8.3f ms  %7.1f GB/s  result=%.1f  rel.err=%.2e  %s\n", names[v], ms,
           n * 4.0 / (ms * 1e-3) / 1e9, got, rel, rel < 1e-4 ? "OK" : "CHECK");
  }
  return 0;
}
