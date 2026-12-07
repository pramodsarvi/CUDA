// 01_reduction.cu -- Redesign #1: serial sum -> parallel tree reduction.
// Build: nvcc -O2 -o reduction 01_reduction.cu
// Run:   ./reduction
// NOTE: written without access to a compiler; compile and fix any typos locally.
// Both kernels require blockDim.x to be a power of two (B = 256 here).
// Compares: naive interleaved tree (divergent), sequential-addressing tree
// (non-divergent), against a CPU reference. Integer sums => exact comparison.
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t err_ = (x); if (err_ != cudaSuccess) { \
  printf("CUDA error %s at %s:%d\n", cudaGetErrorString(err_), __FILE__, __LINE__); exit(1);} } while (0)

// V1: interleaved addressing. Thread tid works only if tid % (2*s) == 0.
// Active threads are scattered across every warp => divergence + wasted lanes.
__global__ void reduce_naive(const int* in, int* out, int n) {
  extern __shared__ int s[];
  int tid = threadIdx.x;
  int i = blockIdx.x * blockDim.x + tid;
  s[tid] = (i < n) ? in[i] : 0;
  __syncthreads();
  for (int st = 1; st < blockDim.x; st <<= 1) {
    if (tid % (2 * st) == 0) s[tid] += s[tid + st];
    __syncthreads();
  }
  if (tid == 0) atomicAdd(out, s[0]);
}

// V2: sequential addressing. Active threads are always the LOW tids, so whole
// warps retire together, and shared-memory accesses are contiguous.
// Also: each thread first sums several elements (grid-stride) = serial work per
// thread, which makes total work closer to optimal (Brent's theorem in practice).
__global__ void reduce_seq(const int* in, int* out, int n) {
  extern __shared__ int s[];
  int tid = threadIdx.x;
  int v = 0;
  for (int i = blockIdx.x * blockDim.x + tid; i < n; i += gridDim.x * blockDim.x)
    v += in[i];
  s[tid] = v;
  __syncthreads();
  for (int st = blockDim.x / 2; st > 0; st >>= 1) {
    if (tid < st) s[tid] += s[tid + st];
    __syncthreads();
  }
  if (tid == 0) atomicAdd(out, s[0]);   // combine block results (int add is associative: exact)
}

int main() {
  const int n = (1 << 22) + 37;          // deliberately not a power of two
  const int B = 256;
  std::vector<int> h(n);
  long long ref = 0;
  srand(1);
  for (int i = 0; i < n; i++) { h[i] = rand() % 10; ref += h[i]; }

  int *d_in, *d_out;
  CK(cudaMalloc(&d_in, n * sizeof(int)));
  CK(cudaMalloc(&d_out, sizeof(int)));
  CK(cudaMemcpy(d_in, h.data(), n * sizeof(int), cudaMemcpyHostToDevice));

  int res;
  CK(cudaMemset(d_out, 0, sizeof(int)));
  reduce_naive<<<(n + B - 1) / B, B, B * sizeof(int)>>>(d_in, d_out, n);
  CK(cudaGetLastError());
  CK(cudaMemcpy(&res, d_out, sizeof(int), cudaMemcpyDeviceToHost));
  printf("naive : %d  (CPU %lld) %s\n", res, ref, res == ref ? "OK" : "MISMATCH");

  CK(cudaMemset(d_out, 0, sizeof(int)));
  reduce_seq<<<128, B, B * sizeof(int)>>>(d_in, d_out, n);   // 128 blocks, each loops over the data
  CK(cudaGetLastError());
  CK(cudaMemcpy(&res, d_out, sizeof(int), cudaMemcpyDeviceToHost));
  printf("seq   : %d  (CPU %lld) %s\n", res, ref, res == ref ? "OK" : "MISMATCH");

  // Optional timing with events (add your own repeat loop; we print no numbers here).
  cudaFree(d_in); cudaFree(d_out);
  return 0;
}
