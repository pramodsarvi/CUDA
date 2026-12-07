// 03_histogram.cu -- Redesign #3: serial histogram -> privatized histogram.
// Build: nvcc -O2 -o histogram 03_histogram.cu
// Run:   ./histogram
// NOTE: written without access to a compiler; compile and fix any typos locally.
// Serial: h[x[i]]++ . Parallel direct translation = global atomics (correct, but
// contended). Redesign: per-block private copy in shared memory, merge at the end.
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t err_ = (x); if (err_ != cudaSuccess) { \
  printf("CUDA error %s at %s:%d\n", cudaGetErrorString(err_), __FILE__, __LINE__); exit(1);} } while (0)

#define BINS 256

__global__ void hist_global(const unsigned char* d, int n, unsigned* h) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
    atomicAdd(&h[d[i]], 1u);                       // every update hits global memory (L2 atomics)
}

__global__ void hist_private(const unsigned char* d, int n, unsigned* h) {
  __shared__ unsigned s[BINS];
  for (int b = threadIdx.x; b < BINS; b += blockDim.x) s[b] = 0;
  __syncthreads();
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
    atomicAdd(&s[d[i]], 1u);                       // fast shared-memory atomics, only this block competes
  __syncthreads();
  for (int b = threadIdx.x; b < BINS; b += blockDim.x)
    if (s[b]) atomicAdd(&h[b], s[b]);              // BINS global atomics per block, not per element
}

static void run(const char* name, const std::vector<unsigned char>& data) {
  int n = (int)data.size();
  std::vector<unsigned> ref(BINS, 0), got(BINS);
  for (int i = 0; i < n; i++) ref[data[i]]++;      // CPU reference

  unsigned char* d; unsigned* dh;
  CK(cudaMalloc(&d, n)); CK(cudaMalloc(&dh, BINS * sizeof(unsigned)));
  CK(cudaMemcpy(d, data.data(), n, cudaMemcpyHostToDevice));

  CK(cudaMemset(dh, 0, BINS * sizeof(unsigned)));
  hist_global<<<256, 256>>>(d, n, dh);
  CK(cudaGetLastError());
  CK(cudaMemcpy(got.data(), dh, BINS * sizeof(unsigned), cudaMemcpyDeviceToHost));
  printf("%-10s global : %s\n", name, got == ref ? "OK" : "MISMATCH");

  CK(cudaMemset(dh, 0, BINS * sizeof(unsigned)));
  hist_private<<<256, 256>>>(d, n, dh);
  CK(cudaGetLastError());
  CK(cudaMemcpy(got.data(), dh, BINS * sizeof(unsigned), cudaMemcpyDeviceToHost));
  printf("%-10s private: %s\n", name, got == ref ? "OK" : "MISMATCH");
  cudaFree(d); cudaFree(dh);
}

int main() {
  const int n = (1 << 22) + 11;
  std::vector<unsigned char> uniform(n), skewed(n);
  srand(3);
  for (int i = 0; i < n; i++) {
    uniform[i] = rand() & 255;
    skewed[i] = (rand() % 10 < 9) ? 42 : (rand() & 255);   // ~90% land in ONE bin: worst-case contention
  }
  run("uniform", uniform);
  run("skewed", skewed);
  // Hand-traced example: [2 0 2 1 2 3 0 2] with 4 bins -> [2 1 4 1] (see README).
  return 0;
}
