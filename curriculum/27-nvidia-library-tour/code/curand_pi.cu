// curand_pi.cu  --  cuRAND two ways: host API (fill a buffer) and device API (random inside a kernel).
// Verified on GPU (RTX 4070, CUDA 13.0; see results/).
//
// Build:  nvcc -O2 curand_pi.cu -o curand_pi -lcurand
// Run:    ./curand_pi
//
// Expected: pi estimates near 3.14 ; error shrinks like 1/sqrt(samples) (Monte Carlo),
// so 2^24 samples gives roughly +-1e-3 typical error (not an exact number).

#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <curand.h>
#include <curand_kernel.h>

#define CK(x) do { cudaError_t err_ = (x); if (err_ != cudaSuccess) { \
  printf("CUDA error %s at line %d\n", cudaGetErrorString(err_), __LINE__); exit(1);} } while (0)
#define CKR(x) do { curandStatus_t s = (x); if (s != CURAND_STATUS_SUCCESS) { \
  printf("cuRAND error %d at line %d\n", (int)s, __LINE__); exit(1);} } while (0)

// Count points inside the quarter circle, given uniform xs, ys in (0,1].
__global__ void count_inside(const float *xs, const float *ys, int n, unsigned long long *hits) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n && xs[i] * xs[i] + ys[i] * ys[i] <= 1.0f) atomicAdd(hits, 1ULL);
}

// Device API: each thread owns a curandState and generates its own numbers; no global buffer.
__global__ void mc_device_api(int per_thread, unsigned long long seed, unsigned long long *hits) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  curandState st;
  curand_init(seed, /*subsequence=*/tid, /*offset=*/0, &st);   // different stream per thread
  unsigned long long local = 0;
  for (int k = 0; k < per_thread; ++k) {
    float x = curand_uniform(&st), y = curand_uniform(&st);
    local += (x * x + y * y <= 1.0f);
  }
  atomicAdd(hits, local);   // one atomic per thread, not per sample
}

int main() {
  const int N = 1 << 24;
  float *xs, *ys; unsigned long long *hits;
  CK(cudaMalloc(&xs, N * sizeof(float))); CK(cudaMalloc(&ys, N * sizeof(float)));
  CK(cudaMalloc(&hits, sizeof(unsigned long long)));

  // ---- Host API ----
  curandGenerator_t gen;
  CKR(curandCreateGenerator(&gen, CURAND_RNG_PSEUDO_DEFAULT));
  CKR(curandSetPseudoRandomGeneratorSeed(gen, 1234ULL));
  CKR(curandGenerateUniform(gen, xs, N));     // fills device memory directly
  CKR(curandGenerateUniform(gen, ys, N));
  CK(cudaMemset(hits, 0, sizeof(*hits)));
  count_inside<<<(N + 255) / 256, 256>>>(xs, ys, N, hits);
  CK(cudaGetLastError());
  unsigned long long h = 0;
  CK(cudaMemcpy(&h, hits, sizeof(h), cudaMemcpyDeviceToHost));
  printf("host API   pi ~ %.5f\n", 4.0 * (double)h / N);

  // ---- Device API ----
  const int threads = 256, blocks = 256, per = 256;   // total samples = 256*256*256 = 2^24
  CK(cudaMemset(hits, 0, sizeof(*hits)));
  mc_device_api<<<blocks, threads>>>(per, 42ULL, hits);
  CK(cudaGetLastError());
  CK(cudaMemcpy(&h, hits, sizeof(h), cudaMemcpyDeviceToHost));
  printf("device API pi ~ %.5f\n", 4.0 * (double)h / ((double)blocks * threads * per));

  curandDestroyGenerator(gen);
  cudaFree(xs); cudaFree(ys); cudaFree(hits);
  return 0;
}
