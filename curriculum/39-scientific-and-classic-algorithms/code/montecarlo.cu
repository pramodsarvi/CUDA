// montecarlo.cu -- Monte Carlo on the GPU with a counter-based RNG; estimates pi and a European call price.
// Build: nvcc -O2 -std=c++14 -o montecarlo montecarlo.cu
// Run:   ./montecarlo
// NOTE: written without access to nvcc; not compiled by the author. Fix typos if your compiler complains.
//
// RNG design: COUNTER-BASED. random_value = hash(seed, thread_id, counter). No per-thread state to store, results do
// not depend on launch shape beyond (thread_id, counter), and the CPU can reproduce them exactly.
// The hash is splitmix64 (a simple, well-known mixer). For serious statistics use cuRAND (Philox) -- see README.
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <cstdint>
#include <cuda_runtime.h>

#define CUDA_CHECK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1);} } while (0)

#define BLOCK 256

__host__ __device__ inline uint64_t splitmix64(uint64_t x) {
  x += 0x9E3779B97F4A7C15ULL;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
  return x ^ (x >> 31);
}
// 64-bit random word for (seed, stream, counter)
__host__ __device__ inline uint64_t rng64(uint64_t seed, uint64_t stream, uint64_t counter) {
  return splitmix64(splitmix64(seed ^ (stream * 0xD1B54A32D192ED03ULL)) + counter * 0x9E3779B97F4A7C15ULL);
}
__host__ __device__ inline double u01_half_open(uint64_t r) { return (double)(r >> 11) * (1.0 / 9007199254740992.0); }       // [0,1)
__host__ __device__ inline double u01_open(uint64_t r)      { return ((double)(r >> 11) + 1.0) * (1.0 / 9007199254740992.0); } // (0,1]

// Block-level sum of one double per thread (shared-memory tree). Result valid in thread 0.
__device__ double block_sum(double v) {
  __shared__ double s[BLOCK];
  __syncthreads();                 // protect s[] from a previous call still being read
  s[threadIdx.x] = v;
  __syncthreads();
  for (int stride = BLOCK / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) s[threadIdx.x] += s[threadIdx.x + stride];
    __syncthreads();
  }
  return s[0];
}

// Each thread throws 'per' darts at the unit square; counts hits inside the quarter circle.
__global__ void pi_kernel(uint64_t seed, int per, unsigned long long* block_hits) {
  uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  unsigned long long hits = 0;
  for (int k = 0; k < per; ++k) {
    // Integer coordinates in [0,2^31): inside quarter circle iff x^2+y^2 < 2^62. Pure integer math => GPU and CPU agree
    // exactly (a floating-point test could differ by FMA contraction on rare boundary samples).
    uint64_t x = rng64(seed, tid, 2ULL * k) >> 33, y = rng64(seed, tid, 2ULL * k + 1) >> 33;
    hits += (x * x + y * y < (1ULL << 62));
  }
  double tot = block_sum((double)hits);          // counts < 2^53, so double is exact here
  if (threadIdx.x == 0) block_hits[blockIdx.x] = (unsigned long long)tot;
}

// European call under GBM: S_T = S0 * exp((r - sigma^2/2) T + sigma sqrt(T) Z), payoff = max(S_T-K,0), price = e^{-rT} E[payoff].
// Z from Box-Muller (uses two uniforms, we use only the cosine branch for simplicity).
__global__ void option_kernel(uint64_t seed, int per, double S0, double K, double r, double sigma, double T,
                              double* block_sum1, double* block_sum2) {
  uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  double s1 = 0, s2 = 0;
  const double TWO_PI = 6.283185307179586;
  for (int k = 0; k < per; ++k) {
    double u1 = u01_open(rng64(seed, tid, 2ULL * k));
    double u2 = u01_half_open(rng64(seed, tid, 2ULL * k + 1));
    double z = sqrt(-2.0 * log(u1)) * cos(TWO_PI * u2);
    double ST = S0 * exp((r - 0.5 * sigma * sigma) * T + sigma * sqrt(T) * z);
    double pay = fmax(ST - K, 0.0);
    s1 += pay; s2 += pay * pay;
  }
  double a = block_sum(s1);
  double b = block_sum(s2);
  if (threadIdx.x == 0) { block_sum1[blockIdx.x] = a; block_sum2[blockIdx.x] = b; }
}

static double norm_cdf(double x) { return 0.5 * erfc(-x / sqrt(2.0)); }

int main() {
  const int blocks = 256, per = 1000;
  const uint64_t seed = 12345;
  const uint64_t threads = (uint64_t)blocks * BLOCK;
  const double total = (double)threads * per;

  // ---------- pi ----------
  unsigned long long* d_hits;
  CUDA_CHECK(cudaMalloc(&d_hits, blocks * sizeof(unsigned long long)));
  pi_kernel<<<blocks, BLOCK>>>(seed, per, d_hits);
  CUDA_CHECK(cudaGetLastError());
  std::vector<unsigned long long> h_hits(blocks);
  CUDA_CHECK(cudaMemcpy(h_hits.data(), d_hits, blocks * sizeof(unsigned long long), cudaMemcpyDeviceToHost));
  unsigned long long gpu_hits = 0;
  for (auto v : h_hits) gpu_hits += v;
  // CPU replica: identical integer hash => identical darts => hit count must match EXACTLY.
  unsigned long long cpu_hits = 0;
  for (uint64_t t = 0; t < threads; ++t)
    for (int k = 0; k < per; ++k) {
      uint64_t x = rng64(seed, t, 2ULL * k) >> 33, y = rng64(seed, t, 2ULL * k + 1) >> 33;
      cpu_hits += (x * x + y * y < (1ULL << 62));
    }
  printf("pi  : gpu hits=%llu cpu hits=%llu -> %s ; estimate = %.5f (std error ~ %.5f)\n", gpu_hits, cpu_hits,
         gpu_hits == cpu_hits ? "EXACT MATCH" : "MISMATCH", 4.0 * gpu_hits / total, 4.0 * sqrt(0.7854 * 0.2146 / total));

  // ---------- option ----------
  const double S0 = 100, K = 100, r = 0.05, sigma = 0.2, T = 1.0;
  double *d_s1, *d_s2;
  CUDA_CHECK(cudaMalloc(&d_s1, blocks * sizeof(double))); CUDA_CHECK(cudaMalloc(&d_s2, blocks * sizeof(double)));
  option_kernel<<<blocks, BLOCK>>>(seed, per, S0, K, r, sigma, T, d_s1, d_s2);
  CUDA_CHECK(cudaGetLastError());
  std::vector<double> a(blocks), b(blocks);
  CUDA_CHECK(cudaMemcpy(a.data(), d_s1, blocks * sizeof(double), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(b.data(), d_s2, blocks * sizeof(double), cudaMemcpyDeviceToHost));
  double S1 = 0, S2 = 0;
  for (int i = 0; i < blocks; ++i) { S1 += a[i]; S2 += b[i]; }
  double mean = S1 / total, var = S2 / total - mean * mean;
  double disc = exp(-r * T);
  double price = disc * mean, stderr_ = disc * sqrt(var / total);
  // Closed-form Black-Scholes call (CPU reference)
  double d1 = (log(S0 / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * sqrt(T)), d2 = d1 - sigma * sqrt(T);
  double bs = S0 * norm_cdf(d1) - K * disc * norm_cdf(d2);
  printf("call: MC price = %.4f +/- %.4f (1 std err); Black-Scholes = %.4f -> %s (within 4 std err?)\n", price, stderr_, bs,
         fabs(price - bs) < 4 * stderr_ ? "PASS" : "FAIL");
  cudaFree(d_hits); cudaFree(d_s1); cudaFree(d_s2);
  return 0;
}
