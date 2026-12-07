// fft.cu -- iterative radix-2 Cooley-Tukey FFT on the GPU (bit-reversal + log2(N) butterfly stages).
// Build: nvcc -O2 -std=c++14 -o fft fft.cu
// Run:   ./fft
// NOTE: written without access to nvcc; not compiled by the author. Fix typos if your compiler complains.
// For production use cuFFT; this file exists to show the DESIGN (see README section 2).
//
// Forward DFT:  X[k] = sum_n x[n] * exp(-2*pi*i*n*k/N)
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <complex>
#include <algorithm>
#include <cuda_runtime.h>

#define CUDA_CHECK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1);} } while (0)

__device__ __forceinline__ float2 cmul(float2 a, float2 b) { return make_float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }
__device__ __forceinline__ float2 cadd(float2 a, float2 b) { return make_float2(a.x + b.x, a.y + b.y); }
__device__ __forceinline__ float2 csub(float2 a, float2 b) { return make_float2(a.x - b.x, a.y - b.y); }

// Step 1: permute input into bit-reversed order (out-of-place so there is no read/write hazard).
__global__ void bitrev_kernel(const float2* in, float2* out, int N, int logN) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N) return;
  unsigned r = __brev((unsigned)i) >> (32 - logN);   // reverse the low logN bits
  out[r] = in[i];
}

// Step 2: one butterfly stage. 'len' = size of the sub-DFTs being merged (2,4,8,...,N).
// Thread t (0..N/2-1) owns exactly one butterfly: pairs element i0 with i0+len/2.
__global__ void butterfly_stage(float2* a, int N, int len) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= N / 2) return;
  int half = len >> 1;
  int group = t / half;           // which sub-DFT pair
  int j = t - group * half;       // position inside the half
  int i0 = group * len + j;
  int i1 = i0 + half;
  float s, c;
  sincospif(-2.0f * (float)j / (float)len, &s, &c);   // twiddle w = exp(-2*pi*i*j/len) = cos + i sin
  float2 w = make_float2(c, s);
  float2 u = a[i0];
  float2 v = cmul(a[i1], w);
  a[i0] = cadd(u, v);
  a[i1] = csub(u, v);
}

static void gpu_fft(float2* d_in, float2* d_work, int N, int logN) {
  int bs = 256;
  bitrev_kernel<<<(N + bs - 1) / bs, bs>>>(d_in, d_work, N, logN);
  for (int s = 1; s <= logN; ++s) {                    // log2(N) kernel launches; each is N/2 butterflies
    int len = 1 << s;
    butterfly_stage<<<(N / 2 + bs - 1) / bs, bs>>>(d_work, N, len);
  }
}

// CPU reference: naive O(N^2) DFT in double precision.
static void cpu_dft(const std::vector<std::complex<double>>& x, std::vector<std::complex<double>>& X) {
  int N = (int)x.size();
  const double PI = 3.14159265358979323846;
  for (int k = 0; k < N; ++k) {
    std::complex<double> acc(0, 0);
    for (int n = 0; n < N; ++n) {
      double ang = -2.0 * PI * (double)((long long)n * k % N) / N;   // reduce n*k mod N for accuracy
      acc += x[n] * std::complex<double>(cos(ang), sin(ang));
    }
    X[k] = acc;
  }
}

int main() {
  // --- Tiny hand-checkable case: x = [1,2,3,4]  =>  X = [10, -2+2i, -2, -2-2i]
  {
    float2 h[4] = {{1, 0}, {2, 0}, {3, 0}, {4, 0}}, o[4];
    float2 *d_in, *d_w;
    CUDA_CHECK(cudaMalloc(&d_in, sizeof(h))); CUDA_CHECK(cudaMalloc(&d_w, sizeof(h)));
    CUDA_CHECK(cudaMemcpy(d_in, h, sizeof(h), cudaMemcpyHostToDevice));
    gpu_fft(d_in, d_w, 4, 2);
    CUDA_CHECK(cudaMemcpy(o, d_w, sizeof(o), cudaMemcpyDeviceToHost));
    printf("N=4 result: ");
    for (int k = 0; k < 4; ++k) printf("(%.3f,%.3f) ", o[k].x, o[k].y);
    printf("\nexpected  : (10,0) (-2,2) (-2,0) (-2,-2)\n");
    cudaFree(d_in); cudaFree(d_w);
  }
  // --- Larger random test vs naive DFT
  const int logN = 10, N = 1 << logN;
  std::vector<std::complex<double>> x(N), X(N);
  std::vector<float2> hx(N), hy(N);
  srand(1);
  for (int i = 0; i < N; ++i) {
    double re = (rand() / (double)RAND_MAX) - 0.5, im = (rand() / (double)RAND_MAX) - 0.5;
    x[i] = {re, im}; hx[i] = make_float2((float)re, (float)im);
  }
  cpu_dft(x, X);
  float2 *d_in, *d_w;
  CUDA_CHECK(cudaMalloc(&d_in, N * sizeof(float2))); CUDA_CHECK(cudaMalloc(&d_w, N * sizeof(float2)));
  CUDA_CHECK(cudaMemcpy(d_in, hx.data(), N * sizeof(float2), cudaMemcpyHostToDevice));
  gpu_fft(d_in, d_w, N, logN);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaMemcpy(hy.data(), d_w, N * sizeof(float2), cudaMemcpyDeviceToHost));
  double maxerr = 0, maxmag = 0;
  for (int k = 0; k < N; ++k) {
    maxerr = std::max(maxerr, std::abs(std::complex<double>(hy[k].x, hy[k].y) - X[k]));
    maxmag = std::max(maxmag, std::abs(X[k]));
  }
  printf("N=%d max abs err = %g (max |X| = %g)  -> %s\n", N, maxerr, maxmag, maxerr < 1e-3 * maxmag ? "PASS" : "FAIL");
  cudaFree(d_in); cudaFree(d_w);
  return 0;
}
