// cufft_demo.cu  --  1D complex-to-complex FFT: find the frequency of a sine wave.
// Verified on GPU (RTX 4070, CUDA 13.0; see results/).
//
// Build:  nvcc -O2 cufft_demo.cu -o cufft_demo -lcufft
// Run:    ./cufft_demo
//
// Expected: signal = sin(2*pi*50*t) sampled at N=1024 points over 1 second (so fs=1024 Hz).
// The magnitude spectrum should peak at bin 50 (and mirror bin 974) with magnitude ~ N/2 = 512.
// Note: cuFFT is UNNORMALIZED: forward then inverse returns N * original.

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <cuda_runtime.h>
#include <cufft.h>

int main() {
  const int N = 1024;
  std::vector<cufftComplex> h(N);              // cufftComplex is float2 {x=real, y=imag}
  for (int i = 0; i < N; ++i) {
    h[i].x = sinf(2.0f * 3.14159265f * 50.0f * i / N);
    h[i].y = 0.0f;
  }
  cufftComplex *d;
  cudaMalloc(&d, N * sizeof(cufftComplex));
  cudaMemcpy(d, h.data(), N * sizeof(cufftComplex), cudaMemcpyHostToDevice);

  cufftHandle plan;                            // a plan = chosen algorithm + twiddles; reuse it!
  if (cufftPlan1d(&plan, N, CUFFT_C2C, /*batch=*/1) != CUFFT_SUCCESS) { printf("plan failed\n"); return 1; }
  if (cufftExecC2C(plan, d, d, CUFFT_FORWARD) != CUFFT_SUCCESS)        { printf("exec failed\n"); return 1; } // in-place
  cudaMemcpy(h.data(), d, N * sizeof(cufftComplex), cudaMemcpyDeviceToHost);

  int best = 0; float bm = 0;
  for (int k = 0; k < N / 2; ++k) {            // only first half is unique for real input
    float m = sqrtf(h[k].x * h[k].x + h[k].y * h[k].y);
    if (m > bm) { bm = m; best = k; }
  }
  printf("peak bin = %d (expected 50), magnitude = %.1f (expected ~512)\n", best, bm);

  cufftDestroy(plan);
  cudaFree(d);
  return 0;
}
