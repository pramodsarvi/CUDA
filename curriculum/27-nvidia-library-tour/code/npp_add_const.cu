// npp_add_const.cu  --  NPP (NVIDIA Performance Primitives): image-style ops on 8-bit pixels.
// UNTESTED in the authoring environment. NPP has MANY functions with long suffix-encoded names;
// the signature below is from memory -- verify nppiAddC_8u_C1RSfs against the NPP docs for your CUDA version.
//
// Build:  nvcc -O2 npp_add_const.cu -o npp_add_const -lnppc -lnppial
//         (NPP is split into several libs: nppc = core, nppial = arithmetic/logical, nppig = geometry, etc.)
// Run:    ./npp_add_const
//
// Name decoder: nppiAddC_8u_C1RSfs = nppi (image) Add Constant, 8u (unsigned 8-bit), C1 (1 channel),
//               R (ROI = region of interest), Sfs (output scaled by 2^-scaleFactor, saturating).
// Expected: every pixel 100 + 50 = 150 ; with 200 + 100 it saturates to 255 (no wraparound).

#include <cstdio>
#include <vector>
#include <cuda_runtime.h>
#include <npp.h>

int main() {
  const int W = 64, H = 32;
  int step = 0, stepDst = 0;                      // row pitch in BYTES, chosen by NPP for alignment
  Npp8u *dSrc = nppiMalloc_8u_C1(W, H, &step);
  Npp8u *dDst = nppiMalloc_8u_C1(W, H, &stepDst);
  std::vector<Npp8u> h(W * H, 100);
  cudaMemcpy2D(dSrc, step, h.data(), W, W, H, cudaMemcpyHostToDevice);   // pitched copy

  NppiSize roi = { W, H };
  NppStatus s = nppiAddC_8u_C1RSfs(dSrc, step, (Npp8u)50, dDst, stepDst, roi, /*scaleFactor=*/0);
  printf("status=%d (0 = NPP_SUCCESS)\n", (int)s);
  cudaMemcpy2D(h.data(), W, dDst, stepDst, W, H, cudaMemcpyDeviceToHost);
  printf("pixel[0] = %d (expected 150)\n", (int)h[0]);

  nppiFree(dSrc); nppiFree(dDst);
  return 0;
}
