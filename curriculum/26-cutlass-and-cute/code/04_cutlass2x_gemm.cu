// 04_cutlass2x_gemm.cu - CUTLASS 2.x style device-level GEMM (template parameter hierarchy).
// verified on GPU (RTX 4070, CUDA 13.0). Template parameter ORDER is from memory of cutlass/gemm/device/gemm.h;
// verify in your checkout and in the CUTLASS example "00_basic_gemm".
//
// Build: nvcc -std=c++17 -O3 -I$CUTLASS/include -I$CUTLASS/tools/util/include -arch=sm_80 -o cutlass2x 04_cutlass2x_gemm.cu
// Run:   ./cutlass2x
// Expect: "Status: success" and a few output values equal to K*0.5*0.25 = K/8 for the constant inputs below.
#include <cstdio>
#include <vector>
#include <cuda_runtime.h>
#include <cutlass/cutlass.h>
#include <cutlass/numeric_types.h>
#include <cutlass/gemm/device/gemm.h>

// (a) Simplest: SIMT FP32 with all defaults (CUDA cores, no tensor cores).
using GemmSimt = cutlass::gemm::device::Gemm<
    float, cutlass::layout::ColumnMajor,     // A
    float, cutlass::layout::ColumnMajor,     // B
    float, cutlass::layout::ColumnMajor>;    // C

// (b) Tensor-core FP16 -> FP32 on Ampere, with the tile hierarchy spelled out:
//     threadblock tile 128x128x32  ->  warp tile 64x64x32  ->  instruction 16x8x16 (mma.sync.m16n8k16)
using GemmTC = cutlass::gemm::device::Gemm<
    cutlass::half_t, cutlass::layout::RowMajor,       // A
    cutlass::half_t, cutlass::layout::ColumnMajor,    // B
    float,           cutlass::layout::RowMajor,       // C/D
    float,                                            // accumulator type
    cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<128, 128, 32>,           // ThreadblockShape
    cutlass::gemm::GemmShape<64, 64, 32>,             // WarpShape
    cutlass::gemm::GemmShape<16, 8, 16>>;             // InstructionShape

int main() {
  int M = 512, N = 512, K = 256;
  float alpha = 1.f, beta = 0.f;

  // ---- run (b) with constant inputs so the answer is checkable by hand ----
  std::vector<cutlass::half_t> hA(M*K, cutlass::half_t(0.5f)), hB(K*N, cutlass::half_t(0.25f));
  cutlass::half_t *dA, *dB; float *dC;
  cudaMalloc(&dA, hA.size()*2); cudaMalloc(&dB, hB.size()*2); cudaMalloc(&dC, M*N*4);
  cudaMemcpy(dA, hA.data(), hA.size()*2, cudaMemcpyHostToDevice);
  cudaMemcpy(dB, hB.data(), hB.size()*2, cudaMemcpyHostToDevice);
  cudaMemset(dC, 0, M*N*4);

  GemmTC gemm_op;
  // Arguments: problem size, {ptr, leading dim} for A, B, C (source), D (dest), {alpha, beta}
  GemmTC::Arguments args({M, N, K}, {dA, K}, {dB, K}, {dC, N}, {dC, N}, {alpha, beta});
  cutlass::Status st = gemm_op.can_implement(args);       // alignment / shape checks
  if (st != cutlass::Status::kSuccess) { printf("can_implement failed: %s\n", cutlassGetStatusString(st)); return 1; }
  st = gemm_op(args);                                      // initialize + run
  printf("Status: %s\n", cutlassGetStatusString(st));
  cudaDeviceSynchronize();

  std::vector<float> hC(M*N);
  cudaMemcpy(hC.data(), dC, M*N*4, cudaMemcpyDeviceToHost);
  printf("C[0]=%f C[last]=%f expected=%f\n", hC[0], hC[M*N-1], K * 0.5f * 0.25f);
  // Exercise: instantiate GemmSimt as well and compare timing with cudaEvent.
  (void)sizeof(GemmSimt);
  return 0;
}
