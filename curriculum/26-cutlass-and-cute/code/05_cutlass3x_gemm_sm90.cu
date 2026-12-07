// 05_cutlass3x_gemm_sm90.cu - CUTLASS 3.x style GEMM via CollectiveBuilder (Hopper, sm_90a).
// NOT run in the RTX 4070 verification (needs hardware or a server it lacks; see results/results.tsv: SKIP). It is also the MOST version-sensitive file in this module. The 3.x API has shifted between
// releases; treat this as a map and diff it against the CUTLASS examples "48_hopper_warp_specialized_gemm"
// and "49_hopper_gemm_with_collective_builder". Needs an H100/H200-class GPU and CUDA 12+.
//
// Build: nvcc -std=c++17 -O3 -I$CUTLASS/include -I$CUTLASS/tools/util/include -arch=sm_90a -o cutlass3x 05_cutlass3x_gemm_sm90.cu
// Run:   ./cutlass3x
#include <cstdio>
#include <cuda_runtime.h>
#include <cutlass/cutlass.h>
#include <cutlass/numeric_types.h>
#include <cute/tensor.hpp>
#include <cutlass/gemm/device/gemm_universal_adapter.h>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/epilogue/collective/collective_builder.hpp>
#include <cutlass/gemm/kernel/gemm_universal.hpp>
#include <cutlass/util/packed_stride.hpp>
#include <cutlass/util/device_memory.h>

using namespace cute;

using ElementA = cutlass::half_t;  using LayoutA = cutlass::layout::RowMajor;     static constexpr int AlignA = 8; // 8 x 16-bit = 16 bytes
using ElementB = cutlass::half_t;  using LayoutB = cutlass::layout::ColumnMajor;  static constexpr int AlignB = 8;
using ElementC = float;            using LayoutC = cutlass::layout::RowMajor;     static constexpr int AlignC = 4;
using ElementAcc = float;

using TileShape    = Shape<_128, _128, _64>;   // CTA tile (M,N,K) - a 3.x "threadblock" tile
using ClusterShape = Shape<_1, _1, _1>;        // thread-block cluster; try _2,_1,_1 for multicast

using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
    cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp,
    TileShape, ClusterShape, cutlass::epilogue::collective::EpilogueTileAuto,
    ElementAcc, ElementAcc,
    ElementC, LayoutC, AlignC,
    ElementC, LayoutC, AlignC,
    cutlass::epilogue::collective::EpilogueScheduleAuto>::CollectiveOp;

using CollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
    cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp,
    ElementA, LayoutA, AlignA,
    ElementB, LayoutB, AlignB,
    ElementAcc,
    TileShape, ClusterShape,
    cutlass::gemm::collective::StageCountAutoCarveout<
        static_cast<int>(sizeof(typename CollectiveEpilogue::SharedStorage))>,
    cutlass::gemm::collective::KernelScheduleAuto>::CollectiveOp;

using GemmKernel = cutlass::gemm::kernel::GemmUniversal<Shape<int,int,int>, CollectiveMainloop, CollectiveEpilogue>;
using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;

// NOTE: newer 3.x releases use a 4-mode problem shape Shape<int,int,int,int> (M,N,K,L batch) and
// {M, N, K, 1}; if this does not compile, change the shape types here to match the example you diffed against.
int main() {
  { int dev = 0, major = 0; cudaGetDevice(&dev); cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    if (major != 9) { printf("SKIP: this CUTLASS 3.x kernel uses Hopper TMA/WGMMA (sm_90a); this GPU is sm_%d.x\n", major); return 0; } }
  int M = 4096, N = 4096, K = 4096;
  using StrideA = typename Gemm::GemmKernel::StrideA;
  using StrideB = typename Gemm::GemmKernel::StrideB;
  using StrideC = typename Gemm::GemmKernel::StrideC;
  using StrideD = typename Gemm::GemmKernel::StrideD;
  auto sA = cutlass::make_cute_packed_stride(StrideA{}, cute::make_shape(M, K, 1));
  auto sB = cutlass::make_cute_packed_stride(StrideB{}, cute::make_shape(N, K, 1));
  auto sC = cutlass::make_cute_packed_stride(StrideC{}, cute::make_shape(M, N, 1));
  auto sD = cutlass::make_cute_packed_stride(StrideD{}, cute::make_shape(M, N, 1));

  cutlass::DeviceAllocation<ElementA> A(size_t(M)*K);
  cutlass::DeviceAllocation<ElementB> B(size_t(N)*K);
  cutlass::DeviceAllocation<ElementC> C(size_t(M)*N), D(size_t(M)*N);
  // NOTE: buffers are uninitialised; this file demonstrates plumbing, not numerics.

  typename Gemm::Arguments args{
      cutlass::gemm::GemmUniversalMode::kGemm, {M, N, K},
      {A.get(), sA, B.get(), sB},
      {{1.f, 0.f}, C.get(), sC, D.get(), sD}};

  Gemm gemm;
  size_t ws = Gemm::get_workspace_size(args);
  cutlass::DeviceAllocation<uint8_t> workspace(ws);
  if (gemm.can_implement(args) != cutlass::Status::kSuccess) { printf("can_implement failed\n"); return 1; }
  if (gemm.initialize(args, workspace.get()) != cutlass::Status::kSuccess) { printf("initialize failed\n"); return 1; }

  cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
  gemm.run();                                  // warm-up
  cudaEventRecord(t0);
  for (int i = 0; i < 20; ++i) gemm.run();
  cudaEventRecord(t1); cudaEventSynchronize(t1);
  float ms; cudaEventElapsedTime(&ms, t0, t1); ms /= 20;
  printf("avg %.3f ms -> %.1f TFLOP/s (2*M*N*K / time)\n", ms, 2.0*M*N*K / (ms*1e-3) / 1e12);
  return 0;
}
