// 03_cute_sgemm.cu - A complete FP32 GEMM written with CuTe (structure follows the
// CuTe tutorial "sgemm_1" in the CUTLASS repo; re-derived here, verified on GPU (RTX 4070, CUDA 13.0) in this environment).
//
// Build: nvcc -std=c++17 -O3 -I$CUTLASS/include -arch=sm_80 -o cute_sgemm 03_cute_sgemm.cu
//        (use your GPU's arch; e.g. sm_86, sm_89, sm_90)
// Run:   ./cute_sgemm
// Expect: "max abs err" around 1e-3 or smaller for K=256 with values in [-1,1] (FP32 summation order differs).
//
// Computes C(M,N) = alpha * A(M,K) * B(K,N) + beta * C, where we store:
//   A as M x K column-major   (stride (1, M))
//   B as N x K column-major   (i.e. B^T, so B_(n,k) at n + k*N)    -- "NT" GEMM
//   C as M x N column-major
// Block tile 128x128x8; 256 threads; each thread owns an 8x8 sub-tile of C (16x16 thread grid).
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <cuda_runtime.h>
#include <cute/tensor.hpp>
using namespace cute;

template <class ProblemShape, class CtaTiler,
          class TA, class AStride, class ASmemLayout, class AThreadLayout,
          class TB, class BStride, class BSmemLayout, class BThreadLayout,
          class TC, class CStride,                    class CThreadLayout>
__global__ static void gemm_device(ProblemShape shape_MNK, CtaTiler cta_tiler,
        TA const* A, AStride dA, ASmemLayout sA_layout, AThreadLayout tA,
        TB const* B, BStride dB, BSmemLayout sB_layout, BThreadLayout tB,
        TC*       C, CStride dC,                         CThreadLayout tC,
        float alpha, float beta)
{
  // 1. Wrap the raw pointers as global-memory tensors (pointer + layout).
  Tensor mA = make_tensor(make_gmem_ptr(A), select<0,2>(shape_MNK), dA);  // (M,K)
  Tensor mB = make_tensor(make_gmem_ptr(B), select<1,2>(shape_MNK), dB);  // (N,K)
  Tensor mC = make_tensor(make_gmem_ptr(C), select<0,1>(shape_MNK), dC);  // (M,N)

  // 2. This CTA's tile of each matrix. Step<_1,X,_1> means: tiler mode0->M, skip N, mode2->K.
  auto cta_coord = make_coord(blockIdx.x, blockIdx.y, _);                  // _ keeps the K-tile mode
  Tensor gA = local_tile(mA, cta_tiler, cta_coord, Step<_1, X,_1>{});      // (BLK_M,BLK_K,k)
  Tensor gB = local_tile(mB, cta_tiler, cta_coord, Step< X,_1,_1>{});      // (BLK_N,BLK_K,k)
  Tensor gC = local_tile(mC, cta_tiler, cta_coord, Step<_1,_1, X>{});      // (BLK_M,BLK_N)

  // 3. Shared memory tiles.
  __shared__ TA smemA[cosize_v<ASmemLayout>];
  __shared__ TB smemB[cosize_v<BSmemLayout>];
  Tensor sA = make_tensor(make_smem_ptr(smemA), sA_layout);                // (BLK_M,BLK_K)
  Tensor sB = make_tensor(make_smem_ptr(smemB), sB_layout);                // (BLK_N,BLK_K)

  // 4. Partition tiles across threads. local_partition(tensor, thread_layout, thread_id)
  //    gives each thread the sub-tensor it handles under that thread layout.
  Tensor tAgA = local_partition(gA, tA, threadIdx.x);                      // (THR_M,THR_K,k)
  Tensor tAsA = local_partition(sA, tA, threadIdx.x);                      // (THR_M,THR_K)
  Tensor tBgB = local_partition(gB, tB, threadIdx.x);
  Tensor tBsB = local_partition(sB, tB, threadIdx.x);

  // Compute-phase partitioning uses the C thread layout; project away the unused mode.
  Tensor tCsA = local_partition(sA, tC, threadIdx.x, Step<_1, X>{});       // (THR_M,BLK_K)
  Tensor tCsB = local_partition(sB, tC, threadIdx.x, Step< X,_1>{});       // (THR_N,BLK_K)
  Tensor tCgC = local_partition(gC, tC, threadIdx.x, Step<_1,_1>{});       // (THR_M,THR_N)

  Tensor tCrC = make_tensor_like(tCgC);                                    // register accumulators
  clear(tCrC);

  // 5. Main loop over K tiles: gmem -> smem, sync, FMA, sync.
  int k_tile_max = size<2>(tAgA);
  for (int k = 0; k < k_tile_max; ++k) {
    copy(tAgA(_,_,k), tAsA);
    copy(tBgB(_,_,k), tBsB);
    __syncthreads();                       // smem tile fully written before anyone reads it
    gemm(tCsA, tCsB, tCrC);                // tCrC += tCsA * tCsB^T over the BLK_K mode
    __syncthreads();                       // everyone done reading before next overwrite
  }

  // 6. Epilogue: C = alpha*acc + beta*C
  axpby(alpha, tCrC, beta, tCgC);
}

int main() {
  int M = 1024, N = 1024, K = 256;                    // multiples of 128 / 128 / 8 (no bounds checks here)
  std::vector<float> hA(M*K), hB(N*K), hC(M*N, 0.f), hRef(M*N, 0.f);
  for (auto& x : hA) x = 2.f * rand() / RAND_MAX - 1.f;
  for (auto& x : hB) x = 2.f * rand() / RAND_MAX - 1.f;

  float *dA, *dB, *dC;
  cudaMalloc(&dA, hA.size()*4); cudaMalloc(&dB, hB.size()*4); cudaMalloc(&dC, hC.size()*4);
  cudaMemcpy(dA, hA.data(), hA.size()*4, cudaMemcpyHostToDevice);
  cudaMemcpy(dB, hB.data(), hB.size()*4, cudaMemcpyHostToDevice);
  cudaMemset(dC, 0, hC.size()*4);

  auto prob  = make_shape(M, N, K);
  auto bM = Int<128>{}; auto bN = Int<128>{}; auto bK = Int<8>{};
  auto tiler = make_shape(bM, bN, bK);
  auto dA_s  = make_stride(Int<1>{}, M);              // A(m,k) at m + k*M
  auto dB_s  = make_stride(Int<1>{}, N);              // B(n,k) at n + k*N
  auto dC_s  = make_stride(Int<1>{}, M);              // C(m,n) at m + n*M
  auto sA_l  = make_layout(make_shape(bM, bK));       // default col-major (bM,bK)
  auto sB_l  = make_layout(make_shape(bN, bK));
  auto tA    = make_layout(make_shape(Int<32>{}, Int<8>{}));   // 256 threads load A tile 128x8: 4x1 each
  auto tB    = make_layout(make_shape(Int<32>{}, Int<8>{}));
  auto tC    = make_layout(make_shape(Int<16>{}, Int<16>{}));  // 256 threads compute: 8x8 each

  dim3 block(size(tC));                                // 256
  dim3 grid(size(ceil_div(M, bM)), size(ceil_div(N, bN)));
  gemm_device<<<grid, block>>>(prob, tiler, dA, dA_s, sA_l, tA, dB, dB_s, sB_l, tB, dC, dC_s, tC, 1.f, 0.f);
  cudaError_t e = cudaDeviceSynchronize();
  if (e != cudaSuccess) { printf("CUDA error: %s\n", cudaGetErrorString(e)); return 1; }
  cudaMemcpy(hC.data(), dC, hC.size()*4, cudaMemcpyDeviceToHost);

  // CPU reference on a sample of entries (full ref is slow)
  double max_err = 0;
  for (int s = 0; s < 2000; ++s) {
    int m = rand() % M, n = rand() % N; double acc = 0;
    for (int k = 0; k < K; ++k) acc += (double)hA[m + k*M] * hB[n + k*N];
    max_err = fmax(max_err, fabs(acc - hC[m + n*M]));
  }
  printf("max abs err (sampled) = %g\n", max_err);
  cudaFree(dA); cudaFree(dB); cudaFree(dC);
  return 0;
}
