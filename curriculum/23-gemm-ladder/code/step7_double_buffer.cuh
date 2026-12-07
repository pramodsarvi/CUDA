// step7_double_buffer.cuh -- Step 7: double buffering with cp.async (Ampere sm_80+). verified on GPU (RTX 4070, CUDA 13.0).
// Idea: while the block computes on tile t (buffer t&1) the hardware copies tile t+1 into the other
// buffer, so global-memory latency hides behind math. cp.async copies global->shared WITHOUT passing
// through registers, which is why the copy can truly overlap compute.
// Uses the CUDA pipeline primitives from <cuda_pipeline.h>: __pipeline_memcpy_async,
// __pipeline_commit, __pipeline_wait_prior  (check the CUDA C++ Programming Guide, "Asynchronous
// Data Copies", if your toolkit version differs). Build with -arch=sm_80 (or higher).
// A tile is NOT transposed here (cp.async copies bytes as-is), so As is [BM][BK].
// Launch: dim3 block(256); dim3 grid(CEIL_DIV(N,128), CEIL_DIV(M,128)); same size limits as step 6.
#pragma once
#include <cuda_pipeline.h>
template <int BM, int BN, int BK, int TM, int TN>
__global__ void __launch_bounds__((BM * BN) / (TM * TN))
sgemm_dbuf(int M, int N, int K, float alpha, const float* A, const float* B, float beta, float* C) {
  static_assert((BM * BK) / 4 == (BM * BN) / (TM * TN), "one 16B chunk of A per thread");
  static_assert((BK * BN) / 4 == (BM * BN) / (TM * TN), "one 16B chunk of B per thread");
  __shared__ __align__(16) float As[2][BM * BK];   // 2 buffers
  __shared__ __align__(16) float Bs[2][BK * BN];
  const int tid = threadIdx.x;
  const int threadCol = tid % (BN / TN);
  const int threadRow = tid / (BN / TN);
  A += blockIdx.y * BM * K;
  B += blockIdx.x * BN;
  C += blockIdx.y * BM * N + blockIdx.x * BN;
  const int iRA = tid / (BK / 4), iCA = tid % (BK / 4);
  const int iRB = tid / (BN / 4), iCB = tid % (BN / 4);

  auto issue_tile = [&](int buf, int k0) {         // each thread issues one 16-byte copy for A, one for B
    __pipeline_memcpy_async(&As[buf][iRA * BK + iCA * 4], &A[iRA * K + k0 + iCA * 4], 16);
    __pipeline_memcpy_async(&Bs[buf][iRB * BN + iCB * 4], &B[(k0 + iRB) * N + iCB * 4], 16);
    __pipeline_commit();                           // close this "group" of copies
  };

  float acc[TM][TN] = {};
  float rM[TM], rN[TN];
  const int tiles = K / BK;
  issue_tile(0, 0);                                // prologue: fetch tile 0
  for (int t = 0; t < tiles; ++t) {
    if (t + 1 < tiles) {
      issue_tile((t + 1) & 1, (t + 1) * BK);       // start fetching the NEXT tile ...
      __pipeline_wait_prior(1);                    // ... and wait only for the OLDER group (tile t)
    } else {
      __pipeline_wait_prior(0);                    // last tile: wait for everything
    }
    __syncthreads();                               // other threads' copies of tile t now visible
    const float* as = As[t & 1];
    const float* bs = Bs[t & 1];
    for (int d = 0; d < BK; ++d) {
      #pragma unroll
      for (int i = 0; i < TM; ++i) rM[i] = as[(threadRow * TM + i) * BK + d];
      #pragma unroll
      for (int j = 0; j < TN; ++j) rN[j] = bs[d * BN + threadCol * TN + j];
      #pragma unroll
      for (int i = 0; i < TM; ++i)
        #pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] += rM[i] * rN[j];
    }
    __syncthreads();   // everyone finished reading buffer t&1 before iteration t+1 overwrites it with tile t+2
  }
  #pragma unroll
  for (int i = 0; i < TM; ++i)
    #pragma unroll
    for (int j = 0; j < TN; j += 4) {
      float4* cp = reinterpret_cast<float4*>(&C[(threadRow * TM + i) * N + threadCol * TN + j]);
      float4 c = *cp;
      c.x = alpha * acc[i][j + 0] + beta * c.x;  c.y = alpha * acc[i][j + 1] + beta * c.y;
      c.z = alpha * acc[i][j + 2] + beta * c.z;  c.w = alpha * acc[i][j + 3] + beta * c.w;
      *cp = c;
    }
}
