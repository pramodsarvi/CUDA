// step5_blocktile2d.cuh -- Step 5: 2D register blocking (outer products). verified on GPU (RTX 4070, CUDA 13.0).
// Block tile 128x128, BK=8, each thread owns an 8x8 patch of C (TM=TN=8) => 256 threads.
// Per k step: load 8 values of A-column + 8 of B-row into registers (16 smem loads), do 64 FMAs
// (0.25 loads/FMA). This is a rank-1 update (outer product) of the register patch.
// Launch: dim3 block(256); dim3 grid(CEIL_DIV(N,128), CEIL_DIV(M,128));
// Requires M,N multiples of 128 and K multiple of 8.
#pragma once
template <int BM, int BN, int BK, int TM, int TN>
__global__ void __launch_bounds__((BM * BN) / (TM * TN))
sgemm_blocktile2d(int M, int N, int K, float alpha, const float* A, const float* B, float beta, float* C) {
  constexpr int NT = (BM * BN) / (TM * TN);      // threads per block (256)
  __shared__ float As[BM * BK];
  __shared__ float Bs[BK * BN];
  const int tid = threadIdx.x;
  const int threadCol = tid % (BN / TN);
  const int threadRow = tid / (BN / TN);
  A += blockIdx.y * BM * K;
  B += blockIdx.x * BN;
  C += blockIdx.y * BM * N + blockIdx.x * BN;
  // Cooperative loading: NT threads must cover BM*BK (A) and BK*BN (B) elements -> several passes.
  const int iRA = tid / BK, iCA = tid % BK, strideA = NT / BK;
  const int iRB = tid / BN, iCB = tid % BN, strideB = NT / BN;
  float acc[TM][TN] = {};
  float rM[TM], rN[TN];
  for (int k0 = 0; k0 < K; k0 += BK) {
    for (int o = 0; o < BM; o += strideA) As[(iRA + o) * BK + iCA] = A[(iRA + o) * K + iCA];
    for (int o = 0; o < BK; o += strideB) Bs[(iRB + o) * BN + iCB] = B[(iRB + o) * N + iCB];
    __syncthreads();
    A += BK; B += BK * N;
    for (int d = 0; d < BK; ++d) {
      #pragma unroll
      for (int i = 0; i < TM; ++i) rM[i] = As[(threadRow * TM + i) * BK + d];
      #pragma unroll
      for (int j = 0; j < TN; ++j) rN[j] = Bs[d * BN + threadCol * TN + j];
      #pragma unroll
      for (int i = 0; i < TM; ++i)
        #pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] += rM[i] * rN[j];
    }
    __syncthreads();
  }
  #pragma unroll
  for (int i = 0; i < TM; ++i)
    #pragma unroll
    for (int j = 0; j < TN; ++j) {
      float& c = C[(threadRow * TM + i) * N + threadCol * TN + j];
      c = alpha * acc[i][j] + beta * c;
    }
}
