// step4_blocktile1d.cuh -- Step 4: 1D register blocking. verified on GPU (RTX 4070, CUDA 13.0).
// Each thread now computes TM=8 outputs (a COLUMN of 8 C values). Block tile 64x64, BK=8.
// Threads per block = BM*BN/TM = 512.  Per k step a thread does 1 Bs load + 8 As loads for 8 FMAs
// (1.125 smem loads/FMA) instead of 2 loads/FMA in step 3.
// Launch: dim3 block(512); dim3 grid(CEIL_DIV(N,64), CEIL_DIV(M,64));
// Requires M,N multiples of 64 and K multiple of 8.
#pragma once
template <int BM, int BN, int BK, int TM>
__global__ void sgemm_blocktile1d(int M, int N, int K, float alpha, const float* A, const float* B,
                                  float beta, float* C) {
  static_assert(BM * BK == BM * BN / TM && BN * BK == BM * BN / TM,
                "this simple loader needs #threads == #elements of each tile (64x8 == 8x64 == 512)");
  __shared__ float As[BM * BK];
  __shared__ float Bs[BK * BN];
  const int tid = threadIdx.x;
  const int threadCol = tid % BN;
  const int threadRow = tid / BN;               // which group of TM rows
  A += blockIdx.y * BM * K;
  B += blockIdx.x * BN;
  C += blockIdx.y * BM * N + blockIdx.x * BN;
  const int innerRowA = tid / BK, innerColA = tid % BK;   // 1 element of A tile per thread
  const int innerRowB = tid / BN, innerColB = tid % BN;   // 1 element of B tile per thread
  float res[TM] = {0.f};                         // TM accumulators live in REGISTERS
  for (int k0 = 0; k0 < K; k0 += BK) {
    As[innerRowA * BK + innerColA] = A[innerRowA * K + innerColA];
    Bs[innerRowB * BN + innerColB] = B[innerRowB * N + innerColB];
    __syncthreads();
    A += BK; B += BK * N;
    for (int d = 0; d < BK; ++d) {
      const float b = Bs[d * BN + threadCol];    // loaded ONCE, reused TM times
      #pragma unroll
      for (int r = 0; r < TM; ++r) res[r] += As[(threadRow * TM + r) * BK + d] * b;
    }
    __syncthreads();
  }
  #pragma unroll
  for (int r = 0; r < TM; ++r) {
    float& c = C[(threadRow * TM + r) * N + threadCol];
    c = alpha * res[r] + beta * c;
  }
}
