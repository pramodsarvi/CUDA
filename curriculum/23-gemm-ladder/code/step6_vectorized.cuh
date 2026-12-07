// step6_vectorized.cuh -- Step 6: float4 (128-bit) global loads + transposed A tile in smem. verified on GPU (RTX 4070, CUDA 13.0).
// Changes vs step 5:
//  (a) Global->smem copies use float4: 1 instruction moves 16 bytes (fewer instructions, wider transactions).
//  (b) A tile is stored TRANSPOSED in smem (As[k][m]) so that the inner loop reads TM consecutive
//      floats (could be vectorised into LDS.128 by the compiler) instead of stride-BK reads.
//  (c) C is written with float4.
// Requires: M,N multiples of 128, K multiple of 8 (and base pointers 16-byte aligned: cudaMalloc is).
// Launch: dim3 block(256); dim3 grid(CEIL_DIV(N,128), CEIL_DIV(M,128));
#pragma once
template <int BM, int BN, int BK, int TM, int TN>
__global__ void __launch_bounds__((BM * BN) / (TM * TN))
sgemm_vec(int M, int N, int K, float alpha, const float* A, const float* B, float beta, float* C) {
  static_assert((BM * BK) / 4 == (BM * BN) / (TM * TN), "one float4 of A per thread");
  static_assert((BK * BN) / 4 == (BM * BN) / (TM * TN), "one float4 of B per thread");
  __shared__ __align__(16) float As[BK * BM];     // transposed: As[k*BM + m]
  __shared__ __align__(16) float Bs[BK * BN];
  const int tid = threadIdx.x;
  const int threadCol = tid % (BN / TN);
  const int threadRow = tid / (BN / TN);
  A += blockIdx.y * BM * K;
  B += blockIdx.x * BN;
  C += blockIdx.y * BM * N + blockIdx.x * BN;
  const int iRA = tid / (BK / 4), iCA = tid % (BK / 4);   // A tile: BM rows x BK/4 float4
  const int iRB = tid / (BN / 4), iCB = tid % (BN / 4);   // B tile: BK rows x BN/4 float4
  float acc[TM][TN] = {};
  float rM[TM], rN[TN];
  for (int k0 = 0; k0 < K; k0 += BK) {
    float4 a4 = *reinterpret_cast<const float4*>(&A[iRA * K + iCA * 4]);
    As[(iCA * 4 + 0) * BM + iRA] = a4.x;         // scatter-transpose into smem
    As[(iCA * 4 + 1) * BM + iRA] = a4.y;
    As[(iCA * 4 + 2) * BM + iRA] = a4.z;
    As[(iCA * 4 + 3) * BM + iRA] = a4.w;
    *reinterpret_cast<float4*>(&Bs[iRB * BN + iCB * 4]) =
        *reinterpret_cast<const float4*>(&B[iRB * N + iCB * 4]);
    __syncthreads();
    A += BK; B += BK * N;
    for (int d = 0; d < BK; ++d) {
      #pragma unroll
      for (int i = 0; i < TM; ++i) rM[i] = As[d * BM + threadRow * TM + i];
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
    for (int j = 0; j < TN; j += 4) {
      float4* cp = reinterpret_cast<float4*>(&C[(threadRow * TM + i) * N + threadCol * TN + j]);
      float4 c = *cp;
      c.x = alpha * acc[i][j + 0] + beta * c.x;  c.y = alpha * acc[i][j + 1] + beta * c.y;
      c.z = alpha * acc[i][j + 2] + beta * c.z;  c.w = alpha * acc[i][j + 3] + beta * c.w;
      *cp = c;
    }
}
