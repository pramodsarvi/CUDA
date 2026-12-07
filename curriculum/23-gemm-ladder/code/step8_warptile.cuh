// step8_warptile.cuh -- Step 8: warp-organised tiling, BK=16. verified on GPU (RTX 4070, CUDA 13.0).
// Hierarchy:  block tile 128x128  ->  8 warps (2 along M x 4 along N), each warp owns a 64x32 tile
//             warp tile 64x32     ->  32 lanes (8 along M x 4 along N), each lane owns an 8x8 patch.
// Why bother: making the warp the explicit unit lets you reason about which smem addresses the 32
// lanes touch in ONE instruction (bank conflicts / broadcasts) and lets later versions (tensor cores,
// CUTLASS) slot in a warp-level MMA instead of the per-lane FMA loop. Gains over step 6/7 are
// typically modest; do not expect a big jump -- measure.
// Requires M,N multiples of 128, K multiple of 16. Launch: dim3 block(256); grid as step 6.
#pragma once
template <int BM, int BN, int BK, int WM, int WN, int TM, int TN>
__global__ void __launch_bounds__(256)
sgemm_warptile(int M, int N, int K, float alpha, const float* A, const float* B, float beta, float* C) {
  constexpr int NT = 256;
  static_assert((BM / WM) * (BN / WN) * 32 == NT, "warps must tile the block");
  static_assert((WM / TM) * (WN / TN) == 32, "lanes must tile the warp");
  static_assert(TM % 4 == 0 && TN % 4 == 0 && BK % 4 == 0, "float4 paths");
  __shared__ __align__(16) float As[BK * BM];    // transposed A tile: As[k*BM + m]
  __shared__ __align__(16) float Bs[BK * BN];
  const int tid = threadIdx.x;
  const int warp = tid / 32, lane = tid % 32;
  const int warpRow = warp / (BN / WN), warpCol = warp % (BN / WN);
  const int laneRow = lane / (WN / TN),  laneCol = lane % (WN / TN);
  const int rowBase = warpRow * WM + laneRow * TM;   // first C row (within block tile) of this lane
  const int colBase = warpCol * WN + laneCol * TN;   // first C col
  A += blockIdx.y * BM * K;
  B += blockIdx.x * BN;
  C += blockIdx.y * BM * N + blockIdx.x * BN;
  constexpr int A4_PER_ROW = BK / 4, B4_PER_ROW = BN / 4;
  const int iRA = tid / A4_PER_ROW, iCA = tid % A4_PER_ROW, strideA = NT / A4_PER_ROW;
  const int iRB = tid / B4_PER_ROW, iCB = tid % B4_PER_ROW, strideB = NT / B4_PER_ROW;
  float acc[TM][TN] = {};
  float rM[TM], rN[TN];
  for (int k0 = 0; k0 < K; k0 += BK) {
    for (int o = 0; o < BM; o += strideA) {
      float4 a4 = *reinterpret_cast<const float4*>(&A[(iRA + o) * K + iCA * 4]);
      As[(iCA * 4 + 0) * BM + iRA + o] = a4.x;  As[(iCA * 4 + 1) * BM + iRA + o] = a4.y;
      As[(iCA * 4 + 2) * BM + iRA + o] = a4.z;  As[(iCA * 4 + 3) * BM + iRA + o] = a4.w;
    }
    for (int o = 0; o < BK; o += strideB)
      *reinterpret_cast<float4*>(&Bs[(iRB + o) * BN + iCB * 4]) =
          *reinterpret_cast<const float4*>(&B[(iRB + o) * N + iCB * 4]);
    __syncthreads();
    A += BK; B += BK * N;
    for (int d = 0; d < BK; ++d) {
      #pragma unroll
      for (int i = 0; i < TM; i += 4) {
        float4 t = *reinterpret_cast<const float4*>(&As[d * BM + rowBase + i]);
        rM[i] = t.x; rM[i + 1] = t.y; rM[i + 2] = t.z; rM[i + 3] = t.w;
      }
      #pragma unroll
      for (int j = 0; j < TN; j += 4) {
        float4 t = *reinterpret_cast<const float4*>(&Bs[d * BN + colBase + j]);
        rN[j] = t.x; rN[j + 1] = t.y; rN[j + 2] = t.z; rN[j + 3] = t.w;
      }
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
      float4* cp = reinterpret_cast<float4*>(&C[(rowBase + i) * N + colBase + j]);
      float4 c = *cp;
      c.x = alpha * acc[i][j + 0] + beta * c.x;  c.y = alpha * acc[i][j + 1] + beta * c.y;
      c.z = alpha * acc[i][j + 2] + beta * c.z;  c.w = alpha * acc[i][j + 3] + beta * c.w;
      *cp = c;
    }
}
