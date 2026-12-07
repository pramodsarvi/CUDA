// step3_smem.cuh -- Step 3: shared-memory tiling (BM=BN=BK=32). verified on GPU (RTX 4070, CUDA 13.0).
// A block of 32x32 threads computes a 32x32 tile of C. For each k-slab of width 32 the block
// cooperatively copies a 32x32 tile of A and of B into shared memory ONCE, then every thread
// reuses them 32 times. Global traffic drops 32x versus naive (each loaded float serves 32 FMAs).
// Launch: dim3 block(32*32) (1D, 1024 threads); dim3 grid(CEIL_DIV(N,32), CEIL_DIV(M,32));
// Requires M,N,K multiples of 32 (see gemm_bench.cu check).
#pragma once
template <int BS>
__global__ void sgemm_smem(int M, int N, int K, float alpha, const float* A, const float* B,
                           float beta, float* C) {
  __shared__ float As[BS * BS];
  __shared__ float Bs[BS * BS];
  const int tx = threadIdx.x % BS;      // column inside the tile (fast index -> coalesced)
  const int ty = threadIdx.x / BS;      // row inside the tile
  // Move pointers to the top-left of this block's tile.
  A += blockIdx.y * BS * K;                       // row block of A
  B += blockIdx.x * BS;                           // column block of B
  C += blockIdx.y * BS * N + blockIdx.x * BS;     // output tile
  float acc = 0.f;
  for (int k0 = 0; k0 < K; k0 += BS) {
    As[ty * BS + tx] = A[ty * K + tx];            // consecutive tx -> consecutive addresses
    Bs[ty * BS + tx] = B[ty * N + tx];
    __syncthreads();                              // everyone's loads visible before anyone reads
    A += BS; B += BS * N;                         // next slab
    for (int d = 0; d < BS; ++d) acc += As[ty * BS + d] * Bs[d * BS + tx];
    __syncthreads();                              // everyone done reading before we overwrite
  }
  C[ty * N + tx] = alpha * acc + beta * C[ty * N + tx];
}
