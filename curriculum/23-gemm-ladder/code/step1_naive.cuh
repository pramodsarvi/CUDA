// step1_naive.cuh -- Steps 1 and 2: naive kernel and the coalesced fix. verified on GPU (RTX 4070, CUDA 13.0).
// One thread computes ONE element of C: C[row][col] = sum_k A[row][k] * B[k][col].
#pragma once

// ---- Step 1: NAIVE (deliberately bad thread->data mapping) -------------------------------
// threadIdx.x -> ROW. Inside a warp (32 consecutive threadIdx.x), lanes differ in `row`,
// so at each k they read A[row*K+k] for 32 different rows (stride K floats apart: 32 separate
// memory segments = uncoalesced) and the SAME B[k*N+col] (broadcast, fine).
// Stores to C are also strided by N: uncoalesced.
// Launch: dim3 block(32,32); dim3 grid(CEIL_DIV(M,32), CEIL_DIV(N,32));
__global__ void sgemm_naive(int M, int N, int K, float alpha, const float* A, const float* B,
                            float beta, float* C) {
  const int row = blockIdx.x * 32 + threadIdx.x;   // x -> row  (bad)
  const int col = blockIdx.y * 32 + threadIdx.y;
  if (row < M && col < N) {
    float acc = 0.f;
    for (int k = 0; k < K; ++k) acc += A[row * K + k] * B[k * N + col];
    C[row * N + col] = alpha * acc + beta * C[row * N + col];
  }
}

// ---- Step 2: COALESCED (only the index mapping changes) ----------------------------------
// threadIdx.x -> COLUMN. Lanes of a warp now read B[k*N + col..col+31]: 32 consecutive floats =
// one 128-byte line (coalesced), A[row*K+k] is the same address for all lanes (broadcast),
// and C stores are contiguous. Same arithmetic, same FLOPs, far fewer memory transactions.
// Launch: dim3 block(32,32); dim3 grid(CEIL_DIV(N,32), CEIL_DIV(M,32));
__global__ void sgemm_coalesced(int M, int N, int K, float alpha, const float* A, const float* B,
                                float beta, float* C) {
  const int col = blockIdx.x * 32 + threadIdx.x;   // x -> column (good)
  const int row = blockIdx.y * 32 + threadIdx.y;
  if (row < M && col < N) {
    float acc = 0.f;
    for (int k = 0; k < K; ++k) acc += A[row * K + k] * B[k * N + col];
    C[row * N + col] = alpha * acc + beta * C[row * N + col];
  }
}
