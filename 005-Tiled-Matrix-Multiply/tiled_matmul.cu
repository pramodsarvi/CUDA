#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cuda_runtime.h>

#define CHECK(call)                                                        \
    do {                                                                   \
        cudaError_t err = (call);                                          \
        if (err != cudaSuccess) {                                          \
            fprintf(stderr, "CUDA error %s at %s:%d\n",                    \
                    cudaGetErrorString(err), __FILE__, __LINE__);          \
            exit(1);                                                       \
        }                                                                  \
    } while (0)

#define TILE 16

// Naive: every thread reads a full row of A and column of B from global memory.
__global__ void matmulNaive(const float* A, const float* B, float* C, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N || col >= N) return;
    float sum = 0.0f;
    for (int k = 0; k < N; k++) sum += A[row * N + k] * B[k * N + col];
    C[row * N + col] = sum;
}

// Tiled: the block loads one TILE x TILE piece of A and B into shared memory,
// every thread reuses it TILE times, then the block moves to the next piece.
__global__ void matmulTiled(const float* A, const float* B, float* C, int N) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];

    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;
    float sum = 0.0f;

    for (int t = 0; t < (N + TILE - 1) / TILE; t++) {
        int aCol = t * TILE + threadIdx.x;
        int bRow = t * TILE + threadIdx.y;
        As[threadIdx.y][threadIdx.x] = (row < N && aCol < N) ? A[row * N + aCol] : 0.0f;
        Bs[threadIdx.y][threadIdx.x] = (bRow < N && col < N) ? B[bRow * N + col] : 0.0f;
        __syncthreads();                    // tile fully loaded

        for (int k = 0; k < TILE; k++)
            sum += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        __syncthreads();                    // done reading before next load
    }
    if (row < N && col < N) C[row * N + col] = sum;
}

static float maxDiff(const float* a, const float* b, int n) {
    float m = 0;
    for (int i = 0; i < n; i++) m = fmaxf(m, fabsf(a[i] - b[i]));
    return m;
}

int main() {
    const int N = 100;   // deliberately not a multiple of TILE
    size_t bytes = (size_t)N * N * sizeof(float);
    float *A = (float*)malloc(bytes), *B = (float*)malloc(bytes);
    float *Cn = (float*)malloc(bytes), *Ct = (float*)malloc(bytes), *Ref = (float*)malloc(bytes);
    for (int i = 0; i < N * N; i++) { A[i] = (i % 7) * 0.5f; B[i] = (i % 5) * 0.25f; }

    // CPU reference
    for (int r = 0; r < N; r++)
        for (int c = 0; c < N; c++) {
            float s = 0;
            for (int k = 0; k < N; k++) s += A[r * N + k] * B[k * N + c];
            Ref[r * N + c] = s;
        }

    float *dA, *dB, *dC;
    CHECK(cudaMalloc(&dA, bytes)); CHECK(cudaMalloc(&dB, bytes)); CHECK(cudaMalloc(&dC, bytes));
    CHECK(cudaMemcpy(dA, A, bytes, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dB, B, bytes, cudaMemcpyHostToDevice));

    dim3 block(TILE, TILE);
    dim3 grid((N + TILE - 1) / TILE, (N + TILE - 1) / TILE);

    matmulNaive<<<grid, block>>>(dA, dB, dC, N);
    CHECK(cudaGetLastError()); CHECK(cudaDeviceSynchronize());
    CHECK(cudaMemcpy(Cn, dC, bytes, cudaMemcpyDeviceToHost));

    matmulTiled<<<grid, block>>>(dA, dB, dC, N);
    CHECK(cudaGetLastError()); CHECK(cudaDeviceSynchronize());
    CHECK(cudaMemcpy(Ct, dC, bytes, cudaMemcpyDeviceToHost));

    printf("naive vs CPU: max diff %g\n", maxDiff(Cn, Ref, N * N));
    printf("tiled vs CPU: max diff %g\n", maxDiff(Ct, Ref, N * N));

    cudaFree(dA); cudaFree(dB); cudaFree(dC);
    free(A); free(B); free(Cn); free(Ct); free(Ref);
    return 0;
}
