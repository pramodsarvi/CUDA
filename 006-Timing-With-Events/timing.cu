#include <cstdio>
#include <cstdlib>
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

__global__ void matmulNaive(const float* A, const float* B, float* C, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N || col >= N) return;
    float sum = 0.0f;
    for (int k = 0; k < N; k++) sum += A[row * N + k] * B[k * N + col];
    C[row * N + col] = sum;
}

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
        __syncthreads();
        for (int k = 0; k < TILE; k++) sum += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        __syncthreads();
    }
    if (row < N && col < N) C[row * N + col] = sum;
}

typedef void (*Kernel)(const float*, const float*, float*, int);

// Time a kernel with CUDA events: they are recorded on the GPU's own timeline,
// so they measure the kernel, not the (asynchronous) launch call.
float timeKernel(Kernel k, dim3 grid, dim3 block, const float* a, const float* b, float* c, int n) {
    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));

    k<<<grid, block>>>(a, b, c, n);          // warm-up run (first launch is slower)
    CHECK(cudaGetLastError());

    const int REPS = 10;
    CHECK(cudaEventRecord(start));
    for (int i = 0; i < REPS; i++) k<<<grid, block>>>(a, b, c, n);
    CHECK(cudaEventRecord(stop));
    CHECK(cudaEventSynchronize(stop));       // wait until 'stop' has happened

    float ms = 0;
    CHECK(cudaEventElapsedTime(&ms, start, stop));
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
    return ms / REPS;
}

int main() {
    const int N = 1024;
    size_t bytes = (size_t)N * N * sizeof(float);
    float* h = (float*)malloc(bytes);
    for (int i = 0; i < N * N; i++) h[i] = 1.0f;

    float *dA, *dB, *dC;
    CHECK(cudaMalloc(&dA, bytes)); CHECK(cudaMalloc(&dB, bytes)); CHECK(cudaMalloc(&dC, bytes));
    CHECK(cudaMemcpy(dA, h, bytes, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dB, h, bytes, cudaMemcpyHostToDevice));

    dim3 block(TILE, TILE);
    dim3 grid((N + TILE - 1) / TILE, (N + TILE - 1) / TILE);

    float tn = timeKernel(matmulNaive, grid, block, dA, dB, dC, N);
    float tt = timeKernel(matmulTiled, grid, block, dA, dB, dC, N);

    // GFLOP/s: a matmul does 2*N^3 floating point operations.
    double flops = 2.0 * N * N * N;
    printf("N = %d\n", N);
    printf("naive: %8.3f ms  %7.1f GFLOP/s\n", tn, flops / (tn * 1e6));
    printf("tiled: %8.3f ms  %7.1f GFLOP/s\n", tt, flops / (tt * 1e6));
    printf("speedup tiled vs naive: %.2fx\n", tn / tt);

    cudaFree(dA); cudaFree(dB); cudaFree(dC); free(h);
    return 0;
}
