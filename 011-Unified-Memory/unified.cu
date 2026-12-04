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

__global__ void addOne(float* x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (; i < n; i += stride) x[i] += 1.0f;        // grid-stride loop
}

int main() {
    const int N = 1 << 24;
    float* x;

    // ONE pointer valid on both CPU and GPU. No cudaMemcpy anywhere.
    CHECK(cudaMallocManaged(&x, N * sizeof(float)));
    for (int i = 0; i < N; i++) x[i] = 1.0f;         // CPU writes: pages live on host

    cudaEvent_t a, b;
    CHECK(cudaEventCreate(&a)); CHECK(cudaEventCreate(&b));
    int grid = (N + 255) / 256;
    float ms;

    // Run 1: the GPU touches pages that live on the host -> page faults + migration.
    CHECK(cudaEventRecord(a));
    addOne<<<grid, 256>>>(x, N);
    CHECK(cudaEventRecord(b)); CHECK(cudaEventSynchronize(b));
    CHECK(cudaEventElapsedTime(&ms, a, b));
    printf("run 1 (data migrates to GPU): %.3f ms\n", ms);

    // Run 2: pages are already on the GPU -> pure compute.
    CHECK(cudaEventRecord(a));
    addOne<<<grid, 256>>>(x, N);
    CHECK(cudaEventRecord(b)); CHECK(cudaEventSynchronize(b));
    CHECK(cudaEventElapsedTime(&ms, a, b));
    printf("run 2 (already resident)    : %.3f ms\n", ms);

    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());                   // REQUIRED before the CPU reads x

    int bad = 0;
    for (int i = 0; i < N; i++) if (x[i] != 3.0f) bad++;   // CPU reads: pages migrate back
    printf("%s (%d wrong)\n", bad ? "WRONG" : "correct", bad);

    cudaFree(x);
    return 0;
}
