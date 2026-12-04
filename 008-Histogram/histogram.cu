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

#define BINS 256
#define BLOCK 256

// Version 1: every thread does atomicAdd on global memory. Heavy contention.
__global__ void histGlobal(const unsigned char* data, unsigned int* hist, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (; i < n; i += stride) atomicAdd(&hist[data[i]], 1u);
}

// Version 2: each block builds a private histogram in shared memory,
// then merges it into the global one once.
__global__ void histShared(const unsigned char* data, unsigned int* hist, int n) {
    __shared__ unsigned int local[BINS];
    for (int b = threadIdx.x; b < BINS; b += blockDim.x) local[b] = 0;
    __syncthreads();

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (; i < n; i += stride) atomicAdd(&local[data[i]], 1u);
    __syncthreads();

    for (int b = threadIdx.x; b < BINS; b += blockDim.x)
        if (local[b]) atomicAdd(&hist[b], local[b]);
}

int main() {
    const int N = 1 << 24;
    unsigned char* h = (unsigned char*)malloc(N);
    unsigned int ref[BINS] = {0}, out[BINS];
    for (int i = 0; i < N; i++) { h[i] = (unsigned char)((i * 31 + i / 7) % 256); ref[h[i]]++; }

    unsigned char* d; unsigned int* dh;
    CHECK(cudaMalloc(&d, N)); CHECK(cudaMalloc(&dh, BINS * sizeof(unsigned int)));
    CHECK(cudaMemcpy(d, h, N, cudaMemcpyHostToDevice));

    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    int grid = 256;

    for (int v = 0; v < 2; v++) {
        CHECK(cudaMemset(dh, 0, BINS * sizeof(unsigned int)));
        CHECK(cudaEventRecord(a));
        if (v == 0) histGlobal<<<grid, BLOCK>>>(d, dh, N);
        else        histShared<<<grid, BLOCK>>>(d, dh, N);
        CHECK(cudaGetLastError());
        CHECK(cudaEventRecord(b)); CHECK(cudaEventSynchronize(b));
        float ms; CHECK(cudaEventElapsedTime(&ms, a, b));
        CHECK(cudaMemcpy(out, dh, sizeof(out), cudaMemcpyDeviceToHost));
        int bad = 0;
        for (int k = 0; k < BINS; k++) if (out[k] != ref[k]) bad++;
        printf("%-7s: %.3f ms, %s\n", v == 0 ? "global" : "shared", ms, bad ? "WRONG" : "correct");
    }
    cudaFree(d); cudaFree(dh); free(h);
    return 0;
}
