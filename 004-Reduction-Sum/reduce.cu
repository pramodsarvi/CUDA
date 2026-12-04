#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

// Check every CUDA call so failures are not silent.
#define CHECK(call)                                                        \
    do {                                                                   \
        cudaError_t err = (call);                                          \
        if (err != cudaSuccess) {                                          \
            fprintf(stderr, "CUDA error %s at %s:%d\n",                    \
                    cudaGetErrorString(err), __FILE__, __LINE__);          \
            exit(1);                                                       \
        }                                                                  \
    } while (0)

#define BLOCK 256  // must be a power of two

__global__ void reduceSum(const float* in, float* out, int n) {
    __shared__ float tile[BLOCK];          // one slot per thread in this block

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    tile[tid] = (i < n) ? in[i] : 0.0f;    // pad with 0 past the end
    __syncthreads();

    // Halve the number of active threads each step.
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (tid < stride) tile[tid] += tile[tid + stride];
        __syncthreads();                   // all threads must reach this
    }

    if (tid == 0) atomicAdd(out, tile[0]); // combine block results
}

int main() {
    const int N = 1000000;
    float* h = (float*)malloc(N * sizeof(float));
    for (int i = 0; i < N; i++) h[i] = 1.0f;   // expected sum = N

    float *d_in, *d_out;
    CHECK(cudaMalloc(&d_in, N * sizeof(float)));
    CHECK(cudaMalloc(&d_out, sizeof(float)));
    CHECK(cudaMemcpy(d_in, h, N * sizeof(float), cudaMemcpyHostToDevice));
    CHECK(cudaMemset(d_out, 0, sizeof(float)));

    int grid = (N + BLOCK - 1) / BLOCK;        // round UP (ceil of integer division)
    reduceSum<<<grid, BLOCK>>>(d_in, d_out, N);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());

    float result = 0.0f;
    CHECK(cudaMemcpy(&result, d_out, sizeof(float), cudaMemcpyDeviceToHost));

    printf("GPU sum = %.0f, expected = %d -> %s\n", result, N,
           result == (float)N ? "OK" : "MISMATCH");

    cudaFree(d_in); cudaFree(d_out); free(h);
    return 0;
}
