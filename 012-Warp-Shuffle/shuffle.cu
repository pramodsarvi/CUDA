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

#define BLOCK 256            // 8 warps of 32 threads

// Sum the 32 values held by the 32 lanes of one warp, using registers only.
__device__ float warpReduce(float v) {
    for (int offset = 16; offset > 0; offset /= 2)
        v += __shfl_down_sync(0xffffffff, v, offset);   // take value from lane+offset
    return v;                                            // lane 0 holds the warp's sum
}

__global__ void sumShuffle(const float* in, float* out, int n) {
    __shared__ float warpSums[32];

    // Each thread first sums many elements (grid-stride loop).
    float v = 0.0f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        v += in[i];

    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;

    v = warpReduce(v);                       // 1) reduce inside each warp (no shared mem, no barrier)
    if (lane == 0) warpSums[warp] = v;       // 2) one value per warp -> shared memory
    __syncthreads();

    int numWarps = blockDim.x / 32;
    v = (threadIdx.x < numWarps) ? warpSums[threadIdx.x] : 0.0f;
    if (warp == 0) v = warpReduce(v);        // 3) first warp reduces the warp sums
    if (threadIdx.x == 0) atomicAdd(out, v); // 4) one atomic per block
}

int main() {
    const int N = 1 << 22;
    float* h = (float*)malloc(N * sizeof(float));
    for (int i = 0; i < N; i++) h[i] = 1.0f;          // expected sum = N

    float *d_in, *d_out;
    CHECK(cudaMalloc(&d_in, N * sizeof(float)));
    CHECK(cudaMalloc(&d_out, sizeof(float)));
    CHECK(cudaMemcpy(d_in, h, N * sizeof(float), cudaMemcpyHostToDevice));
    CHECK(cudaMemset(d_out, 0, sizeof(float)));

    sumShuffle<<<128, BLOCK>>>(d_in, d_out, N);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());

    float result;
    CHECK(cudaMemcpy(&result, d_out, sizeof(float), cudaMemcpyDeviceToHost));
    printf("sum = %.0f, expected = %d -> %s\n", result, N, result == (float)N ? "OK" : "MISMATCH");

    cudaFree(d_in); cudaFree(d_out); free(h);
    return 0;
}
