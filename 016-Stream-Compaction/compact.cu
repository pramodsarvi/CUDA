#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <thrust/scan.h>
#include <thrust/execution_policy.h>

#define CHECK(call)                                                        \
    do {                                                                   \
        cudaError_t err = (call);                                          \
        if (err != cudaSuccess) {                                          \
            fprintf(stderr, "CUDA error %s at %s:%d\n",                    \
                    cudaGetErrorString(err), __FILE__, __LINE__);          \
            exit(1);                                                       \
        }                                                                  \
    } while (0)

// Step 1: 1 if the element should be kept, else 0.
__global__ void makeFlags(const int* in, int* flags, int n, int threshold) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) flags[i] = (in[i] > threshold) ? 1 : 0;
}

// Step 3: every kept element writes itself to the slot given by the scan.
__global__ void scatter(const int* in, const int* flags, const int* pos, int* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && flags[i]) out[pos[i]] = in[i];
}

int main() {
    const int n = 1000000, threshold = 50;
    int* h = (int*)malloc(n * sizeof(int));
    for (int i = 0; i < n; i++) h[i] = (i * 37 + 11) % 100;

    int *d_in, *d_flags, *d_pos, *d_out;
    CHECK(cudaMalloc(&d_in, n * sizeof(int)));
    CHECK(cudaMalloc(&d_flags, n * sizeof(int)));
    CHECK(cudaMalloc(&d_pos, n * sizeof(int)));
    CHECK(cudaMalloc(&d_out, n * sizeof(int)));
    CHECK(cudaMemcpy(d_in, h, n * sizeof(int), cudaMemcpyHostToDevice));

    int block = 256, grid = (n + block - 1) / block;
    makeFlags<<<grid, block>>>(d_in, d_flags, n, threshold);          // 1) flag
    CHECK(cudaGetLastError());
    thrust::exclusive_scan(thrust::device, d_flags, d_flags + n, d_pos); // 2) scan (see 009)
    scatter<<<grid, block>>>(d_in, d_flags, d_pos, d_out, n);          // 3) scatter
    CHECK(cudaGetLastError());

    // Number kept = last position + last flag.
    int lastPos, lastFlag;
    CHECK(cudaMemcpy(&lastPos, d_pos + n - 1, sizeof(int), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(&lastFlag, d_flags + n - 1, sizeof(int), cudaMemcpyDeviceToHost));
    int count = lastPos + lastFlag;

    int* res = (int*)malloc(count * sizeof(int));
    CHECK(cudaMemcpy(res, d_out, count * sizeof(int), cudaMemcpyDeviceToHost));

    // CPU reference (order must be preserved).
    int j = 0, bad = 0;
    for (int i = 0; i < n; i++) if (h[i] > threshold) { if (j >= count || res[j] != h[i]) bad++; j++; }
    if (j != count) bad++;
    printf("kept %d of %d elements: %s\n", count, n, bad ? "WRONG" : "correct (order preserved)");

    cudaFree(d_in); cudaFree(d_flags); cudaFree(d_pos); cudaFree(d_out);
    free(h); free(res);
    return 0;
}
