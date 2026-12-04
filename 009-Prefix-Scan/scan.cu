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

#define BLOCK 256

// Step 1: inclusive scan inside each block (Hillis-Steele), save block totals.
__global__ void blockScan(const int* in, int* out, int* sums, int n) {
    __shared__ int buf[BLOCK];
    int tid = threadIdx.x;
    int i = blockIdx.x * BLOCK + tid;
    buf[tid] = (i < n) ? in[i] : 0;
    __syncthreads();

    for (int offset = 1; offset < BLOCK; offset *= 2) {
        int add = (tid >= offset) ? buf[tid - offset] : 0;
        __syncthreads();            // everyone has READ before anyone WRITES
        buf[tid] += add;
        __syncthreads();
    }
    if (i < n) out[i] = buf[tid];
    if (tid == BLOCK - 1) sums[blockIdx.x] = buf[tid];
}

// Step 3: add the total of all previous blocks to every element.
__global__ void addOffsets(int* out, const int* offsets, int n) {
    int i = blockIdx.x * BLOCK + threadIdx.x;
    if (i < n && blockIdx.x > 0) out[i] += offsets[blockIdx.x - 1];
}

int main() {
    const int N = 100000;
    int blocks = (N + BLOCK - 1) / BLOCK;
    int* h = (int*)malloc(N * sizeof(int));
    int* res = (int*)malloc(N * sizeof(int));
    for (int i = 0; i < N; i++) h[i] = (i % 3) + 1;

    int *d_in, *d_out, *d_sums;
    CHECK(cudaMalloc(&d_in, N * sizeof(int)));
    CHECK(cudaMalloc(&d_out, N * sizeof(int)));
    CHECK(cudaMalloc(&d_sums, blocks * sizeof(int)));
    CHECK(cudaMemcpy(d_in, h, N * sizeof(int), cudaMemcpyHostToDevice));

    blockScan<<<blocks, BLOCK>>>(d_in, d_out, d_sums, N);
    CHECK(cudaGetLastError());

    // Step 2: scan the (few) block totals on the CPU.
    int* sums = (int*)malloc(blocks * sizeof(int));
    CHECK(cudaMemcpy(sums, d_sums, blocks * sizeof(int), cudaMemcpyDeviceToHost));
    for (int b = 1; b < blocks; b++) sums[b] += sums[b - 1];
    CHECK(cudaMemcpy(d_sums, sums, blocks * sizeof(int), cudaMemcpyHostToDevice));

    addOffsets<<<blocks, BLOCK>>>(d_out, d_sums, N);
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpy(res, d_out, N * sizeof(int), cudaMemcpyDeviceToHost));

    long long run = 0; int bad = 0;
    for (int i = 0; i < N; i++) { run += h[i]; if (res[i] != run) bad++; }
    printf("first 8 inputs : "); for (int i = 0; i < 8; i++) printf("%d ", h[i]);
    printf("\nfirst 8 scanned: "); for (int i = 0; i < 8; i++) printf("%d ", res[i]);
    printf("\n%s (%d mismatches)\n", bad ? "WRONG" : "correct", bad);

    cudaFree(d_in); cudaFree(d_out); cudaFree(d_sums);
    free(h); free(res); free(sums);
    return 0;
}
