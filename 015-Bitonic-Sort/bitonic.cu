#include <cstdio>
#include <cstdlib>
#include <algorithm>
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

// One compare-exchange stage of the bitonic sorting network.
// k = size of the bitonic sequences being merged, j = distance between partners.
__global__ void bitonicStep(int* d, int j, int k, int n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned partner = i ^ j;                       // flip bit j -> partner index
    if (i < n && partner > i) {                     // only the lower index acts
        bool ascending = ((i & k) == 0);            // direction depends on bit k of i
        if ((d[i] > d[partner]) == ascending) {     // out of order for this direction -> swap
            int t = d[i]; d[i] = d[partner]; d[partner] = t;
        }
    }
}

int main() {
    const int n = 1 << 16;                           // MUST be a power of two
    int* h = (int*)malloc(n * sizeof(int));
    int* ref = (int*)malloc(n * sizeof(int));
    srand(1);
    for (int i = 0; i < n; i++) ref[i] = h[i] = rand() % 100000;
    std::sort(ref, ref + n);

    int* d;
    CHECK(cudaMalloc(&d, n * sizeof(int)));
    CHECK(cudaMemcpy(d, h, n * sizeof(int), cudaMemcpyHostToDevice));

    int block = 256, grid = (n + block - 1) / block, launches = 0;
    for (int k = 2; k <= n; k <<= 1)                // size of sorted runs doubles
        for (int j = k >> 1; j > 0; j >>= 1) {      // then compare at distances k/2 ... 1
            bitonicStep<<<grid, block>>>(d, j, k, n);
            launches++;
        }
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpy(h, d, n * sizeof(int), cudaMemcpyDeviceToHost));

    int bad = 0;
    for (int i = 0; i < n; i++) if (h[i] != ref[i]) bad++;
    printf("sorted %d ints with %d kernel launches: %s\n", n, launches, bad ? "WRONG" : "correct");

    cudaFree(d); free(h); free(ref);
    return 0;
}
