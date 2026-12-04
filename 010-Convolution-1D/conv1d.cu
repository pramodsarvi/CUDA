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
#define R 2                       // filter radius -> width 2R+1 = 5

// Filter weights are read-only and identical for all threads:
// perfect for constant memory (cached and broadcast).
__constant__ float c_filter[2 * R + 1];

__global__ void conv1d(const float* in, float* out, int n) {
    // Tile plus a "halo" of R extra elements on each side.
    __shared__ float tile[BLOCK + 2 * R];
    int tid = threadIdx.x;
    int i = blockIdx.x * BLOCK + tid;

    tile[tid + R] = (i < n) ? in[i] : 0.0f;
    if (tid < R) {                                   // left halo
        int l = i - R;
        tile[tid] = (l >= 0) ? in[l] : 0.0f;
    }
    if (tid >= BLOCK - R) {                          // right halo
        int r = i + R;
        tile[tid + 2 * R] = (r < n) ? in[r] : 0.0f;
    }
    __syncthreads();

    if (i < n) {
        float sum = 0.0f;
        for (int k = -R; k <= R; k++) sum += c_filter[k + R] * tile[tid + R + k];
        out[i] = sum;
    }
}

int main() {
    const int N = 100000;
    float filter[2 * R + 1] = {0.1f, 0.2f, 0.4f, 0.2f, 0.1f};   // smoothing
    float* h = (float*)malloc(N * sizeof(float));
    float* res = (float*)malloc(N * sizeof(float));
    for (int i = 0; i < N; i++) h[i] = (float)((i * 13) % 17);

    CHECK(cudaMemcpyToSymbol(c_filter, filter, sizeof(filter)));

    float *d_in, *d_out;
    CHECK(cudaMalloc(&d_in, N * sizeof(float)));
    CHECK(cudaMalloc(&d_out, N * sizeof(float)));
    CHECK(cudaMemcpy(d_in, h, N * sizeof(float), cudaMemcpyHostToDevice));

    conv1d<<<(N + BLOCK - 1) / BLOCK, BLOCK>>>(d_in, d_out, N);
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpy(res, d_out, N * sizeof(float), cudaMemcpyDeviceToHost));

    int bad = 0;
    for (int i = 0; i < N; i++) {
        float s = 0;
        for (int k = -R; k <= R; k++) {
            int j = i + k;
            if (j >= 0 && j < N) s += filter[k + R] * h[j];
        }
        float d = s - res[i]; if (d < 0) d = -d;
        if (d > 1e-3f) bad++;
    }
    printf("%s (%d mismatches)\n", bad ? "WRONG" : "correct", bad);

    cudaFree(d_in); cudaFree(d_out); free(h); free(res);
    return 0;
}
