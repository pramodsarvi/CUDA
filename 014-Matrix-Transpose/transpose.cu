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

#define TILE 32

// Naive: reads a row (coalesced) but writes a column (stride H -> uncoalesced).
__global__ void transposeNaive(const float* in, float* out, int W, int H) {
    int x = blockIdx.x * TILE + threadIdx.x;
    int y = blockIdx.y * TILE + threadIdx.y;
    if (x < W && y < H) out[x * H + y] = in[y * W + x];
}

// Tiled: read a tile as rows, flip it inside shared memory, write it as rows.
// The +1 padding shifts each row by one bank so column reads of the tile do
// not all hit the same shared-memory bank.
__global__ void transposeTiled(const float* in, float* out, int W, int H) {
    __shared__ float t[TILE][TILE + 1];
    int x = blockIdx.x * TILE + threadIdx.x;
    int y = blockIdx.y * TILE + threadIdx.y;
    if (x < W && y < H) t[threadIdx.y][threadIdx.x] = in[y * W + x];
    __syncthreads();

    int ox = blockIdx.y * TILE + threadIdx.x;   // block coordinates are swapped
    int oy = blockIdx.x * TILE + threadIdx.y;
    if (ox < H && oy < W) out[oy * H + ox] = t[threadIdx.x][threadIdx.y];
}

typedef void (*Kernel)(const float*, float*, int, int);

float timeKernel(Kernel k, dim3 g, dim3 b, const float* in, float* out, int W, int H) {
    cudaEvent_t s, e;
    CHECK(cudaEventCreate(&s)); CHECK(cudaEventCreate(&e));
    k<<<g, b>>>(in, out, W, H);                       // warm-up
    CHECK(cudaGetLastError());
    CHECK(cudaEventRecord(s));
    for (int i = 0; i < 20; i++) k<<<g, b>>>(in, out, W, H);
    CHECK(cudaEventRecord(e)); CHECK(cudaEventSynchronize(e));
    float ms; CHECK(cudaEventElapsedTime(&ms, s, e));
    return ms / 20;
}

int main() {
    const int W = 2000, H = 1500;                      // not multiples of 32 on purpose
    size_t bytes = (size_t)W * H * sizeof(float);
    float* h = (float*)malloc(bytes);
    float* r = (float*)malloc(bytes);
    for (int i = 0; i < W * H; i++) h[i] = (float)i;

    float *d_in, *d_out;
    CHECK(cudaMalloc(&d_in, bytes)); CHECK(cudaMalloc(&d_out, bytes));
    CHECK(cudaMemcpy(d_in, h, bytes, cudaMemcpyHostToDevice));

    dim3 block(TILE, TILE), grid((W + TILE - 1) / TILE, (H + TILE - 1) / TILE);
    const char* names[2] = {"naive", "tiled"};
    Kernel ks[2] = {transposeNaive, transposeTiled};
    for (int v = 0; v < 2; v++) {
        CHECK(cudaMemset(d_out, 0, bytes));
        float ms = timeKernel(ks[v], grid, block, d_in, d_out, W, H);
        CHECK(cudaMemcpy(r, d_out, bytes, cudaMemcpyDeviceToHost));
        int bad = 0;
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++)
                if (r[x * H + y] != h[y * W + x]) bad++;
        printf("%-5s: %.3f ms, %.1f GB/s, %s\n", names[v], ms,
               2.0 * bytes / (ms * 1e6), bad ? "WRONG" : "correct");
    }
    cudaFree(d_in); cudaFree(d_out); free(h); free(r);
    return 0;
}
