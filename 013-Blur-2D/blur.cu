#include <cstdio>
#include <cstdlib>
#include <cmath>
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
#define R 1                               // 3x3 box blur
#define SH (TILE + 2 * R)                 // shared tile incl. halo = 18

__global__ void blur(const float* in, float* out, int W, int H) {
    __shared__ float tile[SH][SH];

    int x0 = blockIdx.x * TILE - R;       // top-left of the tile incl. halo, in image coords
    int y0 = blockIdx.y * TILE - R;
    int tid = threadIdx.y * TILE + threadIdx.x;

    // 256 threads cooperatively load 18x18 = 324 pixels (some threads load 2).
    for (int k = tid; k < SH * SH; k += TILE * TILE) {
        int ty = k / SH, tx = k % SH;
        int gx = x0 + tx, gy = y0 + ty;
        tile[ty][tx] = (gx >= 0 && gx < W && gy >= 0 && gy < H) ? in[gy * W + gx] : 0.0f;
    }
    __syncthreads();

    int x = blockIdx.x * TILE + threadIdx.x;
    int y = blockIdx.y * TILE + threadIdx.y;
    if (x < W && y < H) {
        float s = 0.0f;
        for (int dy = -R; dy <= R; dy++)
            for (int dx = -R; dx <= R; dx++)
                s += tile[threadIdx.y + R + dy][threadIdx.x + R + dx];
        out[y * W + x] = s / ((2 * R + 1) * (2 * R + 1));
    }
}

int main() {
    const int W = 500, H = 300;            // not multiples of 16: tests the edges
    size_t bytes = (size_t)W * H * sizeof(float);
    float* h = (float*)malloc(bytes);
    float* res = (float*)malloc(bytes);
    for (int i = 0; i < W * H; i++) h[i] = (float)((i * 37) % 255);

    float *d_in, *d_out;
    CHECK(cudaMalloc(&d_in, bytes)); CHECK(cudaMalloc(&d_out, bytes));
    CHECK(cudaMemcpy(d_in, h, bytes, cudaMemcpyHostToDevice));

    dim3 block(TILE, TILE);
    dim3 grid((W + TILE - 1) / TILE, (H + TILE - 1) / TILE);
    blur<<<grid, block>>>(d_in, d_out, W, H);
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpy(res, d_out, bytes, cudaMemcpyDeviceToHost));

    int bad = 0;
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            float s = 0;
            for (int dy = -R; dy <= R; dy++)
                for (int dx = -R; dx <= R; dx++) {
                    int xx = x + dx, yy = y + dy;
                    if (xx >= 0 && xx < W && yy >= 0 && yy < H) s += h[yy * W + xx];
                }
            s /= ((2 * R + 1) * (2 * R + 1));
            if (fabsf(s - res[y * W + x]) > 1e-3f) bad++;
        }
    printf("%s (%d mismatches)\n", bad ? "WRONG" : "correct", bad);

    cudaFree(d_in); cudaFree(d_out); free(h); free(res);
    return 0;
}
