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

#define W 32
#define H 32
#define STEPS 4

// Each thread computes ONE cell of the NEXT generation from the CURRENT one.
// Reading cur and writing next (two buffers) avoids races between neighbours.
__global__ void lifeStep(const unsigned char* cur, unsigned char* next) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;

    int n = 0;
    for (int dy = -1; dy <= 1; dy++)
        for (int dx = -1; dx <= 1; dx++)
            if (dx || dy) n += cur[((y + dy + H) % H) * W + (x + dx + W) % W];   // wrap-around edges

    unsigned char alive = cur[y * W + x];
    next[y * W + x] = (n == 3) || (alive && n == 2);   // birth on 3, survive on 2 or 3
}

static void cpuStep(const unsigned char* cur, unsigned char* next) {
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            int n = 0;
            for (int dy = -1; dy <= 1; dy++)
                for (int dx = -1; dx <= 1; dx++)
                    if (dx || dy) n += cur[((y + dy + H) % H) * W + (x + dx + W) % W];
            next[y * W + x] = (n == 3) || (cur[y * W + x] && n == 2);
        }
}

int main() {
    unsigned char a[W * H] = {0}, b[W * H] = {0};
    // A glider.
    a[0 * W + 1] = a[1 * W + 2] = a[2 * W + 0] = a[2 * W + 1] = a[2 * W + 2] = 1;

    unsigned char* d[2];
    CHECK(cudaMalloc(&d[0], W * H)); CHECK(cudaMalloc(&d[1], W * H));
    CHECK(cudaMemcpy(d[0], a, W * H, cudaMemcpyHostToDevice));

    dim3 block(16, 16), grid((W + 15) / 16, (H + 15) / 16);
    int cur = 0;
    for (int s = 0; s < STEPS; s++) {
        lifeStep<<<grid, block>>>(d[cur], d[1 - cur]);
        CHECK(cudaGetLastError());
        cur = 1 - cur;                               // swap the roles of the two buffers
    }
    unsigned char gpu[W * H];
    CHECK(cudaMemcpy(gpu, d[cur], W * H, cudaMemcpyDeviceToHost));

    unsigned char *p = a, *q = b;
    for (int s = 0; s < STEPS; s++) { cpuStep(p, q); unsigned char* t = p; p = q; q = t; }

    int bad = 0;
    for (int i = 0; i < W * H; i++) if (gpu[i] != p[i]) bad++;
    printf("%s after %d generations (%d mismatches)\n", bad ? "WRONG" : "correct", STEPS, bad);
    for (int y = 0; y < 6; y++) { for (int x = 0; x < 6; x++) putchar(gpu[y * W + x] ? '#' : '.'); putchar('\n'); }

    cudaFree(d[0]); cudaFree(d[1]);
    return 0;
}
