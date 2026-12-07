// 05_sanitizer_bugs.cu -- four deliberate bugs, one per compute-sanitizer tool.
// (verified on GPU: RTX 4070, CUDA 13.0; see results/)
//
// Build:  nvcc -g -G -O0 -std=c++17 05_sanitizer_bugs.cu -o bugs      # -G: device debug info
//         (or use -lineinfo with -O3 for line numbers on optimized code)
// Run one bug at a time (argument 1..4), each under its tool:
//   compute-sanitizer --tool memcheck  ./bugs 1     # out-of-bounds global write
//   compute-sanitizer --tool racecheck ./bugs 2     # shared-memory data race (missing __syncthreads)
//   compute-sanitizer --tool initcheck ./bugs 3     # read of uninitialized global memory
//   compute-sanitizer --tool synccheck ./bugs 4     # __syncthreads in divergent code
// Fix each bug, rerun, and confirm the tool reports 0 errors.
//
// Expected: each tool prints a report naming the kernel and (with -G / -lineinfo) the source line.
// Without the tool, bugs 1 and 3 may "work" silently -- that is exactly why we use it.

#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#define CUDA_CHECK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) {            \
    fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
    exit(1); } } while (0)

// BUG 1: grid is rounded up but there is no `if (i < n)` guard -> out-of-bounds write.
__global__ void oob(float* d, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    d[i] = 1.0f;                       // FIX: if (i < n) d[i] = 1.0f;
}

// BUG 2: threads write shared memory then read a neighbour's slot with no barrier.
__global__ void race(float* out) {
    __shared__ float tile[256];
    int t = threadIdx.x;
    tile[t] = (float)t;
    // FIX: __syncthreads();  <- missing
    out[t] = tile[(t + 1) % 256];
}

// BUG 3: kernel reads a buffer that was cudaMalloc'd but never written.
__global__ void readuninit(const float* in, float* out) {
    int i = threadIdx.x;
    out[i] = in[i] * 2.0f;             // FIX: cudaMemset / copy valid data into `in` first
}

// BUG 4: barrier inside a branch that only some threads of the block take.
__global__ void badsync(float* out) {
    int t = threadIdx.x;
    if (t < 16) {
        __syncthreads();               // FIX: hoist barrier out of the conditional
    }
    out[t] = (float)t;
}

int main(int argc, char** argv) {
    int which = argc > 1 ? atoi(argv[1]) : 1;
    float *a, *b;
    CUDA_CHECK(cudaMalloc(&a, 1000 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&b, 1024 * sizeof(float)));
    switch (which) {
        case 1: oob<<<4, 256>>>(a, 1000); break;          // 1024 threads, only 1000 floats allocated
        case 2: race<<<1, 256>>>(b); break;
        case 3: readuninit<<<1, 256>>>(a, b); break;       // `a` never initialised
        case 4: badsync<<<1, 64>>>(b); break;              // may hang or be flagged; run only under synccheck
        default: fprintf(stderr, "usage: ./bugs 1..4\n"); return 1;
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    printf("bug %d finished (no crash does NOT mean no bug)\n", which);
    cudaFree(a); cudaFree(b);
    return 0;
}
