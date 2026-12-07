// 03_occupancy.cu -- query theoretical occupancy and see that more is not always faster.
// (verified on GPU: RTX 4070, CUDA 13.0; see results/)
//
// Build:  nvcc -O3 -std=c++17 -lineinfo -Xptxas -v 03_occupancy.cu -o occ
//         (-Xptxas -v prints registers/thread and spill info per kernel at compile time)
// Run:    ./occ
//
// Shows:
//   * cudaOccupancyMaxActiveBlocksPerMultiprocessor -> blocks/SM for a block size
//   * cudaOccupancyMaxPotentialBlockSize            -> a suggested block size
//   * Timing the same kernel at several block sizes, and with a register cap via
//     __launch_bounds__ (kernel 'heavy_capped').
//
// Occupancy = active warps per SM / max warps per SM. It is limited by the
// tightest of: registers/thread, shared memory/block, threads/block, blocks/SM.

#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#define CUDA_CHECK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) {            \
    fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
    exit(1); } } while (0)

// Memory-bound kernel with a few live registers.
__global__ void light(const float* __restrict__ in, float* __restrict__ out, size_t n) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n) out[i] = in[i] * 2.0f + 1.0f;
}

// Register-hungry kernel: many independent accumulators stay live across the loop.
__global__ void heavy(const float* __restrict__ in, float* __restrict__ out, size_t n) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= n) return;
    float a0 = in[i], a1 = a0 + 1, a2 = a0 + 2, a3 = a0 + 3, a4 = a0 + 4, a5 = a0 + 5, a6 = a0 + 6, a7 = a0 + 7;
    #pragma unroll 1
    for (int k = 0; k < 64; ++k) {
        a0 = fmaf(a0, 1.01f, a1); a1 = fmaf(a1, 1.01f, a2); a2 = fmaf(a2, 1.01f, a3); a3 = fmaf(a3, 1.01f, a4);
        a4 = fmaf(a4, 1.01f, a5); a5 = fmaf(a5, 1.01f, a6); a6 = fmaf(a6, 1.01f, a7); a7 = fmaf(a7, 1.01f, a0);
    }
    out[i] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
}

// Same math, but we ask the compiler to fit 256 threads/block with at least 4 blocks/SM
// resident, i.e. at most 65536/(4*256) = 64 regs/thread on a 64K-register SM. NOTE: if 'heavy'
// already uses fewer registers than that cap, this kernel compiles identically -- compare the
// regs/thread printed for both. Raise the minBlocks argument (e.g. 8 -> 32 regs/thread) to force a real cap.
__global__ void __launch_bounds__(256, 4)
heavy_capped(const float* __restrict__ in, float* __restrict__ out, size_t n) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= n) return;
    float a0 = in[i], a1 = a0 + 1, a2 = a0 + 2, a3 = a0 + 3, a4 = a0 + 4, a5 = a0 + 5, a6 = a0 + 6, a7 = a0 + 7;
    #pragma unroll 1
    for (int k = 0; k < 64; ++k) {
        a0 = fmaf(a0, 1.01f, a1); a1 = fmaf(a1, 1.01f, a2); a2 = fmaf(a2, 1.01f, a3); a3 = fmaf(a3, 1.01f, a4);
        a4 = fmaf(a4, 1.01f, a5); a5 = fmaf(a5, 1.01f, a6); a6 = fmaf(a6, 1.01f, a7); a7 = fmaf(a7, 1.01f, a0);
    }
    out[i] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
}

typedef void (*KernelPtr)(const float*, float*, size_t);

void report(const char* name, KernelPtr k, const cudaDeviceProp& p, const float* in, float* out, size_t n) {
    cudaFuncAttributes fa; CUDA_CHECK(cudaFuncGetAttributes(&fa, k));
    printf("\n== %s: %d regs/thread, %zu B static smem, %zu B local (spill/stack) per thread\n",
           name, fa.numRegs, fa.sharedSizeBytes, fa.localSizeBytes);

    int minGrid = 0, suggested = 0;
    CUDA_CHECK(cudaOccupancyMaxPotentialBlockSize(&minGrid, &suggested, k, 0, 0));
    printf("   occupancy API suggests block size %d (min grid for full device: %d)\n", suggested, minGrid);

    cudaEvent_t a, b; CUDA_CHECK(cudaEventCreate(&a)); CUDA_CHECK(cudaEventCreate(&b));
    const int sizes[] = {32, 64, 128, 256, 512, 1024};
    printf("   block  blocks/SM  occupancy  time(ms, median of 10)\n");
    for (int bs : sizes) {
        if (bs > fa.maxThreadsPerBlock) { printf("   %5d  (exceeds this kernel's limit of %d threads/block from __launch_bounds__)\n", bs, fa.maxThreadsPerBlock); continue; }
        int bpsm = 0;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bpsm, k, bs, 0));
        double occ = (double)(bpsm * bs / 32) / (p.maxThreadsPerMultiProcessor / 32);
        if (bpsm == 0) { printf("   %5d  %9d  (cannot launch at this block size)\n", bs, bpsm); continue; }
        unsigned grid = (unsigned)((n + bs - 1) / bs);
        k<<<grid, bs>>>(in, out, n);                       // warm-up
        CUDA_CHECK(cudaGetLastError());                    // launch-config errors are NOT reported by the sync below
        CUDA_CHECK(cudaDeviceSynchronize());
        float t[10];
        for (int r = 0; r < 10; ++r) {
            CUDA_CHECK(cudaEventRecord(a));
            k<<<grid, bs>>>(in, out, n);
            CUDA_CHECK(cudaEventRecord(b));
            CUDA_CHECK(cudaEventSynchronize(b));
            CUDA_CHECK(cudaEventElapsedTime(&t[r], a, b));
        }
        // tiny insertion sort for the median
        for (int x = 1; x < 10; ++x) { float v = t[x]; int y = x - 1; while (y >= 0 && t[y] > v) { t[y+1] = t[y]; --y; } t[y+1] = v; }
        printf("   %5d  %9d  %8.0f%%  %8.3f\n", bs, bpsm, occ * 100.0, t[5]);
    }
}

int main() {
    cudaDeviceProp p; CUDA_CHECK(cudaGetDeviceProperties(&p, 0));
    printf("Device %s: %d SMs, max %d threads/SM, %d regs/SM, %zu B smem/SM (see docs for per-arch limits)\n",
           p.name, p.multiProcessorCount, p.maxThreadsPerMultiProcessor, p.regsPerMultiprocessor,
           p.sharedMemPerMultiprocessor);
    const size_t n = 1ull << 25;
    float *in, *out;
    CUDA_CHECK(cudaMalloc(&in, n * 4)); CUDA_CHECK(cudaMalloc(&out, n * 4));
    CUDA_CHECK(cudaMemset(in, 0, n * 4));

    report("light",        light,        p, in, out, n);
    report("heavy",        heavy,        p, in, out, n);
    report("heavy_capped", heavy_capped, p, in, out, n);

    // Expected reasoning: 'light' is memory-bound; time is nearly flat once occupancy is
    // enough to keep DRAM busy. 'heavy' has high register use -> lower occupancy, yet may
    // be as fast or faster than 'heavy_capped' because the 8 independent chains already
    // give ILP. Measure; do not assume. (block size 1024 may fail to launch for kernels
    // using many registers -- the API will then report 0 blocks/SM.)
    cudaFree(in); cudaFree(out);
    return 0;
}
