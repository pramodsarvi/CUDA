// 01_bench_harness.cu -- an honest GPU benchmarking harness (verified on GPU: RTX 4070, CUDA 13.0; see results/).
//
// Build:  nvcc -O3 -std=c++17 -lineinfo 01_bench_harness.cu -o bench
// Run:    ./bench
//
// What it demonstrates
//   1. WRONG timing: host clock around an async launch (measures launch cost only).
//   2. RIGHT timing: cudaEvent pairs, warm-up, many repetitions, median + min + max.
//   3. L2-cache flush between reps (so "cold" numbers are really DRAM numbers).
//   4. Effective bandwidth = bytes moved / time.
//
// Expected behaviour (reasoning, not measured): the "wrong" number is small and
// independent of N (the first launch may add lazy module-load time); the "right" number grows linearly with N once
// the kernel is large enough to be memory-bound.

#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <chrono>
#include <cuda_runtime.h>

#define CUDA_CHECK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) {            \
    fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
    exit(1); } } while (0)

// out[i] = a * in[i] : 1 read + 1 write of 4 bytes per element, 1 FLOP -> memory-bound.
__global__ void scale(const float* __restrict__ in, float* __restrict__ out, float a, size_t n) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n) out[i] = a * in[i];
}

// Writes a big buffer so the L2 cache holds junk, not our data.
__global__ void flush_kernel(float* junk, size_t n) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n) junk[i] = 1.0f;
}

int main() {
    const size_t N = 1ull << 26;                 // 64M floats = 256 MiB per buffer
    const int threads = 256;
    const int blocks = (int)((N + threads - 1) / threads);

    float *in, *out;
    CUDA_CHECK(cudaMalloc(&in,  N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&out, N * sizeof(float)));
    CUDA_CHECK(cudaMemset(in, 0, N * sizeof(float)));

    // Flush buffer: pick something much bigger than any L2 (hundreds of MiB is safe).
    const size_t FLUSH_N = 1ull << 27;           // 512 MiB
    float* junk; CUDA_CHECK(cudaMalloc(&junk, FLUSH_N * sizeof(float)));

    // ---------- WRONG: host timer around an async launch ----------
    auto t0 = std::chrono::high_resolution_clock::now();
    scale<<<blocks, threads>>>(in, out, 2.0f, N);   // returns immediately!
    auto t1 = std::chrono::high_resolution_clock::now();
    CUDA_CHECK(cudaDeviceSynchronize());            // the real work finishes here
    double wrong_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    printf("[WRONG] host-clock around async launch: %.4f ms (this is launch overhead, not kernel time)\n", wrong_ms);

    // ---------- RIGHT: events, warm-up, repetitions, statistics ----------
    // Warm-up: first launch pays for module load, clock ramp-up, cold caches/TLB.
    for (int i = 0; i < 5; ++i) scale<<<blocks, threads>>>(in, out, 2.0f, N);
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    for (int cold = 0; cold <= 1; ++cold) {
        const int REPS = 30;
        std::vector<float> ms(REPS);
        for (int r = 0; r < REPS; ++r) {
            if (cold) {  // evict our data from L2 before each timed run
                flush_kernel<<<(unsigned)((FLUSH_N + 255) / 256), 256>>>(junk, FLUSH_N);
            }
            CUDA_CHECK(cudaEventRecord(start));      // recorded in the same (default) stream
            scale<<<blocks, threads>>>(in, out, 2.0f, N);
            CUDA_CHECK(cudaEventRecord(stop));
            CUDA_CHECK(cudaEventSynchronize(stop));  // wait for 'stop' so elapsed time is valid
            CUDA_CHECK(cudaEventElapsedTime(&ms[r], start, stop));
        }
        std::sort(ms.begin(), ms.end());
        float med = ms[REPS / 2], mn = ms.front(), mx = ms.back();
        double bytes = 2.0 * N * sizeof(float);       // 1 read + 1 write
        printf("[%s] median %.3f ms  min %.3f  max %.3f  -> effective BW (median) %.1f GB/s\n",
               cold ? "COLD L2" : "WARM   ", med, mn, mx, bytes / (med * 1e-3) / 1e9);
    }
    // Always compare achieved GB/s to your GPU's *spec* peak (see 02_roofline_kernels.cu).
    // Typical well-written streaming kernels reach roughly 70-90% of spec peak (illustrative range).

    CUDA_CHECK(cudaGetLastError());
    cudaFree(in); cudaFree(out); cudaFree(junk);
    return 0;
}
