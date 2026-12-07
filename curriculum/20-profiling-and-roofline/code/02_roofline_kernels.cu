// 02_roofline_kernels.cu -- sweep arithmetic intensity and watch the roofline appear.
// (verified on GPU: RTX 4070, CUDA 13.0; see results/)
//
// Build:  nvcc -O3 -std=c++17 -lineinfo 02_roofline_kernels.cu -o roofline
// Run:    ./roofline > roofline.csv        # CSV on stdout, notes on stderr
// Plot:   python3 06_roofline_plot.py roofline.csv --peak-gflops <FP32 peak> --peak-gbs <DRAM peak>
//
// Idea: one kernel, templated on ITERS = number of dependent FMAs per loaded element.
//   bytes per element = 8 (4 read + 4 write), flops per element = 2*ITERS (1 FMA = 2 flop)
//   AI = 2*ITERS / 8 = ITERS/4 flop/byte.
// Low ITERS  -> memory-bound: GFLOP/s grows linearly with ITERS (the sloped roof).
// High ITERS -> compute-bound: GFLOP/s flattens at a ceiling (the flat roof).
// The knee sits at AI = peak_flops / peak_bandwidth (the "machine balance").

#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>

#define CUDA_CHECK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) {            \
    fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
    exit(1); } } while (0)

template <int ITERS>
__global__ void fma_chain(const float* __restrict__ in, float* __restrict__ out, size_t n) {
    // Grid-stride loop: works for any n and any grid size.
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n;
         i += (size_t)gridDim.x * blockDim.x) {
        float x = in[i];
        float y = 1.0001f;
        #pragma unroll
        for (int k = 0; k < ITERS; ++k) {
            x = fmaf(x, y, 0.5f);   // dependent chain: compiler can't delete it, and it is 2 flop each
        }
        out[i] = x;                  // store result so work isn't dead-code-eliminated
    }
}

template <int ITERS>
void run(const float* in, float* out, size_t n, int blocks, int threads) {
    cudaEvent_t a, b; CUDA_CHECK(cudaEventCreate(&a)); CUDA_CHECK(cudaEventCreate(&b));
    for (int w = 0; w < 3; ++w) fma_chain<ITERS><<<blocks, threads>>>(in, out, n);  // warm-up
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> t(20);
    for (auto& ms : t) {
        CUDA_CHECK(cudaEventRecord(a));
        fma_chain<ITERS><<<blocks, threads>>>(in, out, n);
        CUDA_CHECK(cudaEventRecord(b));
        CUDA_CHECK(cudaEventSynchronize(b));
        CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
    }
    std::sort(t.begin(), t.end());
    double sec = t[t.size() / 2] * 1e-3;
    double flops = 2.0 * ITERS * (double)n;
    double bytes = 8.0 * (double)n;
    printf("%d,%.4f,%.2f,%.2f\n", ITERS, flops / bytes, flops / sec / 1e9, bytes / sec / 1e9);
    CUDA_CHECK(cudaEventDestroy(a)); CUDA_CHECK(cudaEventDestroy(b));
}

int main() {
    cudaDeviceProp p; CUDA_CHECK(cudaGetDeviceProperties(&p, 0));
    fprintf(stderr, "Device: %s, %d SMs, CC %d.%d\n", p.name, p.multiProcessorCount, p.major, p.minor);
    fprintf(stderr, "Look up FP32 peak and DRAM peak for this exact GPU in NVIDIA's spec sheet;\n"
                    "this program deliberately does not guess them.\n");

    const size_t n = 1ull << 26;
    float *in, *out;
    CUDA_CHECK(cudaMalloc(&in, n * 4)); CUDA_CHECK(cudaMalloc(&out, n * 4));
    CUDA_CHECK(cudaMemset(in, 0, n * 4));
    const int threads = 256;
    const int blocks = p.multiProcessorCount * 8;   // a few waves; grid-stride handles the rest

    printf("iters,ai_flop_per_byte,gflops,gbs\n");
    run<1>(in, out, n, blocks, threads);
    run<2>(in, out, n, blocks, threads);
    run<4>(in, out, n, blocks, threads);
    run<8>(in, out, n, blocks, threads);
    run<16>(in, out, n, blocks, threads);
    run<32>(in, out, n, blocks, threads);
    run<64>(in, out, n, blocks, threads);
    run<128>(in, out, n, blocks, threads);
    run<256>(in, out, n, blocks, threads);
    run<512>(in, out, n, blocks, threads);
    run<1024>(in, out, n, blocks, threads);

    // Caveat for the learner: the dependent chain gives each thread little ILP, so the
    // flat ceiling you measure may sit below the spec FP32 peak until occupancy is high
    // enough to hide FMA latency. That gap is itself a lesson (Lesson 4: latency hiding).
    cudaFree(in); cudaFree(out);
    return 0;
}
