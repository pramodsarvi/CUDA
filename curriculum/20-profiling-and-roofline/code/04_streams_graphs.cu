// 04_streams_graphs.cu -- streams for overlap, and CUDA Graphs for cutting launch overhead.
// (verified on GPU: RTX 4070, CUDA 13.0; see results/)
//
// Build:  nvcc -O3 -std=c++17 -lineinfo 04_streams_graphs.cu -o sg
// Run:    ./sg
// Trace:  nsys profile -o sg_trace --trace=cuda,nvtx ./sg     (then open sg_trace.nsys-rep)
//
// Part A: pipeline chunks through H2D copy -> kernel -> D2H copy on several streams.
//         Needs pinned host memory (cudaMallocHost) for copies to be truly async.
// Part B: launch 1000 tiny kernels (a) one by one, (b) as one captured CUDA Graph.

#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <nvtx3/nvToolsExt.h>   // header-only NVTX v3 ships with recent CUDA toolkits; if the
                                // include fails, delete the nvtx lines -- they are optional.

#define CUDA_CHECK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) {            \
    fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
    exit(1); } } while (0)

__global__ void busy(float* d, size_t n, int rounds) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n) { float x = d[i]; for (int r = 0; r < rounds; ++r) x = x * 1.0001f + 0.0001f; d[i] = x; }
}

__global__ void tiny(float* d) { d[threadIdx.x] += 1.0f; }   // ~zero work: launch overhead dominates

static float time_ms(cudaEvent_t a, cudaEvent_t b) { float ms; CUDA_CHECK(cudaEventElapsedTime(&ms, a, b)); return ms; }

int main() {
    cudaEvent_t e0, e1; CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));

    // ---------------- Part A: streams ----------------
    {
        nvtxRangePushA("PartA_streams");
        const size_t N = 1ull << 26;                  // 64M floats = 256 MiB
        const int NSTREAMS = 4;
        const size_t chunk = N / NSTREAMS;
        float *h, *d;
        CUDA_CHECK(cudaMallocHost(&h, N * 4));        // PINNED. With malloc() copies would serialize/stage.
        CUDA_CHECK(cudaMalloc(&d, N * 4));
        for (size_t i = 0; i < N; ++i) h[i] = 1.0f;

        cudaStream_t s[NSTREAMS];
        for (auto& st : s) CUDA_CHECK(cudaStreamCreate(&st));   // blocking-with-legacy-default; see docs
        const int threads = 256;

        // Serial baseline: everything in one stream.
        CUDA_CHECK(cudaEventRecord(e0, s[0]));
        CUDA_CHECK(cudaMemcpyAsync(d, h, N * 4, cudaMemcpyHostToDevice, s[0]));
        busy<<<(unsigned)((N + threads - 1) / threads), threads, 0, s[0]>>>(d, N, 200);
        CUDA_CHECK(cudaMemcpyAsync(h, d, N * 4, cudaMemcpyDeviceToHost, s[0]));
        CUDA_CHECK(cudaEventRecord(e1, s[0]));
        CUDA_CHECK(cudaEventSynchronize(e1));
        printf("A1 single stream, 3 phases:   %.2f ms\n", time_ms(e0, e1));

        // Pipelined: each stream handles a chunk; copy of chunk k+1 overlaps compute of chunk k.
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaEventRecord(e0, 0));
        for (int k = 0; k < NSTREAMS; ++k) {
            size_t off = k * chunk;
            CUDA_CHECK(cudaMemcpyAsync(d + off, h + off, chunk * 4, cudaMemcpyHostToDevice, s[k]));
            busy<<<(unsigned)((chunk + threads - 1) / threads), threads, 0, s[k]>>>(d + off, chunk, 200);
            CUDA_CHECK(cudaMemcpyAsync(h + off, d + off, chunk * 4, cudaMemcpyDeviceToHost, s[k]));
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaEventRecord(e1, 0));
        CUDA_CHECK(cudaEventSynchronize(e1));
        printf("A2 %d streams, pipelined:      %.2f ms  (expect less if H2D/D2H engines and SMs overlap)\n",
               NSTREAMS, time_ms(e0, e1));
        // Reasoning: ideal pipeline time ~ max(total_copy, total_compute) + one chunk of the other,
        // not their sum. Check in Nsight Systems that the rows actually overlap.

        for (auto& st : s) CUDA_CHECK(cudaStreamDestroy(st));
        cudaFreeHost(h); cudaFree(d);
        nvtxRangePop();
    }

    // ---------------- Part B: CUDA Graphs ----------------
    {
        nvtxRangePushA("PartB_graphs");
        float* d; CUDA_CHECK(cudaMalloc(&d, 1024 * sizeof(float)));
        CUDA_CHECK(cudaMemset(d, 0, 1024 * sizeof(float)));
        cudaStream_t s; CUDA_CHECK(cudaStreamCreate(&s));
        const int K = 1000;

        // (a) 1000 individual launches
        tiny<<<1, 256, 0, s>>>(d); CUDA_CHECK(cudaStreamSynchronize(s));         // warm-up
        CUDA_CHECK(cudaEventRecord(e0, s));
        for (int i = 0; i < K; ++i) tiny<<<1, 256, 0, s>>>(d);
        CUDA_CHECK(cudaEventRecord(e1, s));
        CUDA_CHECK(cudaEventSynchronize(e1));
        float t_plain = time_ms(e0, e1);
        printf("B1 %d plain launches:          %.3f ms  (%.2f us/launch)\n", K, t_plain, t_plain * 1000 / K);

        // (b) capture the same 1000 launches once, replay with a single cudaGraphLaunch
        cudaGraph_t graph; cudaGraphExec_t exec;
        CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
        for (int i = 0; i < K; ++i) tiny<<<1, 256, 0, s>>>(d);   // recorded, NOT executed
        CUDA_CHECK(cudaStreamEndCapture(s, &graph));
        CUDA_CHECK(cudaGraphInstantiateWithFlags(&exec, graph, 0)); // pays one-time cost
        CUDA_CHECK(cudaGraphLaunch(exec, s)); CUDA_CHECK(cudaStreamSynchronize(s));  // warm-up
        CUDA_CHECK(cudaEventRecord(e0, s));
        CUDA_CHECK(cudaGraphLaunch(exec, s));
        CUDA_CHECK(cudaEventRecord(e1, s));
        CUDA_CHECK(cudaEventSynchronize(e1));
        float t_graph = time_ms(e0, e1);
        printf("B2 1 graph of %d kernels:      %.3f ms  (%.2f us/kernel)\n", K, t_graph, t_graph * 1000 / K);
        printf("   Expect graph <= plain for tiny kernels; for big kernels the difference vanishes.\n");

        CUDA_CHECK(cudaGraphExecDestroy(exec)); CUDA_CHECK(cudaGraphDestroy(graph));
        CUDA_CHECK(cudaStreamDestroy(s)); cudaFree(d);
        nvtxRangePop();
    }
    return 0;
}
