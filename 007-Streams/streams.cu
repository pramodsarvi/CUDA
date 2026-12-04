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

__global__ void scaleAdd(const float* in, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = in[i];
        for (int k = 0; k < 200; k++) v = v * 1.0001f + 0.5f;   // fake work
        out[i] = v;
    }
}

int main() {
    const int N = 1 << 24, STREAMS = 4, CHUNK = N / STREAMS, BLOCK = 256;
    size_t bytes = (size_t)N * sizeof(float);

    // Async copies need PINNED (page-locked) host memory.
    float *h_in, *h_out_a, *h_out_b;
    CHECK(cudaMallocHost(&h_in, bytes));
    CHECK(cudaMallocHost(&h_out_a, bytes));
    CHECK(cudaMallocHost(&h_out_b, bytes));
    for (int i = 0; i < N; i++) h_in[i] = 1.0f;

    float *d_in, *d_out;
    CHECK(cudaMalloc(&d_in, bytes));
    CHECK(cudaMalloc(&d_out, bytes));

    cudaEvent_t t0, t1;
    CHECK(cudaEventCreate(&t0)); CHECK(cudaEventCreate(&t1));
    float ms;

    // A) Sequential: copy all, compute all, copy all back.
    CHECK(cudaEventRecord(t0));
    CHECK(cudaMemcpy(d_in, h_in, bytes, cudaMemcpyHostToDevice));
    scaleAdd<<<(N + BLOCK - 1) / BLOCK, BLOCK>>>(d_in, d_out, N);
    CHECK(cudaMemcpy(h_out_a, d_out, bytes, cudaMemcpyDeviceToHost));
    CHECK(cudaEventRecord(t1)); CHECK(cudaEventSynchronize(t1));
    CHECK(cudaEventElapsedTime(&ms, t0, t1));
    printf("sequential : %.2f ms\n", ms);

    // B) Streams: each chunk does copy-in, compute, copy-out in its own stream,
    //    so chunk k's compute overlaps chunk k+1's copy.
    cudaStream_t s[STREAMS];
    for (int i = 0; i < STREAMS; i++) CHECK(cudaStreamCreate(&s[i]));

    CHECK(cudaEventRecord(t0));
    for (int i = 0; i < STREAMS; i++) {
        int off = i * CHUNK;
        CHECK(cudaMemcpyAsync(d_in + off, h_in + off, CHUNK * sizeof(float), cudaMemcpyHostToDevice, s[i]));
        scaleAdd<<<(CHUNK + BLOCK - 1) / BLOCK, BLOCK, 0, s[i]>>>(d_in + off, d_out + off, CHUNK);
        CHECK(cudaMemcpyAsync(h_out_b + off, d_out + off, CHUNK * sizeof(float), cudaMemcpyDeviceToHost, s[i]));
    }
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaEventRecord(t1)); CHECK(cudaEventSynchronize(t1));
    CHECK(cudaEventElapsedTime(&ms, t0, t1));
    printf("%d streams  : %.2f ms\n", STREAMS, ms);

    int bad = 0;
    for (int i = 0; i < N; i++) if (h_out_a[i] != h_out_b[i]) bad++;
    printf("results %s\n", bad ? "DIFFER" : "match");

    for (int i = 0; i < STREAMS; i++) cudaStreamDestroy(s[i]);
    cudaFree(d_in); cudaFree(d_out);
    cudaFreeHost(h_in); cudaFreeHost(h_out_a); cudaFreeHost(h_out_b);
    return 0;
}
