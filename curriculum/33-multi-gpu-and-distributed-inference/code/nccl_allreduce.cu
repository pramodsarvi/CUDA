// nccl_allreduce.cu -- single-process, multi-GPU NCCL all-reduce with timing.
//
// Build: nvcc -O2 -o nccl_allreduce nccl_allreduce.cu -lnccl
//        (needs the NCCL dev package/headers; add -I/-L paths if installed elsewhere)
// Run:   ./nccl_allreduce            (uses all visible GPUs)
//
// NOT run in the RTX 4070 verification (needs hardware or a server it lacks; see results/results.tsv: SKIP). API calls used (all standard NCCL):
//   ncclCommInitAll, ncclAllReduce, ncclGroupStart/End, ncclCommDestroy.
//
// Idea: one process owns all N GPUs. Each GPU holds a buffer filled with
// (rank+1). After all-reduce(sum) every element must equal N(N+1)/2.
// We then time the collective for several message sizes and print
//   algbw = bytes / time
//   busbw = algbw * 2(N-1)/N     (the "bus bandwidth" convention used by nccl-tests,
//                                 comparable to link speed for ring all-reduce)
// Expected: small messages are latency-bound (tiny busbw); large messages
// approach a fraction of the NVLink/PCIe peak.
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cuda_runtime.h>
#include <nccl.h>

#define CK(x) do { cudaError_t err_ = (x); if (err_ != cudaSuccess) { \
  fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(err_), __FILE__, __LINE__); exit(1);} } while (0)
#define NK(x) do { ncclResult_t r = (x); if (r != ncclSuccess) { \
  fprintf(stderr, "NCCL %s at %s:%d\n", ncclGetErrorString(r), __FILE__, __LINE__); exit(1);} } while (0)

__global__ void fill(float* p, size_t n, float v) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i < n) p[i] = v;
}

int main() {
  int N = 0;
  CK(cudaGetDeviceCount(&N));
  if (N < 2) { printf("SKIP: needs >= 2 GPUs.\n"); return 0; }

  std::vector<int> devs(N);
  for (int i = 0; i < N; ++i) devs[i] = i;
  std::vector<ncclComm_t> comms(N);
  NK(ncclCommInitAll(comms.data(), N, devs.data()));

  const size_t maxCount = 64ull << 20;  // 64M floats = 256 MiB
  std::vector<float*> buf(N);
  std::vector<cudaStream_t> st(N);
  for (int i = 0; i < N; ++i) {
    CK(cudaSetDevice(i));
    CK(cudaMalloc(&buf[i], maxCount * sizeof(float)));
    CK(cudaStreamCreate(&st[i]));
  }

  printf("GPUs=%d\n%12s %12s %10s %10s %6s\n", N, "bytes", "time(us)", "algbw GB/s", "busbw GB/s", "ok");
  for (size_t count = 1024; count <= maxCount; count *= 4) {
    for (int i = 0; i < N; ++i) {
      CK(cudaSetDevice(i));
      fill<<<(unsigned)((count + 255) / 256), 256, 0, st[i]>>>(buf[i], count, (float)(i + 1));
      CK(cudaStreamSynchronize(st[i]));
    }
    // The first call (also the correctness check) doubles as the warm-up; it builds channels.
    auto run = [&]() {
      NK(ncclGroupStart());  // required when one thread drives several comms
      for (int i = 0; i < N; ++i)
        NK(ncclAllReduce(buf[i], buf[i], count, ncclFloat, ncclSum, comms[i], st[i]));  // in place
      NK(ncclGroupEnd());
    };
    // Warm-up on fresh data would change values (sum grows), so we verify on the FIRST call only.
    run();
    for (int i = 0; i < N; ++i) { CK(cudaSetDevice(i)); CK(cudaStreamSynchronize(st[i])); }
    float h0 = 0;
    CK(cudaSetDevice(0));
    CK(cudaMemcpy(&h0, buf[0], sizeof(float), cudaMemcpyDeviceToHost));
    bool ok = (h0 == (float)(N * (N + 1) / 2));

    // timing (values overflow-grow, irrelevant for timing; floats may reach inf, fine)
    cudaEvent_t a, b;
    CK(cudaSetDevice(0));
    CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    const int reps = 10;
    CK(cudaEventRecord(a, st[0]));
    for (int r = 0; r < reps; ++r) run();
    CK(cudaEventRecord(b, st[0]));
    for (int i = 0; i < N; ++i) { CK(cudaSetDevice(i)); CK(cudaStreamSynchronize(st[i])); }
    float ms = 0; CK(cudaEventElapsedTime(&ms, a, b));
    double t = ms * 1e-3 / reps;
    double bytes = (double)count * sizeof(float);
    double algbw = bytes / t / 1e9;
    double busbw = algbw * 2.0 * (N - 1) / N;
    printf("%12.0f %12.1f %10.2f %10.2f %6s\n", bytes, t * 1e6, algbw, busbw, ok ? "yes" : "NO");
    CK(cudaEventDestroy(a)); CK(cudaEventDestroy(b));
  }

  for (int i = 0; i < N; ++i) { CK(cudaSetDevice(i)); CK(cudaFree(buf[i])); CK(cudaStreamDestroy(st[i])); NK(ncclCommDestroy(comms[i])); }
  return 0;
}
