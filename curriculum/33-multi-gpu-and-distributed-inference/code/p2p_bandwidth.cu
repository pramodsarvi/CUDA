// p2p_bandwidth.cu -- measure GPU<->GPU copy bandwidth and check peer access.
//
// Build: nvcc -O2 -o p2p_bandwidth p2p_bandwidth.cu
// Run:   ./p2p_bandwidth          (needs >= 2 GPUs)
// Companion command: nvidia-smi topo -m   (prints NV#/PIX/PXB/PHB/NODE/SYS links)
//
// NOT run in the RTX 4070 verification (needs hardware or a server it lacks; see results/results.tsv: SKIP). (no GPU, no compiler).
//
// What it does:
//   1. For every ordered pair (i,j) asks cudaDeviceCanAccessPeer.
//   2. Enables peer access where possible (so copies go over NVLink/PCIe P2P
//      instead of bouncing through host memory).
//   3. Times a 256 MiB cudaMemcpyPeerAsync i->j with CUDA events.
// Expected behaviour (reasoning, not measured): NVLink pairs show a much higher
// number than PCIe-only pairs; pairs without P2P get staged through the host
// and are slower still. Absolute values depend on your machine.
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t err_ = (x); if (err_ != cudaSuccess) { \
  fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(err_), __FILE__, __LINE__); exit(1);} } while (0)

int main() {
  int n = 0;
  CK(cudaGetDeviceCount(&n));
  if (n < 2) { printf("SKIP: needs at least 2 GPUs (found %d).\n", n); return 0; }

  const size_t bytes = 256ull << 20;  // 256 MiB: big enough to hide launch latency
  void* buf[16];
  if (n > 16) n = 16;
  for (int i = 0; i < n; ++i) { CK(cudaSetDevice(i)); CK(cudaMalloc(&buf[i], bytes)); }

  printf("Peer-access matrix (1 = direct P2P possible)\n     ");
  for (int j = 0; j < n; ++j) printf("%4d", j);
  printf("\n");
  for (int i = 0; i < n; ++i) {
    printf("%4d ", i);
    for (int j = 0; j < n; ++j) {
      int can = 0;
      if (i != j) CK(cudaDeviceCanAccessPeer(&can, i, j));
      printf("%4d", i == j ? 0 : can);
    }
    printf("\n");
  }

  // Enable peer access in both directions where supported.
  for (int i = 0; i < n; ++i) {
    CK(cudaSetDevice(i));
    for (int j = 0; j < n; ++j) {
      if (i == j) continue;
      int can = 0;
      CK(cudaDeviceCanAccessPeer(&can, i, j));
      if (can) {
        cudaError_t e = cudaDeviceEnablePeerAccess(j, 0);
        if (e == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();  // clear
        else CK(e);
      }
    }
  }

  printf("\nUnidirectional copy bandwidth, GB/s (row = src, col = dst)\n     ");
  for (int j = 0; j < n; ++j) printf("%8d", j);
  printf("\n");
  for (int i = 0; i < n; ++i) {
    printf("%4d ", i);
    for (int j = 0; j < n; ++j) {
      if (i == j) { printf("%8s", "-"); continue; }
      CK(cudaSetDevice(i));
      cudaStream_t s; CK(cudaStreamCreate(&s));
      cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
      // warm-up
      CK(cudaMemcpyPeerAsync(buf[j], j, buf[i], i, bytes, s));
      CK(cudaStreamSynchronize(s));
      const int reps = 5;
      CK(cudaEventRecord(a, s));
      for (int r = 0; r < reps; ++r) CK(cudaMemcpyPeerAsync(buf[j], j, buf[i], i, bytes, s));
      CK(cudaEventRecord(b, s));
      CK(cudaEventSynchronize(b));
      float ms = 0; CK(cudaEventElapsedTime(&ms, a, b));
      double gbs = (double)bytes * reps / (ms * 1e-3) / 1e9;
      printf("%8.1f", gbs);
      CK(cudaEventDestroy(a)); CK(cudaEventDestroy(b)); CK(cudaStreamDestroy(s));
    }
    printf("\n");
  }
  for (int i = 0; i < n; ++i) { CK(cudaSetDevice(i)); CK(cudaFree(buf[i])); }
  return 0;
}
