// nccl_allreduce.cu  --  NCCL all-reduce across all GPUs visible in ONE process (simplest setup).
// Verified on GPU (RTX 4070, CUDA 13.0; see results/).; needs >= 1 GPU (works with 1 but is trivial; use 2+).
//
// Build:  nvcc -O2 nccl_allreduce.cu -o nccl_allreduce -lnccl
// Run:    ./nccl_allreduce
//
// Each GPU i holds a buffer filled with the value (i+1). After all-reduce(sum), every GPU holds
// 1+2+...+G = G*(G+1)/2 in every element. With 4 GPUs: 10.
//
// Multi-process / multi-node setups use ncclGetUniqueId + MPI/torch.distributed + ncclCommInitRank;
// that path is what PyTorch DDP does for you. See README lesson on NCCL.

#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cuda_runtime.h>
#include <nccl.h>

#define CK(x) do { cudaError_t err_ = (x); if (err_ != cudaSuccess) { printf("CUDA %s line %d\n", cudaGetErrorString(err_), __LINE__); exit(1);} } while (0)
#define NK(x) do { ncclResult_t r = (x); if (r != ncclSuccess) { printf("NCCL %s line %d\n", ncclGetErrorString(r), __LINE__); exit(1);} } while (0)

int main() {
  int G = 0; CK(cudaGetDeviceCount(&G));
  printf("GPUs: %d\n", G);
  const size_t count = 1 << 20;                       // floats per GPU
  std::vector<int> devs(G); for (int i = 0; i < G; ++i) devs[i] = i;
  std::vector<ncclComm_t> comms(G);
  NK(ncclCommInitAll(comms.data(), G, devs.data()));  // one communicator per device

  std::vector<float*> buf(G); std::vector<cudaStream_t> st(G);
  for (int i = 0; i < G; ++i) {
    CK(cudaSetDevice(i));
    CK(cudaMalloc(&buf[i], count * sizeof(float)));
    CK(cudaStreamCreate(&st[i]));
    std::vector<float> h(count, (float)(i + 1));
    CK(cudaMemcpy(buf[i], h.data(), count * sizeof(float), cudaMemcpyHostToDevice));
  }

  NK(ncclGroupStart());                               // group calls so one thread can drive many GPUs
  for (int i = 0; i < G; ++i)
    NK(ncclAllReduce(buf[i], buf[i], count, ncclFloat, ncclSum, comms[i], st[i]));   // in-place
  NK(ncclGroupEnd());

  for (int i = 0; i < G; ++i) {
    CK(cudaSetDevice(i)); CK(cudaStreamSynchronize(st[i]));
    float v = 0; CK(cudaMemcpy(&v, buf[i], sizeof(float), cudaMemcpyDeviceToHost));
    printf("GPU %d: buf[0] = %g (expected %d)\n", i, v, G * (G + 1) / 2);
  }
  for (int i = 0; i < G; ++i) { CK(cudaSetDevice(i)); cudaFree(buf[i]); cudaStreamDestroy(st[i]); ncclCommDestroy(comms[i]); }
  return 0;
}
