// libcudacxx_demo.cu  --  libcu++ : standard-C++-style library usable in __device__ code.
// Verified on GPU (RTX 4070, CUDA 13.0; see results/). Ships with the CUDA Toolkit (<cuda/...> and <cuda/std/...>).
//
// Build:  nvcc -O2 -std=c++17 libcudacxx_demo.cu -o libcudacxx_demo
// Run:    ./libcudacxx_demo
//
// Expected: counter == N (every thread adds 1 exactly once, atomically);
//           max is the largest of {i%97, 7i%97, i^2%97} over all i (almost surely 96); cuda::std::array works in a kernel.
// (<cuda/std/algorithm> may not exist in old toolkits; then use <cuda/std/functional> or plain ?: for max.)

#include <cstdio>
#include <vector>
#include <cuda/atomic>
#include <cuda/std/array>
// (max written with ?: below: <cuda/std/algorithm> is absent in CUDA 13.0)

__global__ void k(int *counter, int *maxout, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;

  // atomic_ref wraps an ordinary int in global memory and gives it a scope + memory order.
  cuda::atomic_ref<int, cuda::thread_scope_device> c(*counter);
  c.fetch_add(1, cuda::std::memory_order_relaxed);

  cuda::std::array<int, 3> a = {i % 97, (i * 7) % 97, (int)(((long long)i * i) % 97)};   // std::array in device code
  int m01 = a[0] > a[1] ? a[0] : a[1]; int m = m01 > a[2] ? m01 : a[2];
  cuda::atomic_ref<int, cuda::thread_scope_device> mx(*maxout);
  mx.fetch_max(m, cuda::std::memory_order_relaxed);   // fetch_max availability depends on version; see docs
}

int main() {
  const int N = 1 << 16;
  int *d; cudaMallocManaged(&d, 2 * sizeof(int));
  d[0] = 0; d[1] = 0;
  k<<<(N + 255) / 256, 256>>>(d, d + 1, N);
  cudaDeviceSynchronize();
  printf("counter = %d (expected %d), max = %d\n", d[0], N, d[1]);
  cudaFree(d);
  return 0;
}
