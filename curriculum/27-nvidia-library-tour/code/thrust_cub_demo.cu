// thrust_cub_demo.cu  --  Thrust (host-style STL for GPU) and CUB (low-level, fast primitives)
// Verified on GPU (RTX 4070, CUDA 13.0; see results/). (no GPU/nvcc there). Check it compiles on your machine.
//
// Build:  nvcc -O2 -std=c++17 thrust_cub_demo.cu -o thrust_cub_demo
// Run:    ./thrust_cub_demo
//
// Expected behaviour (by reasoning):
//   sum of 0..N-1 (N=1<<20) as long long = N*(N-1)/2 = 549755289600 ; both Thrust and CUB must agree.
//   sorted keys are non-decreasing ; exclusive scan of all-ones gives 0,1,2,...

#include <cuda/std/functional>
#include <cstdio>
#include <vector>
#include <cstdlib>
#include <thrust/device_vector.h>
#include <thrust/host_vector.h>
#include <thrust/sequence.h>
#include <thrust/transform.h>
#include <thrust/reduce.h>
#include <thrust/sort.h>
#include <thrust/functional.h>
#include <cub/cub.cuh>

#define CK(x) do { cudaError_t err_ = (x); if (err_ != cudaSuccess) { \
  printf("CUDA error %s at %s:%d\n", cudaGetErrorString(err_), __FILE__, __LINE__); exit(1);} } while (0)

int main() {
  const int N = 1 << 20;

  // ---------------- Thrust: reads like the C++ STL, runs on the GPU ----------------
  thrust::device_vector<long long> d(N);          // allocates device memory (cudaMalloc inside)
  thrust::sequence(d.begin(), d.end());           // 0,1,2,...
  // transform with a built-in functor: d[i] = d[i] * 1  (identity; shows the pattern)
  thrust::transform(d.begin(), d.end(), d.begin(), cuda::std::identity{});
  long long s_thrust = thrust::reduce(d.begin(), d.end(), 0LL, thrust::plus<long long>());
  printf("Thrust reduce = %lld (expected %lld)\n", s_thrust, (long long)N * (N - 1) / 2);

  // sort random keys
  thrust::host_vector<int> hk(N);
  for (int i = 0; i < N; ++i) hk[i] = rand();
  thrust::device_vector<int> dk = hk;             // H2D copy
  thrust::sort(dk.begin(), dk.end());             // radix sort for int keys under the hood
  thrust::host_vector<int> back = dk;
  bool ok = true;
  for (int i = 1; i < N; ++i) ok &= (back[i - 1] <= back[i]);
  printf("Thrust sort sorted? %s\n", ok ? "yes" : "NO");

  // ---------------- CUB: the "two-call" pattern ----------------
  // CUB device-wide algorithms do not allocate. Call 1 (temp==nullptr) only reports how many
  // scratch bytes it needs; you allocate; Call 2 does the work.
  long long *d_in = thrust::raw_pointer_cast(d.data());   // reuse Thrust's buffer
  long long *d_out;  CK(cudaMalloc(&d_out, sizeof(long long)));
  void *d_tmp = nullptr;  size_t tmp_bytes = 0;
  CK(cub::DeviceReduce::Sum(d_tmp, tmp_bytes, d_in, d_out, N));   // call 1: size query
  CK(cudaMalloc(&d_tmp, tmp_bytes));
  CK(cub::DeviceReduce::Sum(d_tmp, tmp_bytes, d_in, d_out, N));   // call 2: real work
  long long s_cub = 0;
  CK(cudaMemcpy(&s_cub, d_out, sizeof(long long), cudaMemcpyDeviceToHost));
  printf("CUB DeviceReduce::Sum = %lld (scratch %zu bytes)\n", s_cub, tmp_bytes);

  // Exclusive prefix sum of ones: out[i] = number of elements before i.
  thrust::device_vector<int> ones(N, 1), scan_out(N);
  int *p_in = thrust::raw_pointer_cast(ones.data());
  int *p_out = thrust::raw_pointer_cast(scan_out.data());
  void *t2 = nullptr; size_t t2b = 0;
  CK(cub::DeviceScan::ExclusiveSum(t2, t2b, p_in, p_out, N));
  CK(cudaMalloc(&t2, t2b));
  CK(cub::DeviceScan::ExclusiveSum(t2, t2b, p_in, p_out, N));
  printf("scan_out[0]=%d scan_out[N-1]=%d (expected 0 and %d)\n",
         (int)scan_out[0], (int)scan_out[N - 1], N - 1);

  CK(cudaFree(d_tmp)); CK(cudaFree(t2)); CK(cudaFree(d_out));
  return 0;
}
