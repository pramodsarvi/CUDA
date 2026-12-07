// cub_equivalents.cu -- the library versions of everything in this module.
// verified on GPU (RTX 4070, CUDA 13.0) HERE. CUB ships with the CUDA Toolkit (header-only, <cub/cub.cuh>).
// Check the CUB docs for your toolkit version if a signature differs.
//
// Build:  nvcc -O3 -std=c++17 -arch=native cub_equivalents.cu -o cub_equivalents
// Run:    ./cub_equivalents
//
// CUB's "device-wide" functions use a TWO-CALL pattern:
//   call 1 with d_temp_storage == nullptr  -> returns required temp_bytes
//   call 2 with allocated temp storage      -> does the work

#include <cstdio>
#include <cstdlib>
#include <vector>
#include <numeric>
#include <cub/cub.cuh>
#include <cuda_runtime.h>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1);} } while (0)

// Block-level collectives: use inside your own kernel (replaces block_sum / scan_tile).
constexpr int BT = 256;
__global__ void block_level_demo(const int* in, int* block_sums, int* scanned, int n) {
  using BlockReduce = cub::BlockReduce<int, BT>;
  using BlockScan   = cub::BlockScan<int, BT>;
  __shared__ union { typename BlockReduce::TempStorage r; typename BlockScan::TempStorage s; } tmp;
  int i = blockIdx.x * BT + threadIdx.x;
  int v = (i < n) ? in[i] : 0;
  int total = BlockReduce(tmp.r).Sum(v);            // valid in thread 0 only
  if (threadIdx.x == 0) block_sums[blockIdx.x] = total;
  __syncthreads();                                   // required before reusing TempStorage
  int incl;
  BlockScan(tmp.s).InclusiveSum(v, incl);           // every thread gets its prefix
  if (i < n) scanned[i] = incl;
}

// Warp-level collective: replaces warp_sum with shuffles.
__global__ void warp_level_demo(const int* in, int* warp_sums) {
  using WarpReduce = cub::WarpReduce<int>;
  __shared__ typename WarpReduce::TempStorage tmp[BT / 32];   // one per warp
  int w = threadIdx.x / 32;
  int total = WarpReduce(tmp[w]).Sum(in[blockIdx.x * BT + threadIdx.x]);
  if ((threadIdx.x & 31) == 0) warp_sums[blockIdx.x * (BT / 32) + w] = total;
}

int main() {
  const int n = 1 << 20;
  std::vector<int> h(n, 1);                       // all ones: sum = n, scan[i] = i+1
  int *d_in, *d_out;
  CK(cudaMalloc(&d_in, n * 4)); CK(cudaMalloc(&d_out, n * 4));
  CK(cudaMemcpy(d_in, h.data(), n * 4, cudaMemcpyHostToDevice));

  // ---- DeviceReduce::Sum  (replaces reduce_v0..v7)
  int* d_sum; CK(cudaMalloc(&d_sum, 4));
  void* d_temp = nullptr; size_t temp_bytes = 0;
  cub::DeviceReduce::Sum(d_temp, temp_bytes, d_in, d_sum, n);   // size query
  CK(cudaMalloc(&d_temp, temp_bytes));
  cub::DeviceReduce::Sum(d_temp, temp_bytes, d_in, d_sum, n);   // real run
  int s; CK(cudaMemcpy(&s, d_sum, 4, cudaMemcpyDeviceToHost));
  printf("DeviceReduce::Sum      = %d (expect %d)\n", s, n);
  CK(cudaFree(d_temp)); d_temp = nullptr; temp_bytes = 0;

  // ---- DeviceReduce::Max
  cub::DeviceReduce::Max(d_temp, temp_bytes, d_in, d_sum, n);
  CK(cudaMalloc(&d_temp, temp_bytes));
  cub::DeviceReduce::Max(d_temp, temp_bytes, d_in, d_sum, n);
  CK(cudaMemcpy(&s, d_sum, 4, cudaMemcpyDeviceToHost));
  printf("DeviceReduce::Max      = %d (expect 1)\n", s);
  CK(cudaFree(d_temp)); d_temp = nullptr; temp_bytes = 0;

  // ---- DeviceScan::InclusiveSum  (replaces the 3-phase scan; real CUB uses
  //      single-pass decoupled look-back internally)
  cub::DeviceScan::InclusiveSum(d_temp, temp_bytes, d_in, d_out, n);
  CK(cudaMalloc(&d_temp, temp_bytes));
  cub::DeviceScan::InclusiveSum(d_temp, temp_bytes, d_in, d_out, n);
  int last; CK(cudaMemcpy(&last, d_out + n - 1, 4, cudaMemcpyDeviceToHost));
  printf("DeviceScan::InclusiveSum last = %d (expect %d)\n", last, n);
  CK(cudaFree(d_temp)); d_temp = nullptr; temp_bytes = 0;

  // ---- DeviceSegmentedReduce::Sum: one sum per row of a [R x C] matrix
  //      (the "row statistics" half of softmax / layernorm)
  const int R = 1024, C = n / R;
  std::vector<int> offs(R + 1); for (int r = 0; r <= R; ++r) offs[r] = r * C;
  int *d_offs, *d_rows; CK(cudaMalloc(&d_offs, (R + 1) * 4)); CK(cudaMalloc(&d_rows, R * 4));
  CK(cudaMemcpy(d_offs, offs.data(), (R + 1) * 4, cudaMemcpyHostToDevice));
  cub::DeviceSegmentedReduce::Sum(d_temp, temp_bytes, d_in, d_rows, R, d_offs, d_offs + 1);
  CK(cudaMalloc(&d_temp, temp_bytes));
  cub::DeviceSegmentedReduce::Sum(d_temp, temp_bytes, d_in, d_rows, R, d_offs, d_offs + 1);
  std::vector<int> rows(R); CK(cudaMemcpy(rows.data(), d_rows, R * 4, cudaMemcpyDeviceToHost));
  printf("DeviceSegmentedReduce::Sum row0 = %d (expect %d)\n", rows[0], C);

  // ---- block-level and warp-level
  int blocks = n / BT;
  int *d_bs, *d_sc, *d_ws; CK(cudaMalloc(&d_bs, blocks * 4)); CK(cudaMalloc(&d_sc, n * 4));
  CK(cudaMalloc(&d_ws, blocks * (BT / 32) * 4));
  block_level_demo<<<blocks, BT>>>(d_in, d_bs, d_sc, n);
  warp_level_demo<<<blocks, BT>>>(d_in, d_ws);
  CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
  int b0, w0, sc255; CK(cudaMemcpy(&b0, d_bs, 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(&w0, d_ws, 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(&sc255, d_sc + 255, 4, cudaMemcpyDeviceToHost));
  printf("BlockReduce block0 = %d (expect %d), WarpReduce warp0 = %d (expect 32), BlockScan[255] = %d (expect 256)\n",
         b0, BT, w0, sc255);
  return 0;
}
