// 02_scan.cu -- Redesign #2: serial prefix sum -> work-efficient (Blelloch) scan.
// Build: nvcc -O2 -o scan 02_scan.cu
// Run:   ./scan
// NOTE: written without access to a compiler; compile and fix any typos locally.
// Exclusive scan: out[i] = in[0] + ... + in[i-1], out[0] = 0.
// Three-phase hierarchy: (1) scan each tile of 2*B elements, record tile totals,
// (2) scan the tile totals (recursively), (3) add each tile's offset.
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t err_ = (x); if (err_ != cudaSuccess) { \
  printf("CUDA error %s at %s:%d\n", cudaGetErrorString(err_), __FILE__, __LINE__); exit(1);} } while (0)

#define B 256   // threads per block; each block scans 2*B elements

__global__ void scan_tile(int* out, const int* in, int* sums, int n) {
  extern __shared__ int t[];                 // 2*B ints
  int tid = threadIdx.x;
  int base = blockIdx.x * 2 * B;
  int N = 2 * B;
  t[2 * tid]     = (base + 2 * tid     < n) ? in[base + 2 * tid]     : 0;
  t[2 * tid + 1] = (base + 2 * tid + 1 < n) ? in[base + 2 * tid + 1] : 0;

  // Up-sweep (reduce): build partial sums in place; t[N-1] ends as the tile total.
  int off = 1;
  for (int d = N >> 1; d > 0; d >>= 1) {
    __syncthreads();
    if (tid < d) {
      int ai = off * (2 * tid + 1) - 1;
      int bi = off * (2 * tid + 2) - 1;
      t[bi] += t[ai];
    }
    off <<= 1;
  }
  if (tid == 0) {
    if (sums) sums[blockIdx.x] = t[N - 1];
    t[N - 1] = 0;                            // identity for exclusive scan
  }
  // Down-sweep: push prefixes back down the tree.
  for (int d = 1; d < N; d <<= 1) {
    off >>= 1;
    __syncthreads();
    if (tid < d) {
      int ai = off * (2 * tid + 1) - 1;
      int bi = off * (2 * tid + 2) - 1;
      int tmp = t[ai];
      t[ai] = t[bi];
      t[bi] += tmp;
    }
  }
  __syncthreads();
  if (base + 2 * tid     < n) out[base + 2 * tid]     = t[2 * tid];
  if (base + 2 * tid + 1 < n) out[base + 2 * tid + 1] = t[2 * tid + 1];
}

__global__ void add_offsets(int* out, const int* offs, int n) {
  int base = blockIdx.x * 2 * B;
  int add = offs[blockIdx.x];
  int i0 = base + 2 * threadIdx.x;
  if (i0     < n) out[i0]     += add;
  if (i0 + 1 < n) out[i0 + 1] += add;
}

// Recursive host driver: d_in, d_out are device arrays of length n.
void scan_device(int* d_out, const int* d_in, int n) {
  int blocks = (n + 2 * B - 1) / (2 * B);
  size_t smem = 2 * B * sizeof(int);
  if (blocks == 1) {
    scan_tile<<<1, B, smem>>>(d_out, d_in, nullptr, n);
    CK(cudaGetLastError());
    return;
  }
  int *d_sums, *d_sums_scanned;
  CK(cudaMalloc(&d_sums, blocks * sizeof(int)));
  CK(cudaMalloc(&d_sums_scanned, blocks * sizeof(int)));
  scan_tile<<<blocks, B, smem>>>(d_out, d_in, d_sums, n);
  CK(cudaGetLastError());
  scan_device(d_sums_scanned, d_sums, blocks);       // scan of tile totals
  add_offsets<<<blocks, B>>>(d_out, d_sums_scanned, n);
  CK(cudaGetLastError());
  cudaFree(d_sums); cudaFree(d_sums_scanned);
}

int main() {
  int sizes[] = {8, 1000, 512, 513, 1 << 20, (1 << 20) + 12345};
  for (int n : sizes) {
    std::vector<int> h(n), ref(n), got(n);
    srand(7);
    for (int i = 0; i < n; i++) h[i] = rand() % 4;
    int acc = 0;
    for (int i = 0; i < n; i++) { ref[i] = acc; acc += h[i]; }   // CPU reference

    int *d_in, *d_out;
    CK(cudaMalloc(&d_in, n * sizeof(int)));
    CK(cudaMalloc(&d_out, n * sizeof(int)));
    CK(cudaMemcpy(d_in, h.data(), n * sizeof(int), cudaMemcpyHostToDevice));
    scan_device(d_out, d_in, n);
    CK(cudaMemcpy(got.data(), d_out, n * sizeof(int), cudaMemcpyDeviceToHost));
    int bad = 0;
    for (int i = 0; i < n; i++) if (got[i] != ref[i]) bad++;
    printf("n=%8d : %s (%d mismatches)\n", n, bad ? "FAIL" : "OK", bad);
    cudaFree(d_in); cudaFree(d_out);
  }
  // Hand-traced example from the README: [3 1 7 0 4 1 6 3] -> [0 3 4 11 11 15 16 22]
  return 0;
}
