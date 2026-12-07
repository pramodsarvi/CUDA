// 04_merge_rank.cu -- Redesign #4: serial two-pointer merge -> merge by ranking.
// Build: nvcc -O2 -o merge_rank 04_merge_rank.cu
// Run:   ./merge_rank
// NOTE: written without access to a compiler; compile and fix any typos locally.
// Each element finds its final output position independently by binary search:
//   pos(A[i]) = i + #(B < A[i])      (lower_bound in B)
//   pos(B[j]) = j + #(A <= B[j])     (upper_bound in A)  -- asymmetric to break ties
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <vector>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t err_ = (x); if (err_ != cudaSuccess) { \
  printf("CUDA error %s at %s:%d\n", cudaGetErrorString(err_), __FILE__, __LINE__); exit(1);} } while (0)

__device__ int lower_bound_dev(const int* a, int n, int key) {   // # of elements < key
  int lo = 0, hi = n;
  while (lo < hi) { int m = (lo + hi) >> 1; if (a[m] < key) lo = m + 1; else hi = m; }
  return lo;
}
__device__ int upper_bound_dev(const int* a, int n, int key) {   // # of elements <= key
  int lo = 0, hi = n;
  while (lo < hi) { int m = (lo + hi) >> 1; if (a[m] <= key) lo = m + 1; else hi = m; }
  return lo;
}

__global__ void merge_rank(const int* A, int na, const int* B, int nb, int* C) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t < na) {
    C[t + lower_bound_dev(B, nb, A[t])] = A[t];
  } else if (t < na + nb) {
    int j = t - na;
    C[j + upper_bound_dev(A, na, B[j])] = B[j];
  }
}

int main() {
  // Tiny hand-traced case first: A=[1 3 5 7], B=[2 3 6 8] -> [1 2 3 3 5 6 7 8]
  std::vector<std::pair<std::vector<int>, std::vector<int>>> cases;
  cases.push_back({{1, 3, 5, 7}, {2, 3, 6, 8}});
  std::vector<int> a(1000003), b(777777);               // large case with many duplicates
  srand(5);
  for (auto& x : a) x = rand() % 5000;
  for (auto& x : b) x = rand() % 5000;
  std::sort(a.begin(), a.end()); std::sort(b.begin(), b.end());
  cases.push_back({a, b});

  for (auto& c : cases) {
    const std::vector<int>& A = c.first; const std::vector<int>& Bv = c.second;
    int na = (int)A.size(), nb = (int)Bv.size();
    std::vector<int> ref(na + nb), got(na + nb);
    std::merge(A.begin(), A.end(), Bv.begin(), Bv.end(), ref.begin());   // CPU reference
    int *dA, *dB, *dC;
    CK(cudaMalloc(&dA, na * sizeof(int))); CK(cudaMalloc(&dB, nb * sizeof(int)));
    CK(cudaMalloc(&dC, (na + nb) * sizeof(int)));
    CK(cudaMemcpy(dA, A.data(), na * sizeof(int), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dB, Bv.data(), nb * sizeof(int), cudaMemcpyHostToDevice));
    int total = na + nb;
    merge_rank<<<(total + 255) / 256, 256>>>(dA, na, dB, nb, dC);
    CK(cudaGetLastError());
    CK(cudaMemcpy(got.data(), dC, total * sizeof(int), cudaMemcpyDeviceToHost));
    printf("na=%d nb=%d : %s\n", na, nb, got == ref ? "OK" : "MISMATCH");
    cudaFree(dA); cudaFree(dB); cudaFree(dC);
  }
  return 0;
}
