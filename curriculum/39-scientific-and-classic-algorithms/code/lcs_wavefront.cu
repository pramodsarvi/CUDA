// lcs_wavefront.cu -- LCS length and Levenshtein edit distance via ANTI-DIAGONAL wavefront on the GPU.
// Build: nvcc -O2 -std=c++14 -o lcs_wavefront lcs_wavefront.cu
// Run:   ./lcs_wavefront
// NOTE: written without access to nvcc; not compiled by the author. Fix typos if your compiler complains.
//
// DP tables (1-indexed strings a[1..n], b[1..m]):
//   LCS : L[i][j] = a[i]==b[j] ? L[i-1][j-1]+1 : max(L[i-1][j], L[i][j-1]);   L[i][0]=L[0][j]=0
//   EDIT: E[i][j] = min(E[i-1][j]+1, E[i][j-1]+1, E[i-1][j-1] + (a[i]!=b[j])); E[i][0]=i, E[0][j]=j
// Cell (i,j) depends on diagonals d-1 and d-2 (d=i+j), so all cells of one diagonal are independent.
// We keep only THREE diagonal buffers, each indexed by row i.
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <string>
#include <algorithm>
#include <cuda_runtime.h>

#define CUDA_CHECK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1);} } while (0)

// Value of table cell (i,j) given the buffer holding its diagonal (buffer indexed by row i).
// Boundary cells (row 0 / column 0) are computed, not stored.
__device__ __forceinline__ int cell(const int* buf, int i, int j, int mode) {
  if (i == 0) return mode ? j : 0;
  if (j == 0) return mode ? i : 0;
  return buf[i];
}

// mode 0 = LCS, mode 1 = edit distance. One thread per cell of diagonal d.
__global__ void diag_kernel(const char* a, const char* b, int n, int m, int d,
                            const int* prev1, const int* prev2, int* cur, int mode) {
  int ilo = max(1, d - m), ihi = min(n, d - 1);        // valid rows on this diagonal (j = d - i in [1,m])
  int i = ilo + blockIdx.x * blockDim.x + threadIdx.x;
  if (i > ihi) return;
  int j = d - i;
  int up   = cell(prev1, i - 1, j, mode);               // (i-1, j)   on diagonal d-1
  int left = cell(prev1, i, j - 1, mode);               // (i, j-1)   on diagonal d-1
  int dg   = cell(prev2, i - 1, j - 1, mode);           // (i-1, j-1) on diagonal d-2
  bool eq = (a[i - 1] == b[j - 1]);                     // 0-indexed char arrays
  int v;
  if (mode == 0) v = eq ? dg + 1 : max(up, left);
  else           v = min(min(up + 1, left + 1), dg + (eq ? 0 : 1));
  cur[i] = v;
}

static int gpu_dp(const std::string& A, const std::string& Bs, int mode) {
  int n = (int)A.size(), m = (int)Bs.size();
  char *da, *db; int *buf[3];
  CUDA_CHECK(cudaMalloc(&da, n)); CUDA_CHECK(cudaMalloc(&db, m));
  CUDA_CHECK(cudaMemcpy(da, A.data(), n, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(db, Bs.data(), m, cudaMemcpyHostToDevice));
  for (int k = 0; k < 3; ++k) { CUDA_CHECK(cudaMalloc(&buf[k], (n + 1) * sizeof(int))); CUDA_CHECK(cudaMemset(buf[k], 0, (n + 1) * sizeof(int))); }
  int *p2 = buf[0], *p1 = buf[1], *cur = buf[2];
  const int bs = 256;
  for (int d = 2; d <= n + m; ++d) {                    // d=i+j; d=2 is cell (1,1)
    int cells = std::min(n, d - 1) - std::max(1, d - m) + 1;
    diag_kernel<<<(cells + bs - 1) / bs, bs>>>(da, db, n, m, d, p1, p2, cur, mode);
    int* t = p2; p2 = p1; p1 = cur; cur = t;            // rotate: (d-2, d-1, d) <- (d-1, d, old d-2)
  }
  CUDA_CHECK(cudaGetLastError());
  int ans;
  CUDA_CHECK(cudaMemcpy(&ans, p1 + n, sizeof(int), cudaMemcpyDeviceToHost));   // last diagonal d=n+m holds cell (n,m) at index n
  cudaFree(da); cudaFree(db); for (int k = 0; k < 3; ++k) cudaFree(buf[k]);
  return ans;
}

static int cpu_dp(const std::string& A, const std::string& B, int mode) {
  int n = (int)A.size(), m = (int)B.size();
  std::vector<std::vector<int>> T(n + 1, std::vector<int>(m + 1, 0));
  for (int i = 0; i <= n; ++i) for (int j = 0; j <= m; ++j) {
    if (i == 0) { T[i][j] = mode ? j : 0; continue; }
    if (j == 0) { T[i][j] = mode ? i : 0; continue; }
    bool eq = A[i - 1] == B[j - 1];
    T[i][j] = mode == 0 ? (eq ? T[i-1][j-1] + 1 : std::max(T[i-1][j], T[i][j-1]))
                        : std::min(std::min(T[i-1][j] + 1, T[i][j-1] + 1), T[i-1][j-1] + (eq ? 0 : 1));
  }
  return T[n][m];
}

int main() {
  // Hand-traced example from the README: ABCB vs BDCB -> LCS = 3 ("BCB").
  printf("tiny  LCS(ABCB,BDCB)  gpu=%d cpu=%d expected=3\n", gpu_dp("ABCB", "BDCB", 0), cpu_dp("ABCB", "BDCB", 0));
  printf("tiny  EDIT(kitten,sitting) gpu=%d cpu=%d expected=3\n", gpu_dp("kitten", "sitting", 1), cpu_dp("kitten", "sitting", 1));

  srand(3);
  std::string A(2000, 'A'), B(2500, 'A');
  for (auto& c : A) c = "ACGT"[rand() % 4];
  for (auto& c : B) c = "ACGT"[rand() % 4];
  for (int mode = 0; mode < 2; ++mode) {
    int g = gpu_dp(A, B, mode), c = cpu_dp(A, B, mode);
    printf("%-5s n=%zu m=%zu gpu=%d cpu=%d -> %s\n", mode ? "EDIT" : "LCS", A.size(), B.size(), g, c, g == c ? "PASS" : "FAIL");
  }
  return 0;
}
