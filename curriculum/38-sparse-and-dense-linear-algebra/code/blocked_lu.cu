// blocked_lu.cu -- right-looking BLOCKED LU WITHOUT pivoting (diagonally dominant input) in double.
// Teaches the three-step loop: panel factor -> TRSM (U12, L21) -> GEMM trailing update.
// NOT COMPILED OR RUN by the author. Build: nvcc -O3 -std=c++14 -arch=sm_70 -o lu blocked_lu.cu
// Run: ./lu [n=512]   (n must be a multiple of NB=32).  Checks max|L*U - A| against 0 (CPU).
// Row-major A[i*n+j], packed result: strictly-lower = L (unit diag implied), upper = U.
// Production code (cuSOLVER getrf / MAGMA) adds partial pivoting, look-ahead, and tensor cores.
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#define CK(x) do{cudaError_t err_=(x); if(err_!=cudaSuccess){printf("CUDA %s @%d\n",cudaGetErrorString(err_),__LINE__); exit(1);}}while(0)
#define NB 32

// Step 1: factor the NBxNB diagonal block A[k:k+NB, k:k+NB] with ONE block (latency-bound, tiny).
__global__ void diag_lu(double* A, int n, int k) {
  __shared__ double S[NB][NB + 1];
  int t = threadIdx.x;                                   // 32 threads, thread t owns row t
  for (int j = 0; j < NB; j++) S[t][j] = A[(size_t)(k + t) * n + k + j];
  __syncthreads();
  for (int p = 0; p < NB; p++) {                         // unblocked elimination, pivot row p
    if (t > p) S[t][p] /= S[p][p];
    __syncthreads();
    if (t > p) for (int c = p + 1; c < NB; c++) S[t][c] -= S[t][p] * S[p][c];
    __syncthreads();
  }
  for (int j = 0; j < NB; j++) A[(size_t)(k + t) * n + k + j] = S[t][j];
}
// Step 2a: L21 = A21 * U11^-1 : each THREAD owns one row i below the block (rows are independent).
//   for j: l_ij = (a_ij - sum_{t<j} l_it * u_tj) / u_jj        (column-by-column substitution)
__global__ void trsm_L21(double* A, int n, int k) {
  int i = k + NB + blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
  double l[NB];
  for (int j = 0; j < NB; j++) {
    double s = A[(size_t)i * n + k + j];
    for (int t = 0; t < j; t++) s -= l[t] * A[(size_t)(k + t) * n + k + j];
    l[j] = s / A[(size_t)(k + j) * n + k + j];
  }
  for (int j = 0; j < NB; j++) A[(size_t)i * n + k + j] = l[j];
}
// Step 2b: U12 = L11^-1 * A12 : each THREAD owns one column c to the right (columns independent,
//   and neighbouring threads touch neighbouring c => coalesced).  u_i = a_ic - sum_{t<i} L_it u_t
__global__ void trsm_U12(double* A, int n, int k) {
  int c = k + NB + blockIdx.x * blockDim.x + threadIdx.x; if (c >= n) return;
  double u[NB];
  for (int i = 0; i < NB; i++) {
    double s = A[(size_t)(k + i) * n + c];
    for (int t = 0; t < i; t++) s -= A[(size_t)(k + i) * n + k + t] * u[t];
    u[i] = s;                                             // L11 has unit diagonal
  }
  for (int i = 0; i < NB; i++) A[(size_t)(k + i) * n + c] = u[i];
}
// Step 3: A22 -= L21 * U12, 16x16 shared-memory tiles, inner dimension = NB.  ~all the flops.
#define T 16
__global__ void gemm_update(double* A, int n, int k) {
  __shared__ double Ls[T][NB], Us[NB][T];
  int r0 = k + NB + blockIdx.y * T, c0 = k + NB + blockIdx.x * T;
  int ty = threadIdx.y, tx = threadIdx.x;
  for (int q = tx; q < NB; q += T) Ls[ty][q] = (r0 + ty < n) ? A[(size_t)(r0 + ty) * n + k + q] : 0;
  for (int q = ty; q < NB; q += T) Us[q][tx] = (c0 + tx < n) ? A[(size_t)(k + q) * n + c0 + tx] : 0;
  __syncthreads();
  if (r0 + ty < n && c0 + tx < n) {
    double s = 0; for (int q = 0; q < NB; q++) s += Ls[ty][q] * Us[q][tx];
    A[(size_t)(r0 + ty) * n + c0 + tx] -= s;
  }
}

void blocked_lu_gpu(double* dA, int n) {
  for (int k = 0; k < n; k += NB) {
    diag_lu<<<1, NB>>>(dA, n, k);
    int rem = n - k - NB; if (rem <= 0) break;
    trsm_L21<<<(rem + 63) / 64, 64>>>(dA, n, k);
    trsm_U12<<<(rem + 63) / 64, 64>>>(dA, n, k);
    dim3 blk(T, T), grd((rem + T - 1) / T, (rem + T - 1) / T);
    gemm_update<<<grd, blk>>>(dA, n, k);
  }
}
void lu_unblocked_cpu(std::vector<double>& A, int n) {      // reference: classic kij LU
  for (int p = 0; p < n; p++) for (int i = p + 1; i < n; i++) { A[(size_t)i*n+p] /= A[(size_t)p*n+p];
    for (int c = p + 1; c < n; c++) A[(size_t)i*n+c] -= A[(size_t)i*n+p] * A[(size_t)p*n+c]; }
}
int main(int argc, char** argv) {
  int n = argc > 1 ? atoi(argv[1]) : 512; if (n % NB) { printf("n must be multiple of %d\n", NB); return 1; }
  std::vector<double> A((size_t)n * n); srand(7);
  for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) A[(size_t)i*n+j] = (rand() % 1000) / 1000.0 - 0.5;
  for (int i = 0; i < n; i++) A[(size_t)i*n+i] += n;        // strict diagonal dominance => safe without pivoting
  std::vector<double> ref = A; lu_unblocked_cpu(ref, n);
  double* dA; CK(cudaMalloc(&dA, (size_t)n * n * 8)); CK(cudaMemcpy(dA, A.data(), (size_t)n*n*8, cudaMemcpyHostToDevice));
  blocked_lu_gpu(dA, n); CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
  std::vector<double> G((size_t)n * n); CK(cudaMemcpy(G.data(), dA, (size_t)n*n*8, cudaMemcpyDeviceToHost));
  double e1 = 0; for (size_t i = 0; i < G.size(); i++) e1 = fmax(e1, fabs(G[i] - ref[i]));   // vs CPU LU
  double e2 = 0;  // reconstruction: max |L*U - A| on a sample of rows (full check is O(n^3) on CPU)
  for (int i = 0; i < n; i += (n / 16 > 0 ? n / 16 : 1)) for (int j = 0; j < n; j++) {
    double s = 0; for (int t = 0; t <= (i < j ? i : j); t++) s += (t == i ? 1.0 : G[(size_t)i*n+t]) * G[(size_t)t*n+j];
    e2 = fmax(e2, fabs(s - A[(size_t)i*n+j])); }
  printf("n=%d  max|gpu-cpu LU|=%.2e  sampled max|LU-A|=%.2e  %s\n", n, e1, e2, (e1 < 1e-8 && e2 < 1e-8) ? "PASS" : "FAIL");
  printf("flops ~ (2/3) n^3 = %.3e ; GEMM share ~ 1 - 3*NB/(2n) = %.1f%% (approx)\n",
         2.0/3*n*(double)n*n, 100*(1 - 1.5*NB/n));
  return 0;
}
