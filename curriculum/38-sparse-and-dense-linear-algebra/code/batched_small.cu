// batched_small.cu -- solve MANY tiny dense systems A_b x_b = rhs_b (N x N, N=4..8) at once.
// Design: one THREAD per matrix, matrix lives in REGISTERS, data stored INTERLEAVED so loads coalesce.
// NOT COMPILED OR RUN by the author. Build: nvcc -O3 -std=c++14 -arch=sm_70 -o batched batched_small.cu
// Run: ./batched [batch=100000]     Checks residual and compares with a CPU solve (same algorithm).
// Elimination has NO pivoting: inputs are made diagonally dominant. For general matrices add partial
// pivoting (row swaps in registers need compile-time indexing => unrolled loops with a select).
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#define CK(x) do{cudaError_t err_=(x); if(err_!=cudaSuccess){printf("CUDA %s @%d\n",cudaGetErrorString(err_),__LINE__); exit(1);}}while(0)
#define N 6

// Interleaved layout: element (i,j) of matrix b is at  Aint[(i*N + j) * batch + b].
// For a warp, lanes b..b+31 read 32 consecutive doubles for the same (i,j) => perfectly coalesced.
// (A "one matrix after another" layout would make lane b read address b*N*N*8 -> stride 288 B: ~1 useful
//  double per 32-byte sector, i.e. up to ~4x wasted bandwidth.)
__global__ void solve_batched(int batch, const double* Aint, const double* rint, double* xint) {
  int b = blockIdx.x * blockDim.x + threadIdx.x; if (b >= batch) return;
  double a[N][N], r[N];
  #pragma unroll
  for (int i = 0; i < N; i++) {
    #pragma unroll
    for (int j = 0; j < N; j++) a[i][j] = Aint[(size_t)(i * N + j) * batch + b];
    r[i] = rint[(size_t)i * batch + b];
  }
  // Gauss elimination (all indices compile-time after unrolling => stays in registers)
  #pragma unroll
  for (int p = 0; p < N; p++) {
    double inv = 1.0 / a[p][p];
    #pragma unroll
    for (int i = p + 1; i < N; i++) {
      double f = a[i][p] * inv;
      #pragma unroll
      for (int j = p + 1; j < N; j++) a[i][j] -= f * a[p][j];
      r[i] -= f * r[p];
    }
  }
  #pragma unroll
  for (int i = N - 1; i >= 0; i--) {                     // back substitution
    double s = r[i];
    #pragma unroll
    for (int j = i + 1; j < N; j++) s -= a[i][j] * r[j];  // r[j] already holds x_j for j>i
    r[i] = s / a[i][i];
  }
  #pragma unroll
  for (int i = 0; i < N; i++) xint[(size_t)i * batch + b] = r[i];
}

void solve_cpu(const double* A, const double* rhs, double* x) {   // same algorithm, one matrix
  double a[N][N], r[N]; for (int i = 0; i < N; i++) { r[i] = rhs[i]; for (int j = 0; j < N; j++) a[i][j] = A[i*N+j]; }
  for (int p = 0; p < N; p++) for (int i = p + 1; i < N; i++) { double f = a[i][p] / a[p][p];
    for (int j = p + 1; j < N; j++) a[i][j] -= f * a[p][j]; r[i] -= f * r[p]; }
  for (int i = N - 1; i >= 0; i--) { double s = r[i]; for (int j = i + 1; j < N; j++) s -= a[i][j] * r[j]; r[i] = s / a[i][i]; }
  for (int i = 0; i < N; i++) x[i] = r[i];
}
int main(int argc, char** argv) {
  int batch = argc > 1 ? atoi(argv[1]) : 100000; srand(5);
  std::vector<double> A((size_t)batch * N * N), rhs((size_t)batch * N);   // "natural" layout: matrix after matrix
  for (int b = 0; b < batch; b++) { for (int i = 0; i < N; i++) { for (int j = 0; j < N; j++) A[(size_t)b*N*N+i*N+j] = (rand()%1000)/1000.0 - 0.5;
      A[(size_t)b*N*N+i*N+i] += N; rhs[(size_t)b*N+i] = (rand()%1000)/1000.0; } }
  std::vector<double> Ai(A.size()), ri(rhs.size());                       // convert to interleaved layout
  for (int b = 0; b < batch; b++) { for (int e = 0; e < N*N; e++) Ai[(size_t)e*batch+b] = A[(size_t)b*N*N+e];
    for (int e = 0; e < N; e++) ri[(size_t)e*batch+b] = rhs[(size_t)b*N+e]; }
  double *dA, *dr, *dx; CK(cudaMalloc(&dA, Ai.size()*8)); CK(cudaMalloc(&dr, ri.size()*8)); CK(cudaMalloc(&dx, ri.size()*8));
  CK(cudaMemcpy(dA, Ai.data(), Ai.size()*8, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dr, ri.data(), ri.size()*8, cudaMemcpyHostToDevice));
  solve_batched<<<(batch + 127) / 128, 128>>>(batch, dA, dr, dx); CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
  std::vector<double> xi(ri.size()); CK(cudaMemcpy(xi.data(), dx, xi.size()*8, cudaMemcpyDeviceToHost));
  double errcpu = 0, res = 0;
  for (int b = 0; b < batch; b++) { double xc[N], xg[N]; solve_cpu(&A[(size_t)b*N*N], &rhs[(size_t)b*N], xc);
    for (int i = 0; i < N; i++) { xg[i] = xi[(size_t)i*batch+b]; errcpu = fmax(errcpu, fabs(xg[i]-xc[i])); }
    for (int i = 0; i < N; i++) { double s = 0; for (int j = 0; j < N; j++) s += A[(size_t)b*N*N+i*N+j]*xg[j]; res = fmax(res, fabs(s - rhs[(size_t)b*N+i])); } }
  printf("batch=%d N=%d  max|gpu-cpu|=%.2e  max residual=%.2e  %s\n", batch, N, errcpu, res, (errcpu < 1e-10 && res < 1e-10) ? "PASS" : "FAIL");
  printf("Traffic: (N^2+2N)*8 B per system = %d B; flops ~ (2/3)N^3 = %.0f -> memory-bound, intensity ~ %.2f flop/B\n",
         (N*N+2*N)*8, 2.0/3*N*N*N, (2.0/3*N*N*N)/((N*N+2*N)*8));
  return 0;
}
