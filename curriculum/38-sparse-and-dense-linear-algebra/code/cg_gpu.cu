// cg_gpu.cu -- Conjugate Gradient for the 2-D Poisson matrix (5-point stencil, SPD) on the GPU,
// using CSR-vector SpMV + dot + axpy kernels, with a CPU CG as reference.
// NOT COMPILED OR RUN by the author. Build: nvcc -O3 -arch=sm_70 -o cg cg_gpu.cu   Run: ./cg [m=128]
// Grid is m x m, unknowns n=m*m, b = all ones. Checks: both converge and agree, and ||b-Ax||/||b||.
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>
#define CK(x) do{cudaError_t err_=(x); if(err_!=cudaSuccess){printf("CUDA %s @%d\n",cudaGetErrorString(err_),__LINE__); exit(1);}}while(0)

__global__ void spmv(int n, const int* ptr, const int* col, const double* val, const double* x, double* y) {
  int gtid = blockIdx.x * blockDim.x + threadIdx.x, r = gtid >> 5, lane = gtid & 31; if (r >= n) return;
  double s = 0; for (int k = ptr[r] + lane; k < ptr[r+1]; k += 32) s += val[k] * x[col[k]];
  for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
  if (lane == 0) y[r] = s;
}
// dot: grid-stride partial sums -> block tree reduction -> one atomicAdd per block into *out.
// (Atomic order is non-deterministic => tiny run-to-run rounding differences. See README pitfalls.)
__global__ void dot(int n, const double* a, const double* b, double* out) {
  __shared__ double sh[256]; double s = 0;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) s += a[i] * b[i];
  sh[threadIdx.x] = s; __syncthreads();
  for (int o = 128; o > 0; o >>= 1) { if (threadIdx.x < o) sh[threadIdx.x] += sh[threadIdx.x + o]; __syncthreads(); }
  if (threadIdx.x == 0) atomicAdd(out, sh[0]);
}
__global__ void axpy(int n, double a, const double* x, double* y) {   // y += a*x
  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) y[i] += a * x[i]; }
__global__ void xpay(int n, double a, const double* x, double* y) {   // y = x + a*y   (p = r + beta p)
  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) y[i] = x[i] + a * y[i]; }

struct CSR { int n; std::vector<int> ptr, col; std::vector<double> val; };
CSR poisson2d(int m) {
  CSR A; A.n = m * m; A.ptr.push_back(0);
  for (int i = 0; i < m; i++) for (int j = 0; j < m; j++) {
    auto add = [&](int ii, int jj, double v) { if (ii >= 0 && ii < m && jj >= 0 && jj < m) { A.col.push_back(ii * m + jj); A.val.push_back(v); } };
    add(i-1, j, -1); add(i, j-1, -1); add(i, j, 4); add(i, j+1, -1); add(i+1, j, -1);   // cols ascending
    A.ptr.push_back((int)A.col.size()); }
  return A;
}
void cpu_spmv(const CSR& A, const std::vector<double>& x, std::vector<double>& y) {
  for (int i = 0; i < A.n; i++) { double s = 0; for (int k = A.ptr[i]; k < A.ptr[i+1]; k++) s += A.val[k] * x[A.col[k]]; y[i] = s; } }
int cpu_cg(const CSR& A, const std::vector<double>& b, std::vector<double>& x, double tol, int maxit) {
  int n = A.n; x.assign(n, 0); std::vector<double> r = b, p = b, Ap(n); double rr = 0; for (double v : r) rr += v * v;
  double bn = sqrt(rr);
  for (int it = 1; it <= maxit; it++) {
    cpu_spmv(A, p, Ap); double pAp = 0; for (int i = 0; i < n; i++) pAp += p[i] * Ap[i];
    double a = rr / pAp; for (int i = 0; i < n; i++) { x[i] += a * p[i]; r[i] -= a * Ap[i]; }
    double rn = 0; for (double v : r) rn += v * v;
    if (sqrt(rn) < tol * bn) return it;
    double beta = rn / rr; for (int i = 0; i < n; i++) p[i] = r[i] + beta * p[i]; rr = rn; }
  return maxit;
}

int main(int argc, char** argv) {
  int m = argc > 1 ? atoi(argv[1]) : 128; CSR A = poisson2d(m); int n = A.n; double tol = 1e-8; int maxit = 5 * m;
  std::vector<double> b(n, 1.0), xc; int itc = cpu_cg(A, b, xc, tol, maxit);

  int *dptr, *dcol; double *dval, *dx, *dr, *dp, *dAp, *ds;
  CK(cudaMalloc(&dptr, (n+1)*4)); CK(cudaMalloc(&dcol, A.col.size()*4)); CK(cudaMalloc(&dval, A.val.size()*8));
  CK(cudaMalloc(&dx, n*8)); CK(cudaMalloc(&dr, n*8)); CK(cudaMalloc(&dp, n*8)); CK(cudaMalloc(&dAp, n*8)); CK(cudaMalloc(&ds, 8));
  CK(cudaMemcpy(dptr, A.ptr.data(), (n+1)*4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dcol, A.col.data(), A.col.size()*4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dval, A.val.data(), A.val.size()*8, cudaMemcpyHostToDevice));
  CK(cudaMemset(dx, 0, n*8)); CK(cudaMemcpy(dr, b.data(), n*8, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dp, b.data(), n*8, cudaMemcpyHostToDevice));
  const int B = 256, G = (n + B - 1) / B, GS = (int)(((long long)n * 32 + B - 1) / B), GD = std::min(G, 1024);
  auto ddot = [&](const double* a, const double* c) { double h = 0; CK(cudaMemset(ds, 0, 8));
    dot<<<GD, B>>>(n, a, c, ds); CK(cudaMemcpy(&h, ds, 8, cudaMemcpyDeviceToHost)); return h; }; // D2H copy = sync point!
  double rr = ddot(dr, dr), bn = sqrt(rr); int it;
  for (it = 1; it <= maxit; it++) {
    spmv<<<GS, B>>>(n, dptr, dcol, dval, dp, dAp);
    double alpha = rr / ddot(dp, dAp);
    axpy<<<G, B>>>(n,  alpha, dp,  dx);
    axpy<<<G, B>>>(n, -alpha, dAp, dr);
    double rn = ddot(dr, dr);
    if (sqrt(rn) < tol * bn) break;
    xpay<<<G, B>>>(n, rn / rr, dr, dp); rr = rn;
  }
  if (it > maxit) it = maxit;                      // loop ran out: report maxit like the CPU version
  std::vector<double> xg(n); CK(cudaMemcpy(xg.data(), dx, n*8, cudaMemcpyDeviceToHost));
  std::vector<double> Ax(n); cpu_spmv(A, xg, Ax); double res = 0, diff = 0;
  for (int i = 0; i < n; i++) { res += (b[i]-Ax[i])*(b[i]-Ax[i]); diff = fmax(diff, fabs(xg[i]-xc[i])); }
  printf("n=%d  CPU iters=%d  GPU iters=%d  true rel.residual=%.2e  max|x_gpu-x_cpu|=%.2e  %s\n",
         n, itc, it, sqrt(res) / bn, diff, (sqrt(res)/bn < 1e-7 && diff < 1e-6) ? "PASS" : "FAIL");
  printf("Note: iterations grow ~ O(m) = O(sqrt(cond)); each iteration = 1 SpMV + 2 dots + 3 vector updates.\n");
  return 0;
}
