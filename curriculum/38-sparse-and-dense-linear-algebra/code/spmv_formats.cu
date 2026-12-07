// spmv_formats.cu -- SpMV y = A*x in CSR-scalar, CSR-vector, ELL, COO, HYB, with CPU reference.
// NOT COMPILED OR RUN by the author (no nvcc available when written). Read errors as bugs to fix.
// Build:  nvcc -O3 -arch=sm_70 -o spmv spmv_formats.cu     (double atomicAdd needs sm_60+)
// Run:    ./spmv [rows=100000] [avg_nnz_per_row=8]
// Prints max |gpu - cpu| per format and an effective-bandwidth number from cudaEvent timing.
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>
#define CK(x) do{cudaError_t err_=(x); if(err_!=cudaSuccess){printf("CUDA %s @%d\n",cudaGetErrorString(err_),__LINE__); exit(1);}}while(0)

// ------------------------------------------------------------ host formats
struct CSR { int n; std::vector<int> ptr, col; std::vector<double> val; };

// Random matrix with SKEWED row lengths (a few long rows) -- this is what makes formats differ.
CSR make_matrix(int n, int avg) {
  CSR A; A.n = n; A.ptr.assign(n + 1, 0); srand(42);
  for (int i = 0; i < n; i++) {
    int len = 1 + rand() % (2 * avg - 1);           // 1 .. 2*avg-1
    if (i % 1000 == 0) len = std::min(n, 50 * avg); // rare very long rows
    std::vector<int> cols;
    for (int k = 0; k < len; k++) cols.push_back(rand() % n);
    std::sort(cols.begin(), cols.end()); cols.erase(std::unique(cols.begin(), cols.end()), cols.end());
    for (int c : cols) { A.col.push_back(c); A.val.push_back((rand() % 2000) / 1000.0 - 1.0); }
    A.ptr[i + 1] = (int)A.col.size();
  }
  return A;
}
void cpu_spmv(const CSR& A, const double* x, double* y) {
  for (int i = 0; i < A.n; i++) { double s = 0; for (int k = A.ptr[i]; k < A.ptr[i+1]; k++) s += A.val[k] * x[A.col[k]]; y[i] = s; }
}

// ------------------------------------------------------------ kernels
// (1) CSR scalar: one thread per row. Simple, but threads of a warp walk DIFFERENT rows:
//     col/val reads are strided (uncoalesced) and the warp runs as long as its longest row.
__global__ void csr_scalar(int n, const int* ptr, const int* col, const double* val, const double* x, double* y) {
  int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r < n) { double s = 0; for (int k = ptr[r]; k < ptr[r+1]; k++) s += val[k] * x[col[k]]; y[r] = s; }
}
// (2) CSR vector: one WARP per row. Lanes read consecutive nnz (coalesced), then warp-shuffle reduce.
__global__ void csr_vector(int n, const int* ptr, const int* col, const double* val, const double* x, double* y) {
  int gtid = blockIdx.x * blockDim.x + threadIdx.x, r = gtid >> 5, lane = gtid & 31;
  if (r >= n) return;                              // whole warp exits together
  double s = 0;
  for (int k = ptr[r] + lane; k < ptr[r+1]; k += 32) s += val[k] * x[col[k]];
  for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
  if (lane == 0) y[r] = s;
}
// (3) ELL: K slots per row, stored COLUMN-major: slot j of row r at [j*n + r]. Padding col = -1.
//     Thread-per-row now coalesces because neighbouring rows are neighbours in memory.
__global__ void ell_k(int n, int K, const int* col, const double* val, const double* x, double* y) {
  int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r < n) { double s = 0;
    for (int j = 0; j < K; j++) { int c = col[j * n + r]; if (c >= 0) s += val[j * n + r] * x[c]; }
    y[r] += s; }                                   // += so HYB can add the COO part afterwards
}
// (4) COO: one thread per nonzero, atomicAdd into y. Load-balanced by construction, but atomics
//     serialise on long rows. (Production code uses a segmented reduction instead.)
__global__ void coo_k(int nnz, const int* row, const int* col, const double* val, const double* x, double* y) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k < nnz) atomicAdd(&y[row[k]], val[k] * x[col[k]]);
}

// ------------------------------------------------------------ main
template <class T> T* to_dev(const std::vector<T>& v) {
  T* d; CK(cudaMalloc(&d, std::max<size_t>(1, v.size()) * sizeof(T)));
  if (!v.empty()) CK(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return d; }

int main(int argc, char** argv) {
  int n = argc > 1 ? atoi(argv[1]) : 100000, avg = argc > 2 ? atoi(argv[2]) : 8;
  CSR A = make_matrix(n, avg); int nnz = (int)A.col.size();
  std::vector<double> x(n), yref(n); for (int i = 0; i < n; i++) x[i] = 1.0 + (i % 7) * 0.25;
  cpu_spmv(A, x.data(), yref.data());

  // Build ELL(K = full max) and HYB(K = Kh) on host. Kh heuristic: ~ average row length.
  std::vector<int> len(n); int maxlen = 0; for (int i = 0; i < n; i++) { len[i] = A.ptr[i+1]-A.ptr[i]; maxlen = std::max(maxlen, len[i]); }
  auto build_ell = [&](int K, std::vector<int>& ec, std::vector<double>& ev, std::vector<int>& cr, std::vector<int>& cc, std::vector<double>& cv) {
    ec.assign((size_t)K * n, -1); ev.assign((size_t)K * n, 0.0);
    for (int i = 0; i < n; i++) for (int k = A.ptr[i]; k < A.ptr[i+1]; k++) {
      int j = k - A.ptr[i];
      if (j < K) { ec[(size_t)j*n+i] = A.col[k]; ev[(size_t)j*n+i] = A.val[k]; }
      else { cr.push_back(i); cc.push_back(A.col[k]); cv.push_back(A.val[k]); } } };
  std::vector<int> ec, cr, cc, ec2, cr2, cc2; std::vector<double> ev, cv, ev2, cv2;
  int Kh = avg;
  build_ell(maxlen, ec, ev, cr, cc, cv);   // pure ELL (cr empty)
  build_ell(Kh, ec2, ev2, cr2, cc2, cv2);  // HYB
  printf("n=%d nnz=%d maxlen=%d | ELL stores %zu slots (efficiency %.1f%%) | HYB: ELL K=%d + COO %zu entries\n",
         n, nnz, maxlen, (size_t)maxlen * n, 100.0 * nnz / ((double)maxlen * n), Kh, cc2.size());

  int *dptr = to_dev(A.ptr), *dcol = to_dev(A.col); double *dval = to_dev(A.val), *dx = to_dev(x);
  int *dec = to_dev(ec), *dec2 = to_dev(ec2), *dcr2 = to_dev(cr2), *dcc2 = to_dev(cc2);
  double *dev = to_dev(ev), *dev2 = to_dev(ev2), *dcv2 = to_dev(cv2), *dy; CK(cudaMalloc(&dy, n * sizeof(double)));
  std::vector<double> y(n);
  cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
  // Minimum DRAM traffic for CSR (ideal x reuse): nnz*(8+4) + (n+1)*4 + n*8 (y) + n*8 (x)
  double bytes = (double)nnz * 12 + (n + 1) * 4.0 + 16.0 * n;

  auto run = [&](const char* name, auto launch) {
    launch(); CK(cudaDeviceSynchronize());               // warm-up + correctness run
    CK(cudaMemcpy(y.data(), dy, n * sizeof(double), cudaMemcpyDeviceToHost));
    double err = 0; for (int i = 0; i < n; i++) err = std::max(err, fabs(y[i] - yref[i]));
    cudaEventRecord(t0); for (int r = 0; r < 20; r++) launch(); cudaEventRecord(t1); cudaEventSynchronize(t1);
    float ms; cudaEventElapsedTime(&ms, t0, t1); ms /= 20;
    printf("%-12s max|err|=%.2e  %.3f ms  ~%.1f GB/s (CSR-byte model; ELL moves more)  %s\n", name, err, ms, bytes / ms / 1e6, err < 1e-8 ? "PASS" : "FAIL"); };

  int B = 256;
  run("csr_scalar", [&]{ csr_scalar<<<(n + B - 1) / B, B>>>(n, dptr, dcol, dval, dx, dy); });
  run("csr_vector", [&]{ csr_vector<<<(int)(((long long)n * 32 + B - 1) / B), B>>>(n, dptr, dcol, dval, dx, dy); });
  run("ell",        [&]{ cudaMemset(dy, 0, n * 8); ell_k<<<(n + B - 1) / B, B>>>(n, maxlen, dec, dev, dx, dy); });
  run("coo(all)",   [&]{ // COO of whole matrix: expand CSR rows on host once
        static int *drow = nullptr; if (!drow) { std::vector<int> r; for (int i = 0; i < n; i++) for (int k = A.ptr[i]; k < A.ptr[i+1]; k++) r.push_back(i); drow = to_dev(r); }
        cudaMemset(dy, 0, n * 8); coo_k<<<(nnz + B - 1) / B, B>>>(nnz, drow, dcol, dval, dx, dy); });
  run("hyb",        [&]{ cudaMemset(dy, 0, n * 8); ell_k<<<(n + B - 1) / B, B>>>(n, Kh, dec2, dev2, dx, dy);
                         int m = (int)cc2.size(); if (m) coo_k<<<(m + B - 1) / B, B>>>(m, dcr2, dcc2, dcv2, dx, dy); });
  printf("Try avg=8 vs a matrix with one dense row (edit make_matrix) to see ELL/CSR-scalar collapse.\n");
  return 0;
}
