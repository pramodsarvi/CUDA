// cusparse_spmv.cu  --  sparse matrix * dense vector (y = alpha*A*x + beta*y) with the cuSPARSE generic API.
// Verified on GPU (RTX 4070, CUDA 13.0; see results/). Generic-API names (cusparseSpMV, CUSPARSE_SPMV_ALG_DEFAULT)
// are for CUDA 11.2+ ; on older toolkits the algorithm enum had a different name -- check your docs.
//
// Build:  nvcc -O2 cusparse_spmv.cu -o cusparse_spmv -lcusparse
// Run:    ./cusparse_spmv
//
// Matrix A (4x4), CSR:           x = [1,2,3,4]
//   [1 0 2 0]
//   [0 3 0 0]                    Expected y = [7, 6, 32, 34]
//   [0 0 4 5]                    row0: 1*1+2*3 = 7 ; row1: 3*2 = 6 ; row2: 4*3+5*4 = 32 ; row3: 6*1 + 7*4 = 34
//   [6 0 0 7]

#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <cusparse.h>

#define CK(x) do { cudaError_t err_ = (x); if (err_ != cudaSuccess) { printf("CUDA %s line %d\n", cudaGetErrorString(err_), __LINE__); exit(1);} } while (0)
#define CS(x) do { cusparseStatus_t s = (x); if (s != CUSPARSE_STATUS_SUCCESS) { printf("cuSPARSE %d line %d\n", (int)s, __LINE__); exit(1);} } while (0)

int main() {
  const int rows = 4, cols = 4, nnz = 7;
  // CSR = row_ptr (rows+1), col_idx (nnz), values (nnz)
  int   h_rowptr[] = {0, 2, 3, 5, 7};
  int   h_col[]    = {0, 2, 1, 2, 3, 0, 3};
  float h_val[]    = {1, 2, 3, 4, 5, 6, 7};
  float h_x[]      = {1, 2, 3, 4};
  float h_y[4]     = {0, 0, 0, 0};
  float alpha = 1.0f, beta = 0.0f;

  int *d_rowptr, *d_col; float *d_val, *d_x, *d_y;
  CK(cudaMalloc(&d_rowptr, sizeof(h_rowptr))); CK(cudaMalloc(&d_col, sizeof(h_col)));
  CK(cudaMalloc(&d_val, sizeof(h_val)));       CK(cudaMalloc(&d_x, sizeof(h_x)));
  CK(cudaMalloc(&d_y, sizeof(h_y)));
  CK(cudaMemcpy(d_rowptr, h_rowptr, sizeof(h_rowptr), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d_col, h_col, sizeof(h_col), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d_val, h_val, sizeof(h_val), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d_x, h_x, sizeof(h_x), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d_y, h_y, sizeof(h_y), cudaMemcpyHostToDevice));

  cusparseHandle_t handle; CS(cusparseCreate(&handle));
  cusparseSpMatDescr_t A; cusparseDnVecDescr_t X, Y;
  CS(cusparseCreateCsr(&A, rows, cols, nnz, d_rowptr, d_col, d_val,
                       CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F));
  CS(cusparseCreateDnVec(&X, cols, d_x, CUDA_R_32F));
  CS(cusparseCreateDnVec(&Y, rows, d_y, CUDA_R_32F));

  size_t buf_bytes = 0; void *d_buf = nullptr;
  CS(cusparseSpMV_bufferSize(handle, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, A, X, &beta, Y,
                             CUDA_R_32F, CUSPARSE_SPMV_ALG_DEFAULT, &buf_bytes));
  CK(cudaMalloc(&d_buf, buf_bytes ? buf_bytes : 1));
  CS(cusparseSpMV(handle, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, A, X, &beta, Y,
                  CUDA_R_32F, CUSPARSE_SPMV_ALG_DEFAULT, d_buf));

  CK(cudaMemcpy(h_y, d_y, sizeof(h_y), cudaMemcpyDeviceToHost));
  printf("y = [%g %g %g %g]  (expected [7 6 32 34])\n", h_y[0], h_y[1], h_y[2], h_y[3]);

  cusparseDestroySpMat(A); cusparseDestroyDnVec(X); cusparseDestroyDnVec(Y); cusparseDestroy(handle);
  cudaFree(d_buf); cudaFree(d_rowptr); cudaFree(d_col); cudaFree(d_val); cudaFree(d_x); cudaFree(d_y);
  return 0;
}
