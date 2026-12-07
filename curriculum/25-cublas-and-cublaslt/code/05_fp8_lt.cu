// 05_fp8_lt.cu -- FP8 (E4M3) matmul with cuBLASLt, per-tensor scales, BF16 output.
// Build: nvcc -O2 -std=c++17 -arch=sm_90 05_fp8_lt.cu -o 05 -lcublasLt -lcublas   (sm_89 = Ada also has FP8)
// Run:   ./05
// STATUS: verified on GPU (RTX 4070, CUDA 13.0), and FP8 is the most version-sensitive part of the API. Requirements as I
// remember them: CUDA >= 11.8, GPU sm_89 (Ada) or sm_90 (Hopper)+, A must be transposed and B not
// ("TN" in column-major terms), dimensions multiples of 16. VERIFY against the cuBLASLt docs for your
// CUDA version. If cublasLtMatmulAlgoGetHeuristic returns 0 algos, one of those rules is violated.
#include "common.h"
#include <cublasLt.h>
#include <cuda_fp8.h>
#include <cuda_bf16.h>

#define LT_CHECK(x) do { cublasStatus_t s_=(x); if (s_!=CUBLAS_STATUS_SUCCESS){ \
  fprintf(stderr,"cublasLt error %d at %s:%d\n",(int)s_,__FILE__,__LINE__); exit(1);} } while(0)

// Quantise: q = fp8( x * scale_q ). We keep scale_q on the host and pass its INVERSE to cuBLASLt,
// which multiplies the FP32 accumulator by (a_scale * b_scale) so the output is back in real units.
__global__ void quant(const float* x, __nv_fp8_e4m3* q, size_t n, float s) {
  size_t i = blockIdx.x*(size_t)blockDim.x + threadIdx.x;
  if (i < n) q[i] = __nv_fp8_e4m3(x[i] * s);        // conversion saturates/rounds per CUDA fp8 header
}
__global__ void fillf(float* p, size_t n) { size_t i = blockIdx.x*(size_t)blockDim.x + threadIdx.x;
  if (i<n) p[i] = (((i*2654435761u)>>8)%1000/1000.f - 0.5f) * 2.f; }

int main() {
  const int M = 4096, N = 4096, K = 4096;           // all multiples of 16
  size_t nA = (size_t)M*K, nB = (size_t)K*N, nD = (size_t)M*N;
  float *fa, *fb; __nv_fp8_e4m3 *qa, *qb; __nv_bfloat16 *D;
  CUDA_CHECK(cudaMalloc(&fa, nA*4)); CUDA_CHECK(cudaMalloc(&fb, nB*4));
  CUDA_CHECK(cudaMalloc(&qa, nA)); CUDA_CHECK(cudaMalloc(&qb, nB)); CUDA_CHECK(cudaMalloc(&D, nD*2));
  fillf<<<(nA+255)/256,256>>>(fa, nA); fillf<<<(nB+255)/256,256>>>(fb, nB);
  // Values lie in [-1,1]; E4M3 max is 448, so scale by 224 to use the range (illustrative choice).
  const float sq = 224.f;
  quant<<<(nA+255)/256,256>>>(fa, qa, nA, sq); quant<<<(nB+255)/256,256>>>(fb, qb, nB, sq);

  // Dequant scales (device pointers, FP32): real = accumulator * a_scale * b_scale
  float h_scale = 1.f / sq, *d_as, *d_bs;
  CUDA_CHECK(cudaMalloc(&d_as, 4)); CUDA_CHECK(cudaMalloc(&d_bs, 4));
  CUDA_CHECK(cudaMemcpy(d_as, &h_scale, 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_bs, &h_scale, 4, cudaMemcpyHostToDevice));

  cublasLtHandle_t lt; LT_CHECK(cublasLtCreate(&lt));
  cublasLtMatmulDesc_t op; LT_CHECK(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
  cublasOperation_t T = CUBLAS_OP_T, Nn = CUBLAS_OP_N;
  LT_CHECK(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &T, sizeof(T)));
  LT_CHECK(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &Nn, sizeof(Nn)));
  LT_CHECK(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_as, sizeof(d_as)));
  LT_CHECK(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_bs, sizeof(d_bs)));
  // Optional speed/accuracy trade (Hopper): reduced-precision accumulation. Attribute name per docs:
  // int8_t fast = 1; cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast, sizeof(fast));

  // A is stored K x M (col-major, ld=K) because we apply op=T to get an M x K operand.
  cublasLtMatrixLayout_t La, Lb, Lc;
  LT_CHECK(cublasLtMatrixLayoutCreate(&La, CUDA_R_8F_E4M3, K, M, K));
  LT_CHECK(cublasLtMatrixLayoutCreate(&Lb, CUDA_R_8F_E4M3, K, N, K));
  LT_CHECK(cublasLtMatrixLayoutCreate(&Lc, CUDA_R_16BF, M, N, M));   // C and D both BF16 here

  size_t wsBytes = 32ull << 20; void* ws; CUDA_CHECK(cudaMalloc(&ws, wsBytes));
  cublasLtMatmulPreference_t pref; LT_CHECK(cublasLtMatmulPreferenceCreate(&pref));
  LT_CHECK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsBytes, sizeof(wsBytes)));
  cublasLtMatmulHeuristicResult_t r; int found = 0;
  LT_CHECK(cublasLtMatmulAlgoGetHeuristic(lt, op, La, Lb, Lc, Lc, pref, 1, &r, &found));
  if (!found) { fprintf(stderr, "No FP8 algo: check GPU arch (sm_89/sm_90), TN layout, dims %% 16, CUDA version.\n"); return 1; }

  const float alpha = 1.f, beta = 0.f;
  float ms = time_ms([&]{ cublasLtMatmul(lt, op, &alpha, qa, La, qb, Lb, &beta, D, Lc, D, Lc, &r.algo, ws, wsBytes, 0); });
  printf("FP8 E4M3 GEMM %d^3: %.3f ms, %.1f TFLOP/s\n", M, ms, tflops(M,N,K,ms));
  printf("Compare with 02_gemmex_precisions BF16 on the same GPU: FP8 should be up to ~2x faster at best.\n");

  // Accuracy check on a few entries vs FP32 inputs (shows quantisation error, expect a few %).
  std::vector<float> ha(nA), hb(nB); std::vector<__nv_bfloat16> hd(nD);
  CUDA_CHECK(cudaMemcpy(ha.data(), fa, nA*4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(hb.data(), fb, nB*4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(hd.data(), D, nD*2, cudaMemcpyDeviceToHost));
  for (int t = 0; t < 4; ++t) { int i = (t*511)%M, j = (t*1237)%N; double acc = 0;
    // A buffer is K x M col-major: element (k,i) at k + i*K, same layout as B (k,j) at k + j*K.
    for (int k = 0; k < K; ++k) acc += (double)ha[k + (size_t)i*K] * hb[k + (size_t)j*K];
    printf("D[%d,%d]: fp8 path %.4f vs fp32 ref %.4f\n", i, j, __bfloat162float(hd[i + (size_t)j*M]), acc); }
  return 0;
}
