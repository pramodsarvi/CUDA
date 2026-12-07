// 03_batched_gemm.cu -- strided-batched GEMM vs a loop of single GEMMs (attention-style shapes).
// Build: nvcc -O2 -std=c++17 03_batched_gemm.cu -o 03 -lcublas
// Run:   ./03
// STATUS: verified on GPU (RTX 4070, CUDA 13.0). Expected: for many SMALL matrices the strided-batched call is much faster
// than the loop (launch overhead + under-filled GPU); for few LARGE matrices they are about equal.
// Also shows the pointer-array variant (cublasGemmBatchedEx is the same idea with arbitrary pointers).
#include "common.h"

int main() {
  // Mimic attention scores: for B*H heads compute S = Q * K^T,  Q,K are [T x D] per head.
  const int BH = 256, T = 128, D = 64;
  // Column-major view: we want S (T x T) = Q (T x D) * K^T (D x T) using column-major buffers
  // Q_cm: T x D, ld=T ; K_cm: T x D, ld=T ; op(K)=T gives D x T.
  const long long sQ = (long long)T*D, sS = (long long)T*T;
  float *Q, *K, *S1, *S2;
  CUDA_CHECK(cudaMalloc(&Q, BH*sQ*4)); CUDA_CHECK(cudaMalloc(&K, BH*sQ*4));
  CUDA_CHECK(cudaMalloc(&S1, BH*sS*4)); CUDA_CHECK(cudaMalloc(&S2, BH*sS*4));
  std::vector<float> hq(BH*sQ); for (size_t i=0;i<hq.size();++i) hq[i] = ((i*37)%100)/100.f - 0.5f;
  CUDA_CHECK(cudaMemcpy(Q, hq.data(), hq.size()*4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(K, hq.data(), hq.size()*4, cudaMemcpyHostToDevice));

  cublasHandle_t h; CUBLAS_CHECK(cublasCreate(&h));
  const float alpha = 1.f / sqrtf((float)D), beta = 0.f;   // fold the 1/sqrt(d) scale into alpha: free fusion

  auto batched = [&] {
    cublasSgemmStridedBatched(h, CUBLAS_OP_N, CUBLAS_OP_T, T, T, D,
        &alpha, Q, T, sQ,      // A pointer, lda, strideA (elements, NOT bytes)
                K, T, sQ,      // B pointer, ldb, strideB
        &beta,  S1, T, sS,     // C pointer, ldc, strideC
        BH);                   // batchCount
  };
  auto looped = [&] {
    for (int b = 0; b < BH; ++b)
      cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_T, T, T, D, &alpha,
                  Q + b*sQ, T, K + b*sQ, T, &beta, S2 + b*sS, T);
  };
  float tb = time_ms(batched), tl = time_ms(looped);
  printf("strided-batched: %.3f ms | loop of %d GEMMs: %.3f ms | speedup %.2fx\n", tb, BH, tl, tl/tb);

  // Correctness: both must agree.
  std::vector<float> r1(BH*sS), r2(BH*sS);
  CUDA_CHECK(cudaMemcpy(r1.data(), S1, r1.size()*4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(r2.data(), S2, r2.size()*4, cudaMemcpyDeviceToHost));
  float err = 0; for (size_t i=0;i<r1.size();++i) err = fmaxf(err, fabsf(r1[i]-r2[i]));
  printf("max abs diff batched vs loop: %g\n", err);

  // Pointer-array flavour: device arrays of pointers (use when matrices are NOT evenly strided).
  std::vector<const float*> hA(BH), hB(BH); std::vector<float*> hC(BH);
  for (int b=0;b<BH;++b){ hA[b]=Q+b*sQ; hB[b]=K+b*sQ; hC[b]=S2+b*sS; }
  const float **dAp, **dBp; float **dCp;
  CUDA_CHECK(cudaMalloc(&dAp, BH*sizeof(void*))); CUDA_CHECK(cudaMalloc(&dBp, BH*sizeof(void*))); CUDA_CHECK(cudaMalloc(&dCp, BH*sizeof(void*)));
  CUDA_CHECK(cudaMemcpy(dAp, hA.data(), BH*sizeof(void*), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dBp, hB.data(), BH*sizeof(void*), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dCp, hC.data(), BH*sizeof(void*), cudaMemcpyHostToDevice));
  float tp = time_ms([&]{ cublasSgemmBatched(h, CUBLAS_OP_N, CUBLAS_OP_T, T, T, D, &alpha, dAp, T, dBp, T, &beta, dCp, T, BH); });
  printf("pointer-array batched: %.3f ms\n", tp);
  // NOTE: "grouped" GEMM (different shapes per problem) exists in newer cuBLAS (cublasGemmGroupedBatchedEx);
  // check your CUDA version's cuBLAS docs for the exact signature before using it.
  cublasDestroy(h);
  return 0;
}
