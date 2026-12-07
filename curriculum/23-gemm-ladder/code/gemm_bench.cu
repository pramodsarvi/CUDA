// gemm_bench.cu -- runs every rung of the SGEMM ladder, checks vs cuBLAS, prints GFLOP/s. verified on GPU (RTX 4070, CUDA 13.0).
// Build : nvcc -O3 -std=c++17 -arch=sm_80 gemm_bench.cu -o gemm_bench -lcublas
//         (use YOUR GPU's arch: sm_75 Turing, sm_80/86 Ampere, sm_89 Ada, sm_90 Hopper. Step 7 needs >= sm_80;
//          on older GPUs compile with -DNO_STEP7 and use -arch=sm_75.)
// Run   : ./gemm_bench [size=2048]       (M=N=K=size; size must be a multiple of 128)
// Expected behaviour (reasoning, not measured): correctness error ~1e-6..1e-4 relative (different
// summation order than cuBLAS); GFLOP/s should rise monotonically-ish down the table; cuBLAS on top.
#include "common.cuh"
#include "step1_naive.cuh"
#include "step3_smem.cuh"
#include "step4_blocktile1d.cuh"
#include "step5_blocktile2d.cuh"
#include "step6_vectorized.cuh"
#ifndef NO_STEP7
#include "step7_double_buffer.cuh"
#endif
#include "step8_warptile.cuh"

int main(int argc, char** argv) {
  int S = argc > 1 ? atoi(argv[1]) : 2048;
  if (S % 128 != 0) { fprintf(stderr, "size must be a multiple of 128 (kernels have no edge handling)\n"); return 1; }
  const int M = S, N = S, K = S;
  const float alpha = 1.f, beta = 0.f;
  const double flops = 2.0 * M * N * K;          // one multiply + one add per (m,n,k)

  std::vector<float> hA((size_t)M * K), hB((size_t)K * N);
  srand(1);
  for (auto& x : hA) x = rand() / (float)RAND_MAX - 0.5f;
  for (auto& x : hB) x = rand() / (float)RAND_MAX - 0.5f;
  float *dA, *dB, *dC, *dRef;
  CUDA_CHECK(cudaMalloc(&dA, hA.size() * 4)); CUDA_CHECK(cudaMalloc(&dB, hB.size() * 4));
  CUDA_CHECK(cudaMalloc(&dC, (size_t)M * N * 4)); CUDA_CHECK(cudaMalloc(&dRef, (size_t)M * N * 4));
  CUDA_CHECK(cudaMemcpy(dA, hA.data(), hA.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dB, hB.data(), hB.size() * 4, cudaMemcpyHostToDevice));

  cublasHandle_t h; CUBLAS_CHECK(cublasCreate(&h));
  CUDA_CHECK(cudaMemset(dRef, 0, (size_t)M * N * 4));
  cublas_sgemm_rowmajor(h, M, N, K, alpha, dA, dB, beta, dRef);
  CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<float> ref((size_t)M * N), out((size_t)M * N);
  CUDA_CHECK(cudaMemcpy(ref.data(), dRef, ref.size() * 4, cudaMemcpyDeviceToHost));

  struct Row { const char* name; double ms; double err; };
  std::vector<Row> rows;
  auto run = [&](const char* name, auto&& launch) {
    CUDA_CHECK(cudaMemset(dC, 0, (size_t)M * N * 4));   // beta=0 -> C content ignored, but keep it clean
    launch(); CUDA_CHECK(cudaGetLastError()); CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(out.data(), dC, out.size() * 4, cudaMemcpyDeviceToHost));
    double err = rel_max_err(out, ref);
    double ms = time_ms(launch);
    rows.push_back({name, ms, err});
  };

  run("1 naive (uncoalesced)", [&] {
    dim3 b(32, 32), g(CEIL_DIV(M, 32), CEIL_DIV(N, 32)); sgemm_naive<<<g, b>>>(M, N, K, alpha, dA, dB, beta, dC); });
  run("2 coalesced", [&] {
    dim3 b(32, 32), g(CEIL_DIV(N, 32), CEIL_DIV(M, 32)); sgemm_coalesced<<<g, b>>>(M, N, K, alpha, dA, dB, beta, dC); });
  run("3 shared-mem tiling 32^3", [&] {
    dim3 b(32 * 32), g(CEIL_DIV(N, 32), CEIL_DIV(M, 32)); sgemm_smem<32><<<g, b>>>(M, N, K, alpha, dA, dB, beta, dC); });
  run("4 1D register block (TM=8)", [&] {
    dim3 b(512), g(CEIL_DIV(N, 64), CEIL_DIV(M, 64)); sgemm_blocktile1d<64, 64, 8, 8><<<g, b>>>(M, N, K, alpha, dA, dB, beta, dC); });
  run("5 2D register block 8x8", [&] {
    dim3 b(256), g(CEIL_DIV(N, 128), CEIL_DIV(M, 128)); sgemm_blocktile2d<128, 128, 8, 8, 8><<<g, b>>>(M, N, K, alpha, dA, dB, beta, dC); });
  run("6 vectorised float4", [&] {
    dim3 b(256), g(CEIL_DIV(N, 128), CEIL_DIV(M, 128)); sgemm_vec<128, 128, 8, 8, 8><<<g, b>>>(M, N, K, alpha, dA, dB, beta, dC); });
#ifndef NO_STEP7
  run("7 double buffer (cp.async)", [&] {
    dim3 b(256), g(CEIL_DIV(N, 128), CEIL_DIV(M, 128)); sgemm_dbuf<128, 128, 8, 8, 8><<<g, b>>>(M, N, K, alpha, dA, dB, beta, dC); });
#endif
  run("8 warp tiling (BK=16)", [&] {
    dim3 b(256), g(CEIL_DIV(N, 128), CEIL_DIV(M, 128)); sgemm_warptile<128, 128, 16, 64, 32, 8, 8><<<g, b>>>(M, N, K, alpha, dA, dB, beta, dC); });
  run("cuBLAS sgemm (reference)", [&] { cublas_sgemm_rowmajor(h, M, N, K, alpha, dA, dB, beta, dC); });

  double cub = flops / (rows.back().ms * 1e6);
  printf("size %d^3, FP32.  GFLOP/s = 2*M*N*K / time\n", S);
  printf("%-30s %10s %10s %10s %12s\n", "kernel", "ms", "GFLOP/s", "% cuBLAS", "rel.err");
  for (auto& r : rows) {
    double g = flops / (r.ms * 1e6);
    printf("%-30s %10.3f %10.1f %9.1f%% %12.2e\n", r.name, r.ms, g, 100.0 * g / cub, r.err);
  }
  cublasDestroy(h); cudaFree(dA); cudaFree(dB); cudaFree(dC); cudaFree(dRef);
  return 0;
}
