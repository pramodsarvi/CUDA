// wmma_gemm.cu -- naive-but-correct tensor-core GEMM: C(MxN,f32) = A(MxK,f16) * B(KxN,f16).
// One warp = one 16x16 output tile, looping over K in steps of 16. NO shared memory, NO pipelining:
// this is the "hello world" baseline you will later beat (see lesson 8 and exercises).
// Build: nvcc -O3 -arch=sm_80 -o wmma_gemm wmma_gemm.cu
// Run:   ./wmma_gemm [M N K]      (all must be multiples of 16; default 1024)
// verified on GPU (RTX 4070, CUDA 13.0). Expected: "PASS", TFLOPS far below peak (this kernel is
// memory/latency bound); still usually faster than a naive FP32 CUDA-core kernel.
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <cuda_fp16.h>
#include <mma.h>
using namespace nvcuda;

#define CK(x) do{cudaError_t err_=(x); if(err_!=cudaSuccess){printf("CUDA error %s at %d\n",cudaGetErrorString(err_),__LINE__);exit(1);}}while(0)

__global__ void gemm_wmma(const half* A, const half* B, float* C, int M, int N, int K) {
    int tileN = blockIdx.x, tileM = blockIdx.y;       // one block = one warp = one tile
    wmma::fragment<wmma::matrix_a, 16,16,16, half, wmma::row_major> a;
    wmma::fragment<wmma::matrix_b, 16,16,16, half, wmma::row_major> b;
    wmma::fragment<wmma::accumulator, 16,16,16, float> acc;
    wmma::fill_fragment(acc, 0.f);
    for (int k = 0; k < K; k += 16) {
        wmma::load_matrix_sync(a, A + tileM*16*K + k, K);   // 16x16 block at (tileM*16, k)
        wmma::load_matrix_sync(b, B + k*N + tileN*16, N);   // 16x16 block at (k, tileN*16)
        wmma::mma_sync(acc, a, b, acc);
    }
    wmma::store_matrix_sync(C + tileM*16*N + tileN*16, acc, N, wmma::mem_row_major);
}

int main(int argc, char** argv) {
    int M = 1024, N = 1024, K = 1024;
    if (argc == 4) { M = atoi(argv[1]); N = atoi(argv[2]); K = atoi(argv[3]); }
    if (M%16 || N%16 || K%16) { printf("dims must be multiples of 16\n"); return 1; }
    std::vector<half> hA(M*K), hB(K*N); std::vector<float> fA(M*K), fB(K*N), hC(M*N);
    srand(1);
    for (int i = 0; i < M*K; ++i) { half h = __float2half((rand()%9-4)/4.f); hA[i]=h; fA[i]=__half2float(h); }
    for (int i = 0; i < K*N; ++i) { half h = __float2half((rand()%9-4)/4.f); hB[i]=h; fB[i]=__half2float(h); }
    half *dA,*dB; float *dC;
    CK(cudaMalloc(&dA, M*K*sizeof(half))); CK(cudaMalloc(&dB, K*N*sizeof(half))); CK(cudaMalloc(&dC, M*N*sizeof(float)));
    CK(cudaMemcpy(dA, hA.data(), M*K*sizeof(half), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dB, hB.data(), K*N*sizeof(half), cudaMemcpyHostToDevice));
    dim3 grid(N/16, M/16);
    gemm_wmma<<<grid, 32>>>(dA, dB, dC, M, N, K);       // warm-up
    cudaEvent_t s,e; cudaEventCreate(&s); cudaEventCreate(&e);
    cudaEventRecord(s);
    const int iters = 10;
    for (int i = 0; i < iters; ++i) gemm_wmma<<<grid, 32>>>(dA, dB, dC, M, N, K);
    cudaEventRecord(e); CK(cudaEventSynchronize(e));
    float ms; cudaEventElapsedTime(&ms, s, e); ms /= iters;
    CK(cudaMemcpy(hC.data(), dC, M*N*sizeof(float), cudaMemcpyDeviceToHost));
    // Spot-check 64 random entries against a CPU FP32 reference.
    float maxrel = 0;
    for (int t = 0; t < 64; ++t) {
        int i = rand()%M, j = rand()%N; double r = 0;
        for (int k = 0; k < K; ++k) r += (double)fA[i*K+k]*fB[k*N+j];
        maxrel = fmaxf(maxrel, fabsf(hC[i*N+j]-(float)r)/fmaxf(1.f,fabsf((float)r)));
    }
    double tflops = 2.0*M*N*K/(ms*1e-3)/1e12;
    printf("%s  max rel err %.2e  time %.3f ms  %.2f TFLOP/s (this naive kernel; compare to your GPU's peak)\n",
           maxrel < 1e-3 ? "PASS" : "FAIL", maxrel, ms, tflops);
    return 0;
}
