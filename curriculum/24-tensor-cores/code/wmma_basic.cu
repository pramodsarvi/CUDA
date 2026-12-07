// wmma_basic.cu -- ONE warp multiplies ONE 16x16x16 tile with the WMMA API.
// Build: nvcc -O2 -arch=sm_80 -o wmma_basic wmma_basic.cu    (any sm_70+ works; match your GPU)
// Run:   ./wmma_basic
// verified on GPU (RTX 4070, CUDA 13.0). Expected: "max abs error" ~1e-6 or smaller, since
// A,B values are small integers exactly representable in FP16 and FP32 accumulation is exact for them.
#include <cstdio>
#include <cmath>
#include <cuda_fp16.h>
#include <mma.h>
using namespace nvcuda;

// WMMA is a WARP-level API: all 32 threads must execute each wmma call together.
__global__ void wmma_tile(const half* A, const half* B, float* C) {
    // Fragments are opaque: you must not assume which thread holds which element.
    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c;

    wmma::fill_fragment(c, 0.0f);          // C = 0
    wmma::load_matrix_sync(a, A, 16);      // ldm = leading dimension (elements between rows)
    wmma::load_matrix_sync(b, B, 16);
    wmma::mma_sync(c, a, b, c);            // c = a*b + c  on the tensor core
    wmma::store_matrix_sync(C, c, 16, wmma::mem_row_major);
}

int main() {
    const int N = 16;
    half hA[N*N], hB[N*N]; float ref[N*N], hC[N*N];
    for (int i = 0; i < N*N; ++i) {
        hA[i] = __float2half((float)((i % 5) - 2));
        hB[i] = __float2half((float)((i % 3) - 1));
    }
    for (int i = 0; i < N; ++i) for (int j = 0; j < N; ++j) {
        float s = 0; for (int k = 0; k < N; ++k) s += __half2float(hA[i*N+k]) * __half2float(hB[k*N+j]);
        ref[i*N+j] = s;
    }
    half *dA, *dB; float *dC;
    cudaMalloc(&dA, sizeof hA); cudaMalloc(&dB, sizeof hB); cudaMalloc(&dC, sizeof hC);
    cudaMemcpy(dA, hA, sizeof hA, cudaMemcpyHostToDevice);
    cudaMemcpy(dB, hB, sizeof hB, cudaMemcpyHostToDevice);
    wmma_tile<<<1, 32>>>(dA, dB, dC);      // exactly one warp
    cudaMemcpy(hC, dC, sizeof hC, cudaMemcpyDeviceToHost);
    float maxerr = 0; for (int i = 0; i < N*N; ++i) maxerr = fmaxf(maxerr, fabsf(hC[i]-ref[i]));
    printf("max abs error = %g\n", maxerr);
    cudaFree(dA); cudaFree(dB); cudaFree(dC);
    return 0;
}
