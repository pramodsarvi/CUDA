// 01_coalescing.cu -- verified on GPU (RTX 4070, CUDA 13.0; see results/).
// Build: nvcc -O3 -arch=sm_80 -o coalescing 01_coalescing.cu   (use your GPU's sm_XX)
// Run:   ./coalescing
// Shows: effective bandwidth of a copy as the access pattern gets worse:
//   (a) unit stride (coalesced), (b) stride-N, (c) misaligned offset.
// Expected: (a) near the device's practical bandwidth; (b) falls roughly
// ~1/stride until stride ~ 8 floats (a 32B sector per useful 4B => ~8x waste); (c) mild loss.
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#define CK(x) do{cudaError_t err_=(x); if(err_!=cudaSuccess){printf("CUDA %s @%d\n",cudaGetErrorString(err_),__LINE__);exit(1);}}while(0)

// Each thread copies one float; thread i touches element (i*stride) % n.
__global__ void copy_strided(const float* __restrict__ in, float* __restrict__ out, int n, int stride){
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { long j = (i * stride) % n; out[j] = in[j]; }
}
// Offset: base pointers shifted by 'off' floats => warp spans an extra cache line.
__global__ void copy_offset(const float* __restrict__ in, float* __restrict__ out, int n, int off){
    int i = blockIdx.x * blockDim.x + threadIdx.x + off;
    if (i < n) out[i] = in[i];
}
template<typename F> float time_ms(F f){
    cudaEvent_t a,b; cudaEventCreate(&a); cudaEventCreate(&b);
    f(); f();                       // warm-up
    cudaEventRecord(a);
    const int R=20; for(int r=0;r<R;r++) f();
    cudaEventRecord(b); cudaEventSynchronize(b);
    float ms; cudaEventElapsedTime(&ms,a,b); return ms/R;
}
int main(){
    const int n = 1<<26;                         // 64M floats = 256 MB per buffer
    float *in,*out; CK(cudaMalloc(&in,n*4)); CK(cudaMalloc(&out,n*4));
    CK(cudaMemset(in,0,n*4)); CK(cudaMemset(out,0,n*4));
    int T=256, B=(n+T-1)/T;
    double bytes = 2.0*n*4;                      // 1 read + 1 write per element
    printf("%-14s %10s %10s\n","pattern","ms","GB/s");
    for(int s : {1,2,4,8,16,32}){
        float ms = time_ms([&]{ copy_strided<<<B,T>>>(in,out,n,s); });
        printf("stride %-7d %10.3f %10.1f\n", s, ms, bytes/ms/1e6);
    }
    for(int o : {0,1,8}){
        float ms = time_ms([&]{ copy_offset<<<B,T>>>(in,out,n,o); });
        printf("offset %-7d %10.3f %10.1f\n", o, ms, bytes/ms/1e6);
    }
    // NOTE: stride values that share factors with n revisit the same elements
    // (j = i*stride mod n is not a permutation); treat strided rows as a
    // qualitative demo, and confirm with Nsight Compute (sectors/request).
    cudaFree(in); cudaFree(out); return 0;
}
