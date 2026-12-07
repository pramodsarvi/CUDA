// 06_constant_readonly.cu -- verified on GPU (RTX 4070, CUDA 13.0).
// Build: nvcc -O3 -arch=sm_80 -o constro 06_constant_readonly.cu
// Run:   ./constro
// Compares where a small read-only table (coefficients) lives:
//   __constant__ : broadcast-friendly when ALL threads in a warp read the SAME address;
//                  serialised when lanes read different addresses.
//   global + __ldg / const __restrict__: goes through the read-only/L1 path; good for divergent indices.
// Expected: uniform index -> constant is fast; per-lane index -> constant slows (up to ~32x on that load); global/ldg is steady.
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#define CK(x) do{cudaError_t err_=(x); if(err_!=cudaSuccess){printf("CUDA %s @%d\n",cudaGetErrorString(err_),__LINE__);exit(1);}}while(0)
#define M 64
__constant__ float c_tab[M];                        // 64 KB total constant space per module

template<bool UNIFORM> __global__ void use_const(const float* in, float* out, int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=n) return;
    float v=in[i], s=0;
    for(int k=0;k<M;k++){ int idx = UNIFORM ? k : (k+threadIdx.x)&(M-1); s+=v*c_tab[idx]; }
    out[i]=s;
}
template<bool UNIFORM> __global__ void use_ldg(const float* in, float* out, const float* __restrict__ tab, int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=n) return;
    float v=in[i], s=0;
    for(int k=0;k<M;k++){ int idx = UNIFORM ? k : (k+threadIdx.x)&(M-1); s+=v*__ldg(&tab[idx]); }
    out[i]=s;
}
template<typename F> float time_ms(F f){
    cudaEvent_t a,b; cudaEventCreate(&a); cudaEventCreate(&b);
    f(); f(); cudaEventRecord(a); for(int r=0;r<20;r++) f();
    cudaEventRecord(b); cudaEventSynchronize(b); float ms; cudaEventElapsedTime(&ms,a,b); return ms/20;
}
int main(){
    int n=1<<24; float *in,*out,*tab; CK(cudaMalloc(&in,n*4)); CK(cudaMalloc(&out,n*4)); CK(cudaMalloc(&tab,M*4));
    float h[M]; for(int i=0;i<M;i++) h[i]=0.01f*i;
    CK(cudaMemcpyToSymbol(c_tab,h,sizeof(h))); CK(cudaMemcpy(tab,h,sizeof(h),cudaMemcpyHostToDevice));
    CK(cudaMemset(in,0,n*4));
    int T=256,B=n/T;
    printf("const uniform : %.3f ms\n",time_ms([&]{use_const<true ><<<B,T>>>(in,out,n);}));
    printf("const divergent: %.3f ms\n",time_ms([&]{use_const<false><<<B,T>>>(in,out,n);}));
    printf("ldg   uniform : %.3f ms\n",time_ms([&]{use_ldg<true ><<<B,T>>>(in,out,tab,n);}));
    printf("ldg   divergent: %.3f ms\n",time_ms([&]{use_ldg<false><<<B,T>>>(in,out,tab,n);}));
    return 0;
}
