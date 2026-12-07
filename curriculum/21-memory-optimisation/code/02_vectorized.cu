// 02_vectorized.cu -- verified on GPU (RTX 4070, CUDA 13.0).
// Build: nvcc -O3 -arch=sm_80 -o vectorized 02_vectorized.cu
// Run:   ./vectorized
// Compares scalar float copy vs float2 vs float4 copy (grid-stride loop).
// Expected: copy is bandwidth-bound so gains are modest (0-15% typical) on big
// buffers; the real win is fewer instructions => fewer threads needed to
// saturate memory. Check SASS for LDG.E.128 with: cuobjdump -sass ./vectorized
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#define CK(x) do{cudaError_t err_=(x); if(err_!=cudaSuccess){printf("CUDA %s @%d\n",cudaGetErrorString(err_),__LINE__);exit(1);}}while(0)

__global__ void copy1(const float* __restrict__ in, float* __restrict__ out, int n){
    for(int i=blockIdx.x*blockDim.x+threadIdx.x; i<n; i+=gridDim.x*blockDim.x) out[i]=in[i];
}
__global__ void copy2(const float2* __restrict__ in, float2* __restrict__ out, int n2){
    for(int i=blockIdx.x*blockDim.x+threadIdx.x; i<n2; i+=gridDim.x*blockDim.x) out[i]=in[i];
}
// Requires: pointers 16-byte aligned (cudaMalloc gives >=256B) and n % 4 == 0.
__global__ void copy4(const float4* __restrict__ in, float4* __restrict__ out, int n4){
    for(int i=blockIdx.x*blockDim.x+threadIdx.x; i<n4; i+=gridDim.x*blockDim.x) out[i]=in[i];
}
// Tail handling pattern for n not divisible by 4: vector body + scalar tail.
__global__ void copy4_tail(const float* in, float* out, int n){
    int n4 = n/4;
    const float4* i4=(const float4*)in; float4* o4=(float4*)out;
    int tid=blockIdx.x*blockDim.x+threadIdx.x, st=gridDim.x*blockDim.x;
    for(int i=tid;i<n4;i+=st) o4[i]=i4[i];
    for(int i=n4*4+tid;i<n;i+=st) out[i]=in[i];
}
template<typename F> float time_ms(F f){
    cudaEvent_t a,b; cudaEventCreate(&a); cudaEventCreate(&b);
    f(); f(); cudaEventRecord(a);
    for(int r=0;r<20;r++) f();
    cudaEventRecord(b); cudaEventSynchronize(b);
    float ms; cudaEventElapsedTime(&ms,a,b); return ms/20;
}
int main(){
    const int n=1<<26; float *in,*out; CK(cudaMalloc(&in,n*4)); CK(cudaMalloc(&out,n*4));
    CK(cudaMemset(in,1,n*4));
    int dev; cudaGetDevice(&dev); int sms; cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,dev);
    int T=256, B=sms*8;                          // a few waves of blocks; grid-stride covers the rest
    double bytes=2.0*n*4;
    float m1=time_ms([&]{copy1<<<B,T>>>(in,out,n);});
    float m2=time_ms([&]{copy2<<<B,T>>>((float2*)in,(float2*)out,n/2);});
    float m4=time_ms([&]{copy4<<<B,T>>>((float4*)in,(float4*)out,n/4);});
    float mt=time_ms([&]{copy4_tail<<<B,T>>>(in,out,n);});
    printf("float : %.3f ms %.1f GB/s\nfloat2: %.3f ms %.1f GB/s\nfloat4: %.3f ms %.1f GB/s\nf4+tail: %.3f ms %.1f GB/s\n",
        m1,bytes/m1/1e6,m2,bytes/m2/1e6,m4,bytes/m4/1e6,mt,bytes/mt/1e6);
    cudaFree(in); cudaFree(out); return 0;
}
