// 07_reduction_ladder.cu -- verified on GPU (RTX 4070, CUDA 13.0).
// Build: nvcc -O3 -arch=sm_80 -o reduce_ladder 07_reduction_ladder.cu
// Run:   ./reduce_ladder
// The memory-bound kernel ladder: sum of N floats of 1.0f. Partial sums above 2^24 can round in fp32, so the check uses a tolerance.
//   v0 interleaved addressing + divergent branch + % operator
//   v1 sequential addressing (no divergence, no bank conflicts)
//   v2 grid-stride loads (each thread sums many elements first)
//   v3 + warp shuffle for the last 32 lanes (no shared mem, no __syncthreads)
//   v4 + float4 vector loads
// A reduction does 1 add per 4 bytes read: pure bandwidth test. Target: approach copy bandwidth.
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cuda_runtime.h>
#define CK(x) do{cudaError_t err_=(x); if(err_!=cudaSuccess){printf("CUDA %s @%d\n",cudaGetErrorString(err_),__LINE__);exit(1);}}while(0)
#define T 256

__global__ void v0(const float* in, float* out, int n){
    __shared__ float s[T]; int t=threadIdx.x, i=blockIdx.x*T+t;
    s[t]= i<n? in[i]:0; __syncthreads();
    for(int st=1;st<T;st*=2){ if(t%(2*st)==0) s[t]+=s[t+st]; __syncthreads(); }   // divergent
    if(t==0) atomicAdd(out,s[0]);
}
__global__ void v1(const float* in, float* out, int n){
    __shared__ float s[T]; int t=threadIdx.x, i=blockIdx.x*T+t;
    s[t]= i<n? in[i]:0; __syncthreads();
    for(int st=T/2;st>0;st>>=1){ if(t<st) s[t]+=s[t+st]; __syncthreads(); }       // contiguous active threads
    if(t==0) atomicAdd(out,s[0]);
}
__global__ void v2(const float* in, float* out, int n){
    __shared__ float s[T]; int t=threadIdx.x; float a=0;
    for(int i=blockIdx.x*T+t;i<n;i+=gridDim.x*T) a+=in[i];                         // many loads per thread
    s[t]=a; __syncthreads();
    for(int st=T/2;st>0;st>>=1){ if(t<st) s[t]+=s[t+st]; __syncthreads(); }
    if(t==0) atomicAdd(out,s[0]);
}
__device__ __forceinline__ float warp_sum(float v){
    for(int o=16;o>0;o>>=1) v+=__shfl_down_sync(0xffffffff,v,o);
    return v;
}
__global__ void v3(const float* in, float* out, int n){
    __shared__ float w[T/32]; int t=threadIdx.x; float a=0;
    for(int i=blockIdx.x*T+t;i<n;i+=gridDim.x*T) a+=in[i];
    a=warp_sum(a);
    if((t&31)==0) w[t>>5]=a; __syncthreads();
    if(t<32){ a = t<T/32 ? w[t]:0; a=warp_sum(a); if(t==0) atomicAdd(out,a); }
}
__global__ void v4(const float* in, float* out, int n){        // n % 4 == 0 assumed
    __shared__ float w[T/32]; int t=threadIdx.x; float a=0; const float4* in4=(const float4*)in;
    for(int i=blockIdx.x*T+t;i<n/4;i+=gridDim.x*T){ float4 v=in4[i]; a+=(v.x+v.y)+(v.z+v.w); }
    a=warp_sum(a);
    if((t&31)==0) w[t>>5]=a; __syncthreads();
    if(t<32){ a = t<T/32 ? w[t]:0; a=warp_sum(a); if(t==0) atomicAdd(out,a); }
}
int main(){
    int n=1<<26; float *in,*out; CK(cudaMalloc(&in,n*4)); CK(cudaMalloc(&out,4));
    float* h=(float*)malloc(n*4); for(int i=0;i<n;i++) h[i]=1.f;     // true sum = 2^26; fp32 atomics may round slightly
    CK(cudaMemcpy(in,h,n*4,cudaMemcpyHostToDevice));
    int dev; cudaGetDevice(&dev); int sms; cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,dev);
    int Bfull=(n+T-1)/T, Bgs=sms*8;
    cudaEvent_t a,b; cudaEventCreate(&a); cudaEventCreate(&b);
    const char* names[]={"v0 interleaved","v1 sequential","v2 grid-stride","v3 +shuffle","v4 +float4"};
    for(int v=0;v<5;v++){
        auto run=[&]{ CK(cudaMemset(out,0,4));
            switch(v){case 0:v0<<<Bfull,T>>>(in,out,n);break; case 1:v1<<<Bfull,T>>>(in,out,n);break;
                      case 2:v2<<<Bgs,T>>>(in,out,n);break; case 3:v3<<<Bgs,T>>>(in,out,n);break; default:v4<<<Bgs,T>>>(in,out,n);} };
        run(); run(); cudaEventRecord(a); for(int r=0;r<10;r++) run(); cudaEventRecord(b); cudaEventSynchronize(b);
        float ms; cudaEventElapsedTime(&ms,a,b); ms/=10; float r; CK(cudaMemcpy(&r,out,4,cudaMemcpyDeviceToHost));
        printf("%-16s %8.3f ms %8.1f GB/s  sum=%.0f %s\n",names[v],ms,n*4.0/ms/1e6,r,fabsf(r-(float)n)<1e-4f*n?"ok":"CHECK");
    }
    return 0;
}
