// 04_cp_async.cu -- verified on GPU (RTX 4070, CUDA 13.0). Needs sm_80+ (Ampere or newer) for hardware cp.async.
// Build: nvcc -O3 -arch=sm_80 -o cp_async 04_cp_async.cu
// Run:   ./cp_async
// Sums an array using shared-memory tiles, two ways:
//   (1) classic: global -> register -> shared (thread stalls on the load)
//   (2) double-buffered with cp.async via <cuda_pipeline.h> primitives:
//       global -> shared directly, next tile loads while current tile is summed.
// Honest expectation: this kernel does very little compute, so overlap gains are small;
// the lesson is the PATTERN (commit / wait_prior / __syncthreads) used in GEMM main loops.
// Check the cuda_pipeline.h / "Asynchronous Data Copies" section of the CUDA C++ Programming Guide for exact semantics.
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <cuda_pipeline.h>
#define CK(x) do{cudaError_t err_=(x); if(err_!=cudaSuccess){printf("CUDA %s @%d\n",cudaGetErrorString(err_),__LINE__);exit(1);}}while(0)
#define TILE 1024   // floats per tile; one block of 256 threads copies 4 floats (16 B) each

__device__ float block_sum_tile(const float* s){        // 256 threads sum a 1024-float tile
    float v=0; for(int i=threadIdx.x;i<TILE;i+=blockDim.x) v+=s[i];
    return v;
}
__global__ void sum_classic(const float* in, float* out, int ntiles_per_block){
    __shared__ float s[TILE];
    float acc=0; size_t base=(size_t)blockIdx.x*ntiles_per_block*TILE;
    for(int t=0;t<ntiles_per_block;t++){
        for(int i=threadIdx.x;i<TILE;i+=blockDim.x) s[i]=in[base+(size_t)t*TILE+i];
        __syncthreads();
        acc+=block_sum_tile(s);
        __syncthreads();
    }
    atomicAdd(out,acc);
}
__global__ void sum_async(const float* in, float* out, int ntiles_per_block){
    __shared__ __align__(16) float s[2][TILE];           // two buffers: compute one, fill other
    float acc=0; size_t base=(size_t)blockIdx.x*ntiles_per_block*TILE;
    // each thread issues one 16-byte async copy per tile (256 threads * 4 floats = 1024)
    auto issue=[&](int t,int buf){
        __pipeline_memcpy_async(&s[buf][threadIdx.x*4], &in[base+(size_t)t*TILE+threadIdx.x*4], 16);
    };
    issue(0,0); __pipeline_commit();
    for(int t=0;t<ntiles_per_block;t++){
        int cur=t&1;
        if(t+1<ntiles_per_block){ issue(t+1,cur^1); __pipeline_commit(); __pipeline_wait_prior(1); }
        else { __pipeline_wait_prior(0); }               // last tile: wait for everything
        __syncthreads();                                  // make other threads' copies visible
        acc+=block_sum_tile(s[cur]);
        __syncthreads();                                  // done reading before buffer is refilled
    }
    atomicAdd(out,acc);
}
int main(){
    const int blocks=432, tiles=64; size_t n=(size_t)blocks*tiles*TILE;  // ~28.3M floats (108 MB)
    float *in,*out; CK(cudaMalloc(&in,n*4)); CK(cudaMalloc(&out,4));
    float* h=(float*)malloc(n*4); for(size_t i=0;i<n;i++) h[i]=1.0f;
    CK(cudaMemcpy(in,h,n*4,cudaMemcpyHostToDevice));
    cudaEvent_t a,b; cudaEventCreate(&a); cudaEventCreate(&b);
    for(int v=0;v<2;v++){
        float r; CK(cudaMemset(out,0,4));
        for(int w=0;w<2;w++){ if(v==0) sum_classic<<<blocks,256>>>(in,out,tiles); else sum_async<<<blocks,256>>>(in,out,tiles); }
        CK(cudaMemset(out,0,4)); cudaEventRecord(a);
        if(v==0) sum_classic<<<blocks,256>>>(in,out,tiles); else sum_async<<<blocks,256>>>(in,out,tiles);
        cudaEventRecord(b); cudaEventSynchronize(b); float ms; cudaEventElapsedTime(&ms,a,b);
        CK(cudaMemcpy(&r,out,4,cudaMemcpyDeviceToHost));
        // fp32 sums of integer-valued data above 2^24 can round; compare loosely (expect a tiny error at most).
        printf("%-8s %.3f ms  %.1f GB/s  sum=%.0f (expect ~%zu)\n", v?"async":"classic", ms, n*4/ms/1e6, r, n);
    }
    return 0;
}
