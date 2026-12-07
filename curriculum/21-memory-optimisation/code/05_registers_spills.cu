// 05_registers_spills.cu -- verified on GPU (RTX 4070, CUDA 13.0).
// Build (inspect resource use!):
//   nvcc -O3 -arch=sm_80 -Xptxas -v -o regs 05_registers_spills.cu
// Then force a cap and watch spills appear:
//   nvcc -O3 -arch=sm_80 -maxrregcount=32 -Xptxas -v -o regs32 05_registers_spills.cu
// (Add -DUSE_LB to enable __launch_bounds__; it takes precedence over -maxrregcount for that kernel.)
// Read the ptxas lines: "Used N registers", "X bytes spill stores, Y bytes spill loads".
// Kernel keeps 'K' independent accumulators live (instruction-level parallelism).
// More live values => more registers => fewer resident warps (lower occupancy);
// too few registers => spills to local memory (which lives in L1/L2/DRAM, slow).
#include <cstdio>
#include <cuda_runtime.h>
#define K 32
// __launch_bounds__(maxThreads, minBlocksPerSM) tells the compiler the register budget to target.
#ifdef USE_LB
#define LB __launch_bounds__(256, 2)
#else
#define LB   // off by default: __launch_bounds__ would override -maxrregcount for this kernel
#endif
__global__ void LB ilp_kernel(const float* __restrict__ in, float* __restrict__ out, int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    float acc[K];                                   // compile-time indices + unrolling => registers
    #pragma unroll
    for(int k=0;k<K;k++) acc[k]=0.f;
    for(int j=i;j<n;j+=gridDim.x*blockDim.x){
        float v=in[j];
        #pragma unroll
        for(int k=0;k<K;k++) acc[k]=fmaf(acc[k],v,(float)k);
    }
    float s=0;
    #pragma unroll
    for(int k=0;k<K;k++) s+=acc[k];
    if(i<n) out[i]=s;
}
// Dynamic indexing of a per-thread array forces it into LOCAL memory (not registers).
__global__ void dyn_index(const int* idx, float* out){
    float a[64]; for(int k=0;k<64;k++) a[k]=k*0.5f;
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    out[i]=a[idx[i]&63];                            // runtime index -> likely local memory
}
int main(){
    // Occupancy API: how many blocks of 256 threads fit per SM for this kernel?
    int blocks=0; cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, ilp_kernel, 256, 0);
    cudaFuncAttributes at; cudaFuncGetAttributes(&at, ilp_kernel);
    printf("ilp_kernel: %d regs/thread, %zu B local/thread, %d active blocks/SM (256 thr)\n",
           at.numRegs, at.localSizeBytes, blocks);
    return 0;
}
