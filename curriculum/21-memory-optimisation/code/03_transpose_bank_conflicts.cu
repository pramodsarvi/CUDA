// 03_transpose_bank_conflicts.cu -- verified on GPU (RTX 4070, CUDA 13.0).
// Build: nvcc -O3 -arch=sm_80 -o transpose_bc 03_transpose_bank_conflicts.cu
// Run:   ./transpose_bc
// Three matrix transposes of an N x N float matrix:
//   naive   : coalesced read, strided (uncoalesced) write
//   smem    : tile through shared memory => both global accesses coalesced,
//             but reading tile[threadIdx.x][threadIdx.y] is a 32-way bank conflict
//   smem+pad: tile[32][33] removes the conflict
// Expected ordering (typical): naive < smem < smem+pad in GB/s. Verify conflicts with
// Nsight Compute: l1tex__data_bank_conflicts_pipe_lsu_mem_shared (check metric name in your version).
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#define CK(x) do{cudaError_t err_=(x); if(err_!=cudaSuccess){printf("CUDA %s @%d\n",cudaGetErrorString(err_),__LINE__);exit(1);}}while(0)
#define TILE 32
#define ROWS 8   // each block of 32x8 threads handles a 32x32 tile (4 rows/thread)

__global__ void t_naive(const float* in, float* out, int N){
    int x=blockIdx.x*TILE+threadIdx.x, y=blockIdx.y*TILE+threadIdx.y;
    for(int j=0;j<TILE;j+=ROWS) out[x*N+(y+j)] = in[(y+j)*N+x];   // write stride N
}
__global__ void t_smem(const float* in, float* out, int N){
    __shared__ float tile[TILE][TILE];                      // no padding: conflicts
    int x=blockIdx.x*TILE+threadIdx.x, y=blockIdx.y*TILE+threadIdx.y;
    for(int j=0;j<TILE;j+=ROWS) tile[threadIdx.y+j][threadIdx.x]=in[(y+j)*N+x];
    __syncthreads();
    x=blockIdx.y*TILE+threadIdx.x; y=blockIdx.x*TILE+threadIdx.y;   // swapped block coords
    for(int j=0;j<TILE;j+=ROWS) out[(y+j)*N+x]=tile[threadIdx.x][threadIdx.y+j]; // column read
}
__global__ void t_smem_pad(const float* in, float* out, int N){
    __shared__ float tile[TILE][TILE+1];                    // +1 column shifts banks per row
    int x=blockIdx.x*TILE+threadIdx.x, y=blockIdx.y*TILE+threadIdx.y;
    for(int j=0;j<TILE;j+=ROWS) tile[threadIdx.y+j][threadIdx.x]=in[(y+j)*N+x];
    __syncthreads();
    x=blockIdx.y*TILE+threadIdx.x; y=blockIdx.x*TILE+threadIdx.y;
    for(int j=0;j<TILE;j+=ROWS) out[(y+j)*N+x]=tile[threadIdx.x][threadIdx.y+j];
}
template<typename F> float time_ms(F f){
    cudaEvent_t a,b; cudaEventCreate(&a); cudaEventCreate(&b);
    f(); f(); cudaEventRecord(a); for(int r=0;r<20;r++) f();
    cudaEventRecord(b); cudaEventSynchronize(b); float ms; cudaEventElapsedTime(&ms,a,b); return ms/20;
}
int main(){
    const int N=4096;                       // multiple of 32
    size_t bytes=(size_t)N*N*4;
    float *h=(float*)malloc(bytes),*r=(float*)malloc(bytes),*in,*out;
    for(size_t i=0;i<(size_t)N*N;i++) h[i]=(float)i;
    CK(cudaMalloc(&in,bytes)); CK(cudaMalloc(&out,bytes)); CK(cudaMemcpy(in,h,bytes,cudaMemcpyHostToDevice));
    dim3 g(N/TILE,N/TILE), b(TILE,ROWS);
    struct K{const char* n; void(*k)(const float*,float*,int);} ks[]={{"naive",t_naive},{"smem",t_smem},{"smem+pad",t_smem_pad}};
    for(auto& k:ks){
        CK(cudaMemset(out,0,bytes));
        float ms=time_ms([&]{k.k<<<g,b>>>(in,out,N);});
        CK(cudaMemcpy(r,out,bytes,cudaMemcpyDeviceToHost));
        int bad=0; for(int i=0;i<N&&!bad;i++) for(int j=0;j<N;j++) if(r[(size_t)j*N+i]!=h[(size_t)i*N+j]){bad=1;break;}
        printf("%-9s %8.3f ms %8.1f GB/s  %s\n",k.n,ms,2.0*bytes/ms/1e6,bad?"WRONG":"ok");
    }
    return 0;
}
