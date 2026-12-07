// ldmatrix_demo.cu -- load the A fragment for mma.m16n8k16 from SHARED memory with ldmatrix.x4
// and check it equals the hand-built fragment from mma_ptx.cu.
// Build: nvcc -O2 -arch=sm_80 -o ldmatrix_demo ldmatrix_demo.cu
// Run:   ./ldmatrix_demo
// verified on GPU (RTX 4070, CUDA 13.0). Expected: "PASS: ldmatrix fragment == manual fragment".
#include <cstdio>
#include <cstdint>
#include <cuda_fp16.h>

__global__ void k(const half* A, int* bad) {
    __shared__ __align__(16) half sA[16*16];          // each ldmatrix row address must be 16B aligned
    int lane = threadIdx.x;
    for (int i = lane; i < 256; i += 32) sA[i] = A[i];
    __syncwarp();

    // Each lane supplies the address of ONE 8-half (16-byte) row.
    // Lanes 0-7  -> rows of matrix 0 (tile rows 0-7 , cols 0-7 )
    // Lanes 8-15 -> rows of matrix 1 (tile rows 8-15, cols 0-7 )
    // Lanes 16-23-> rows of matrix 2 (tile rows 0-7 , cols 8-15)
    // Lanes 24-31-> rows of matrix 3 (tile rows 8-15, cols 8-15)
    // That is: row = lane % 16, col = (lane / 16) * 8.
    int row = lane & 15, col = (lane >> 4) * 8;
    uint32_t addr = (uint32_t)__cvta_generic_to_shared(&sA[row*16 + col]);
    uint32_t r[4];
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));

    // Compare against the layout formulas (g = lane/4, t = lane%4).
    int g = lane >> 2, t = lane & 3;
    auto pk = [&](int rr, int cc) {
        return (uint32_t)__half_as_ushort(sA[rr*16+cc]) | ((uint32_t)__half_as_ushort(sA[rr*16+cc+1]) << 16);
    };
    uint32_t e0 = pk(g, 2*t), e1 = pk(g+8, 2*t), e2 = pk(g, 2*t+8), e3 = pk(g+8, 2*t+8);
    if (r[0]!=e0 || r[1]!=e1 || r[2]!=e2 || r[3]!=e3) atomicAdd(bad, 1);
}

int main() {
    half h[256]; for (int i = 0; i < 256; ++i) h[i] = __float2half((float)i);
    half* dA; int* dbad; int bad = 0;
    cudaMalloc(&dA, sizeof h); cudaMalloc(&dbad, 4);
    cudaMemcpy(dA, h, sizeof h, cudaMemcpyHostToDevice); cudaMemset(dbad, 0, 4);
    k<<<1, 32>>>(dA, dbad);
    cudaMemcpy(&bad, dbad, 4, cudaMemcpyDeviceToHost);
    printf(bad == 0 ? "PASS: ldmatrix fragment == manual fragment\n" : "FAIL: %d lanes differ\n", bad);
    return 0;
}
