// mma_ptx.cu -- raw PTX mma.sync m16n8k16 (FP16 in, FP32 acc) with HAND-BUILT fragments.
// Shows exactly which thread owns which element -- the thing WMMA hides.
// Build: nvcc -O2 -arch=sm_80 -o mma_ptx mma_ptx.cu     (needs sm_80+ for m16n8k16)
// Run:   ./mma_ptx
// verified on GPU (RTX 4070, CUDA 13.0). Expected output: "PASS max err ~0".
// If it FAILs, re-check the layout formulas against the PTX ISA section on
// "Matrix fragments for mma.m16n8k16" (the lesson text reproduces them from memory).
#include <cstdio>
#include <cstdint>
#include <cmath>
#include <cuda_fp16.h>

// Pack two halves into one 32-bit register; 'lo' occupies the low 16 bits (the even index).
__device__ __forceinline__ uint32_t pack(half lo, half hi) {
    return (uint32_t)__half_as_ushort(lo) | ((uint32_t)__half_as_ushort(hi) << 16);
}

__global__ void mma_16x8x16(const half* A /*16x16 row-major*/, const half* B /*16x8 row-major [k][n]*/, float* D /*16x8 row-major*/) {
    int lane = threadIdx.x;          // 0..31, one warp
    int g = lane >> 2;               // "groupID"  0..7
    int t = lane & 3;                // "threadID_in_group" 0..3

    // ---- A fragment: 4 x 32-bit regs = 8 halves per thread ----
    // regs 0,1 : rows g   , cols 2t,2t+1        regs 2,3 : rows g+8 , cols 2t,2t+1 ... (see below)
    // Actual order: a0={(g,2t),(g,2t+1)} a1={(g+8,2t),(g+8,2t+1)} a2={(g,2t+8),(g,2t+9)} a3={(g+8,2t+8),(g+8,2t+9)}
    uint32_t a[4];
    a[0] = pack(A[(g  )*16 + 2*t    ], A[(g  )*16 + 2*t + 1]);
    a[1] = pack(A[(g+8)*16 + 2*t    ], A[(g+8)*16 + 2*t + 1]);
    a[2] = pack(A[(g  )*16 + 2*t + 8], A[(g  )*16 + 2*t + 9]);
    a[3] = pack(A[(g+8)*16 + 2*t + 8], A[(g+8)*16 + 2*t + 9]);

    // ---- B fragment: 2 regs = 4 halves per thread; element (k,n) with n = g ----
    // b0={(2t,g),(2t+1,g)}  b1={(2t+8,g),(2t+9,g)}
    uint32_t b[2];
    b[0] = pack(B[(2*t    )*8 + g], B[(2*t + 1)*8 + g]);
    b[1] = pack(B[(2*t + 8)*8 + g], B[(2*t + 9)*8 + g]);

    float c[4] = {0.f, 0.f, 0.f, 0.f};
    float d[4];
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));

    // ---- C/D fragment: 4 floats: d0=(g,2t) d1=(g,2t+1) d2=(g+8,2t) d3=(g+8,2t+1) ----
    D[(g  )*8 + 2*t    ] = d[0];
    D[(g  )*8 + 2*t + 1] = d[1];
    D[(g+8)*8 + 2*t    ] = d[2];
    D[(g+8)*8 + 2*t + 1] = d[3];
}

int main() {
    half hA[16*16], hB[16*8]; float ref[16*8], hD[16*8];
    for (int i = 0; i < 256; ++i) hA[i] = __float2half((float)((i*7) % 5 - 2));
    for (int i = 0; i < 128; ++i) hB[i] = __float2half((float)((i*3) % 7 - 3));
    for (int m = 0; m < 16; ++m) for (int n = 0; n < 8; ++n) {
        float s = 0; for (int k = 0; k < 16; ++k) s += __half2float(hA[m*16+k]) * __half2float(hB[k*8+n]);
        ref[m*8+n] = s;
    }
    half *dA,*dB; float *dD;
    cudaMalloc(&dA, sizeof hA); cudaMalloc(&dB, sizeof hB); cudaMalloc(&dD, sizeof hD);
    cudaMemcpy(dA, hA, sizeof hA, cudaMemcpyHostToDevice);
    cudaMemcpy(dB, hB, sizeof hB, cudaMemcpyHostToDevice);
    mma_16x8x16<<<1, 32>>>(dA, dB, dD);
    cudaMemcpy(hD, dD, sizeof hD, cudaMemcpyDeviceToHost);
    float e = 0; for (int i = 0; i < 128; ++i) e = fmaxf(e, fabsf(hD[i]-ref[i]));
    printf("%s max err %g\n", e < 1e-3f ? "PASS" : "FAIL", e);
    return 0;
}
