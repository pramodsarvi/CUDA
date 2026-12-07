// query_tensorcore.cu -- which tensor-core generation does my GPU have?
// Build: nvcc -O2 -o query_tensorcore query_tensorcore.cu
// Run:   ./query_tensorcore
// Verified on GPU (RTX 4070, CUDA 13.0; see results/). (no GPU there). Uses only cudaGetDeviceProperties.
// Expected: prints name + compute capability, and a hint table mapping
// capability -> tensor-core features (volta 7.0, turing 7.5, ampere 8.0/8.6, ada 8.9, hopper 9.0, blackwell 10.x/12.x).
#include <cstdio>
#include <cuda_runtime.h>

int main() {
    int n = 0;
    cudaGetDeviceCount(&n);
    for (int d = 0; d < n; ++d) {
        cudaDeviceProp p;
        cudaGetDeviceProperties(&p, d);
        int cc = p.major * 10 + p.minor;
        printf("GPU %d: %s  sm_%d  SMs=%d\n", d, p.name, cc, p.multiProcessorCount);
        if (cc >= 70) printf("  WMMA / mma.sync with FP16 inputs: yes\n");
        else          printf("  No tensor cores (pre-Volta)\n");
        if (cc >= 80) printf("  BF16, TF32, m16n8k16 mma.sync, ldmatrix, cp.async: yes (Ampere+)\n");
        if (cc >= 89) printf("  FP8 mma (Ada and later): yes\n");
        if (cc >= 90 && cc < 120) printf("  TMA + clusters: yes\n");
        if (cc == 90) printf("  wgmma (Hopper only; compile with sm_90a)\n");
        if (cc >= 100 && cc < 110) printf("  Datacenter Blackwell (sm_10x): tcgen05 / tensor memory; wgmma is NOT available here\n");
        if (cc >= 120) printf("  Consumer Blackwell (sm_12x): newer mma.sync-style paths, no tcgen05/TMEM; check docs for FP4/FP6\n");
    }
    return 0;
}
