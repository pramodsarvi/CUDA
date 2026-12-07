// Apply a packed bitmask (1 bit per vocab token) to logits on the GPU: the core of
// grammar-constrained decoding. Bit=1 means token allowed; else logit -> -inf.
// Build: nvcc -O2 -o mask_logits mask_logits.cu && ./mask_logits
// Verified on GPU (RTX 4070, CUDA 13.0; see results/).; expected output: "PASS" and ~equal CPU/GPU results.
#include <cstdio>
#include <cstdint>
#include <cmath>
#include <vector>
#include <cuda_runtime.h>
#define CK(x) do{cudaError_t err_=(x); if(err_!=cudaSuccess){printf("CUDA error %s\n",cudaGetErrorString(err_)); return 1;}}while(0)

// grid: (ceil(V/256), batch). One thread per vocab entry; coalesced loads of logits.
__global__ void apply_mask(float* logits, const uint32_t* mask, int V, int words_per_row) {
    int b = blockIdx.y;
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= V) return;
    uint32_t w = mask[(size_t)b * words_per_row + (v >> 5)];   // 32 tokens share a word
    bool allowed = (w >> (v & 31)) & 1u;
    if (!allowed) logits[(size_t)b * V + v] = -INFINITY;
}

int main() {
    const int B = 4, V = 128256;                       // vocab size is illustrative
    const int W = (V + 31) / 32;
    std::vector<float> h(B * (size_t)V); std::vector<uint32_t> m(B * (size_t)W, 0);
    for (size_t i = 0; i < h.size(); ++i) h[i] = (float)(i % 17) * 0.1f;
    for (int b = 0; b < B; ++b)                        // allow every 7th token
        for (int v = 0; v < V; v += 7) m[(size_t)b * W + v / 32] |= 1u << (v % 32);
    float* dl; uint32_t* dm;
    CK(cudaMalloc(&dl, h.size() * 4)); CK(cudaMalloc(&dm, m.size() * 4));
    CK(cudaMemcpy(dl, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dm, m.data(), m.size() * 4, cudaMemcpyHostToDevice));
    dim3 grid((V + 255) / 256, B);
    apply_mask<<<grid, 256>>>(dl, dm, V, W);
    CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
    std::vector<float> o(h.size());
    CK(cudaMemcpy(o.data(), dl, o.size() * 4, cudaMemcpyDeviceToHost));
    int bad = 0;
    for (int b = 0; b < B; ++b) for (int v = 0; v < V; ++v) {
        float e = (v % 7 == 0) ? h[(size_t)b * V + v] : -INFINITY;
        if (o[(size_t)b * V + v] != e) ++bad;
    }
    printf(bad ? "FAIL (%d)\n" : "PASS\n", bad);
    cudaFree(dl); cudaFree(dm); return bad != 0;
}
