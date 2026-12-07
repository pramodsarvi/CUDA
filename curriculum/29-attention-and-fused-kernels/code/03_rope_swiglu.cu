// 03_rope_swiglu.cu -- rotary embeddings (RoPE, "rotate-half" layout) and a fused SwiGLU activation
// Build: nvcc -O3 -arch=native -o rope_swiglu 03_rope_swiglu.cu
// Run:   ./rope_swiglu
// STATUS: verified on GPU (RTX 4070, CUDA 13.0). Expected: errors ~1e-5 (RoPE: float angles up to ~500 rad vs double reference) / ~1e-6 (SwiGLU) and the "norm preserved" check ~1e-6 (rotation keeps length).
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <cuda_runtime.h>
#define CK(x) do{cudaError_t err_=(x); if(err_!=cudaSuccess){printf("CUDA error %s at %s:%d\n",cudaGetErrorString(err_),__FILE__,__LINE__);exit(1);}}while(0)

// RoPE, "rotate-half" (GPT-NeoX / Llama-HF style): element i is paired with element i + D/2.
//   freq_i = base^(-2i/D),  angle = pos * freq_i
//   x'[i]       = x[i]*cos - x[i+D/2]*sin
//   x'[i+D/2]   = x[i+D/2]*cos + x[i]*sin
// NOTE: other libraries pair (2i, 2i+1) ("interleaved"). Using the wrong layout silently gives wrong results.
// Layout: x[token][head][D]. In-place. One thread per (token, head, i).
__global__ void rope_inplace(float* x, const int* pos, int tokens, int heads, int D, float base) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int half = D / 2;
    int total = tokens * heads * half;
    if (idx >= total) return;
    int i = idx % half;
    int th = idx / half;                    // token*heads + head
    int t = th / heads;
    float freq = powf(base, -2.f * i / D);
    float ang = pos[t] * freq;
    float c = cosf(ang), s = sinf(ang);     // sincosf is a possible micro-optimisation
    float* p = x + (size_t)th * D;
    float a = p[i], b = p[i + half];
    p[i]        = a * c - b * s;
    p[i + half] = b * c + a * s;
}

// SwiGLU MLP activation:  out = silu(gate) * up,  silu(g) = g * sigmoid(g).
// Fusing avoids writing/reading the silu(gate) intermediate; see README lesson 5.
// Input layout: gate_up[row][2*I]  (first I = gate, next I = up) as produced by one fused GEMM.
__global__ void swiglu(const float* gate_up, float* out, int rows, int I) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)rows * I) return;
    size_t r = idx / I; int c = idx % I;
    float g = gate_up[r * 2 * I + c];
    float u = gate_up[r * 2 * I + I + c];
    out[idx] = (g / (1.f + expf(-g))) * u;
}

int main() {
    const int T = 64, H = 8, D = 128; const float base = 10000.f;
    size_t n = (size_t)T * H * D;
    std::vector<float> x(n), ref(n), y(n); std::vector<int> pos(T);
    srand(3);
    for (auto& v : x) v = (float)rand() / RAND_MAX - 0.5f;
    for (int t = 0; t < T; t++) pos[t] = 100 + 7 * t;
    for (int t = 0; t < T; t++) for (int h = 0; h < H; h++) for (int i = 0; i < D/2; i++) {
        double ang = pos[t] * pow((double)base, -2.0 * i / D);
        size_t o = ((size_t)t*H + h) * D;
        ref[o+i]     = (float)(x[o+i] * cos(ang) - x[o+i+D/2] * sin(ang));
        ref[o+i+D/2] = (float)(x[o+i+D/2] * cos(ang) + x[o+i] * sin(ang));
    }
    float* dx; int* dp;
    CK(cudaMalloc(&dx, n*4)); CK(cudaMalloc(&dp, T*4));
    CK(cudaMemcpy(dx, x.data(), n*4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dp, pos.data(), T*4, cudaMemcpyHostToDevice));
    int total = T * H * (D/2);
    rope_inplace<<<(total + 255)/256, 256>>>(dx, dp, T, H, D, base);
    CK(cudaGetLastError());
    CK(cudaMemcpy(y.data(), dx, n*4, cudaMemcpyDeviceToHost));
    double e = 0, n0 = 0, n1 = 0;
    for (size_t i = 0; i < n; i++) { e = fmax(e, fabs(y[i]-ref[i])); n0 += (double)x[i]*x[i]; n1 += (double)y[i]*y[i]; }
    printf("rope   max abs err = %.3e\n", e);
    printf("rope   norm before/after relative diff = %.3e (rotation preserves length)\n", fabs(n0-n1)/n0);
    cudaFree(dx); cudaFree(dp);

    const int R = 256, I = 2048;
    std::vector<float> gu((size_t)R*2*I), o((size_t)R*I), orf((size_t)R*I);
    for (auto& v : gu) v = 6.f * ((float)rand() / RAND_MAX - 0.5f);
    for (int r = 0; r < R; r++) for (int c = 0; c < I; c++) {
        double g = gu[(size_t)r*2*I+c], u = gu[(size_t)r*2*I+I+c];
        orf[(size_t)r*I+c] = (float)(g / (1.0 + exp(-g)) * u);
    }
    float *dg, *dout;
    CK(cudaMalloc(&dg, gu.size()*4)); CK(cudaMalloc(&dout, o.size()*4));
    CK(cudaMemcpy(dg, gu.data(), gu.size()*4, cudaMemcpyHostToDevice));
    size_t tot = (size_t)R * I;
    swiglu<<<(unsigned)((tot + 255)/256), 256>>>(dg, dout, R, I);
    CK(cudaGetLastError());
    CK(cudaMemcpy(o.data(), dout, o.size()*4, cudaMemcpyDeviceToHost));
    e = 0; for (size_t i = 0; i < o.size(); i++) e = fmax(e, fabs(o[i]-orf[i]));
    printf("swiglu max abs err = %.3e\n", e);
    cudaFree(dg); cudaFree(dout);
    return 0;
}
