// sampling.cu -- temperature + top-k + top-p sampling, one block per row (sequence).
// NOT COMPILED/RUN by the author (no nvcc available when written). Please compile and check.
// Build: nvcc -O2 -std=c++14 -o sampling sampling.cu
// Run:   ./sampling
// Design: (1) scale logits by 1/T. (2) K rounds of block-wide argmax give the top-K candidates in
// DESCENDING order (K small, e.g. 8-50) -- cheap vs. sorting the whole vocabulary.
// (3) block-reduce the full-vocab denominator Z = sum exp(l - lmax) so candidate probabilities are
// true probabilities. (4) thread 0 walks candidates, keeps while cumulative prob < top_p (always at
// least 1), renormalises, and inverts the CDF with a caller-supplied uniform u in [0,1) (so GPU and
// CPU are deterministic and comparable). NOTE: top-p is applied inside the top-K set (common
// practical approximation). Ties: lowest index wins, in both GPU and CPU.
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <cuda_runtime.h>
#define T 256
#define KMAX 32
#define CK(x) do{cudaError_t err_=(x); if(err_!=cudaSuccess){printf("CUDA %s @%d\n",cudaGetErrorString(err_),__LINE__);exit(1);}}while(0)

__global__ void sample_kernel(const float* logits, const float* u, int* out, int V, float invT, int K, float top_p) {
    __shared__ float sv[T]; __shared__ int si[T];
    __shared__ float cand_l[KMAX]; __shared__ int cand_i[KMAX];
    const float* x = logits + (size_t)blockIdx.x * V;
    int t = threadIdx.x;
    if (K > KMAX) K = KMAX;                                // host must also keep K <= KMAX and K <= V
    for (int r = 0; r < K; ++r) {
        // Round r selects the max element strictly "after" the previous pick in the order
        // (value descending, index ascending): O(1) eligibility test, no scan of earlier picks.
        float pv = (r > 0) ? cand_l[r - 1] : 0.f; int pi = (r > 0) ? cand_i[r - 1] : -1;
        float bv = -INFINITY; int bi = 0x7fffffff;
        for (int i = t; i < V; i += T) {
            float v = x[i] * invT;
            bool ok = (r == 0) || (v < pv) || (v == pv && i > pi);
            if (ok && (v > bv)) { bv = v; bi = i; }        // strided scan visits ascending i -> first max kept
        }
        sv[t] = bv; si[t] = bi; __syncthreads();
        for (int s = T / 2; s > 0; s >>= 1) {
            if (t < s) {
                float ov = sv[t + s]; int oi = si[t + s];
                if (ov > sv[t] || (ov == sv[t] && oi < si[t])) { sv[t] = ov; si[t] = oi; }
            }
            __syncthreads();
        }
        if (t == 0) { cand_l[r] = sv[0]; cand_i[r] = si[0]; }
        __syncthreads();
    }
    float lmax = cand_l[0];
    float z = 0.f;
    for (int i = t; i < V; i += T) z += expf(x[i] * invT - lmax);
    sv[t] = z; __syncthreads();
    for (int s = T / 2; s > 0; s >>= 1) { if (t < s) sv[t] += sv[t + s]; __syncthreads(); }
    if (t == 0) {
        float Z = sv[0], cum = 0.f; int keep = 0; float pk[KMAX];
        for (int r = 0; r < K; ++r) { pk[r] = expf(cand_l[r] - lmax) / Z; cum += pk[r]; ++keep; if (cum >= top_p) break; }
        float tgt = u[blockIdx.x] * cum, acc = 0.f; int pick = cand_i[keep - 1];
        for (int r = 0; r < keep; ++r) { acc += pk[r]; if (tgt < acc) { pick = cand_i[r]; break; } }
        out[blockIdx.x] = pick;
    }
}

static int cpu_sample(const float* x, float u, int V, float invT, int K, float top_p) {
    std::vector<int> idx(V); for (int i = 0; i < V; ++i) idx[i] = i;
    std::vector<float> l(V); for (int i = 0; i < V; ++i) l[i] = x[i] * invT;
    // selection of top K, ties -> lower index
    std::vector<int> cand;
    std::vector<char> used(V, 0);
    for (int r = 0; r < K; ++r) { int b = -1; for (int i = 0; i < V; ++i) if (!used[i] && (b < 0 || l[i] > l[b])) b = i; used[b] = 1; cand.push_back(b); }
    float lmax = l[cand[0]]; double Z = 0; for (int i = 0; i < V; ++i) Z += exp((double)l[i] - lmax);
    double cum = 0; int keep = 0; std::vector<double> pk;
    for (int r = 0; r < K; ++r) { pk.push_back(exp((double)l[cand[r]] - lmax) / Z); cum += pk[r]; ++keep; if (cum >= top_p) break; }
    double tgt = u * cum, acc = 0; int pick = cand[keep - 1];
    for (int r = 0; r < keep; ++r) { acc += pk[r]; if (tgt < acc) { pick = cand[r]; break; } }
    return pick;
}

int main() {
    const int B = 32, V = 1000, K = 16; const float temp = 0.8f, top_p = 0.9f;
    std::vector<float> L((size_t)B * V), U(B); std::vector<int> out(B);
    srand(3); for (auto& v : L) v = (rand() / (float)RAND_MAX - .5f) * 8.f; for (auto& v : U) v = rand() / (float)RAND_MAX * 0.999f;
    float *dL, *dU; int* dO; CK(cudaMalloc(&dL, L.size()*4)); CK(cudaMalloc(&dU, B*4)); CK(cudaMalloc(&dO, B*4));
    CK(cudaMemcpy(dL, L.data(), L.size()*4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dU, U.data(), B*4, cudaMemcpyHostToDevice));
    sample_kernel<<<B, T>>>(dL, dU, dO, V, 1.f / temp, K, top_p); CK(cudaGetLastError());
    CK(cudaMemcpy(out.data(), dO, B*4, cudaMemcpyDeviceToHost));
    int bad = 0; for (int b = 0; b < B; ++b) if (out[b] != cpu_sample(&L[(size_t)b*V], U[b], V, 1.f / temp, K, top_p)) ++bad;
    printf("mismatches = %d / %d  %s (a rare mismatch can come from float rounding at a CDF boundary)\n", bad, B, bad == 0 ? "PASS" : "CHECK");
    return 0;
}
