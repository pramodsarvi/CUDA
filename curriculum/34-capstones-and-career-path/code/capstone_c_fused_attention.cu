// Capstone C - Fused decode attention with ONLINE softmax (one query token)
// Build: nvcc -O3 -arch=sm_80 capstone_c_fused_attention.cu -o fused_attn
// Run:   ./fused_attn
// Verified on GPU (RTX 4070, CUDA 13.0; see results/). Expected: "max abs err" around
// 1e-6..1e-5 (fp32, different summation order); program prints PASS.
//
// Problem: for each head h:  out = softmax(q . K^T / sqrt(D)) . V
//   q:[H][D]  K,V:[H][T][D]   (D = 128 fixed here)
// Naive = 3 kernels (scores, softmax, weighted sum) writing T scores to HBM.
// Fused = one kernel; scores never leave registers. Online softmax keeps a
// running max m, running denominator l, and running output acc:
//   on new score s:  m' = max(m,s);  l = l*exp(m-m') + exp(s-m');
//                    acc = acc*exp(m-m') + exp(s-m')*v;   m = m'
// Layout: 1 block per head, 4 warps; warp w handles keys t = w, w+4, ...
// Each lane owns 4 of the 128 dims. Warps are merged at the end via smem.
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <cuda_runtime.h>

constexpr int D = 128, WARPS = 4;

__global__ void decode_attn(const float* q, const float* K, const float* V,
                            float* out, int T) {
  int h = blockIdx.x, w = threadIdx.x / 32, lane = threadIdx.x % 32;
  const float* qh = q + h * D;
  const float* Kh = K + (size_t)h * T * D;
  const float* Vh = V + (size_t)h * T * D;
  float qr[4], acc[4] = {0, 0, 0, 0};
  for (int i = 0; i < 4; ++i) qr[i] = qh[lane * 4 + i];
  float m = -INFINITY, l = 0.f;
  const float scale = rsqrtf((float)D);

  for (int t = w; t < T; t += WARPS) {
    float4 kv = *reinterpret_cast<const float4*>(Kh + (size_t)t * D + lane * 4);
    float s = qr[0] * kv.x + qr[1] * kv.y + qr[2] * kv.z + qr[3] * kv.w;
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);  // all lanes get the sum
    s *= scale;
    float mn = fmaxf(m, s);
    float corr = __expf(m - mn);          // m=-inf first time -> exp(-inf)=0, fine
    float p = __expf(s - mn);
    l = l * corr + p;
    float4 vv = *reinterpret_cast<const float4*>(Vh + (size_t)t * D + lane * 4);
    acc[0] = acc[0] * corr + p * vv.x; acc[1] = acc[1] * corr + p * vv.y;
    acc[2] = acc[2] * corr + p * vv.z; acc[3] = acc[3] * corr + p * vv.w;
    m = mn;
  }
  // Merge the 4 warps' partial (m, l, acc).
  __shared__ float sm[WARPS], sl[WARPS], sacc[WARPS][D];
  if (lane == 0) { sm[w] = m; sl[w] = l; }
  for (int i = 0; i < 4; ++i) sacc[w][lane * 4 + i] = acc[i];
  __syncthreads();
  int d = threadIdx.x;                    // 128 threads == D outputs
  float M = -INFINITY;
  for (int j = 0; j < WARPS; ++j) M = fmaxf(M, sm[j]);
  float L = 0.f, A = 0.f;
  for (int j = 0; j < WARPS; ++j) {
    float c = (sm[j] == -INFINITY) ? 0.f : __expf(sm[j] - M);  // warp with no keys
    L += sl[j] * c; A += sacc[j][d] * c;
  }
  out[h * D + d] = A / L;
}

int main() {
  const int H = 8, T = 1000;
  std::vector<float> q(H * D), K((size_t)H * T * D), V((size_t)H * T * D), o(H * D), ref(H * D);
  for (auto& x : q) x = rand() / (float)RAND_MAX - 0.5f;
  for (auto& x : K) x = rand() / (float)RAND_MAX - 0.5f;
  for (auto& x : V) x = rand() / (float)RAND_MAX - 0.5f;
  // CPU reference: plain 3-pass softmax in double.
  for (int h = 0; h < H; ++h) {
    std::vector<double> s(T); double mx = -1e30;
    for (int t = 0; t < T; ++t) {
      double a = 0; for (int d = 0; d < D; ++d) a += q[h*D+d] * K[((size_t)h*T+t)*D+d];
      s[t] = a / sqrt((double)D); mx = fmax(mx, s[t]);
    }
    double den = 0; for (int t = 0; t < T; ++t) { s[t] = exp(s[t] - mx); den += s[t]; }
    for (int d = 0; d < D; ++d) {
      double a = 0; for (int t = 0; t < T; ++t) a += s[t] * V[((size_t)h*T+t)*D+d];
      ref[h*D+d] = (float)(a / den);
    }
  }
  float *dq, *dK, *dV, *dO;
  cudaMalloc(&dq, q.size()*4); cudaMalloc(&dK, K.size()*4);
  cudaMalloc(&dV, V.size()*4); cudaMalloc(&dO, o.size()*4);
  cudaMemcpy(dq, q.data(), q.size()*4, cudaMemcpyHostToDevice);
  cudaMemcpy(dK, K.data(), K.size()*4, cudaMemcpyHostToDevice);
  cudaMemcpy(dV, V.data(), V.size()*4, cudaMemcpyHostToDevice);
  decode_attn<<<H, WARPS * 32>>>(dq, dK, dV, dO, T);
  cudaError_t e = cudaDeviceSynchronize();
  if (e != cudaSuccess) { printf("CUDA error: %s\n", cudaGetErrorString(e)); return 1; }
  cudaMemcpy(o.data(), dO, o.size()*4, cudaMemcpyDeviceToHost);
  double err = 0; for (int i = 0; i < H*D; ++i) err = fmax(err, fabs(o[i] - ref[i]));
  printf("max abs err = %.3e  %s\n", err, err < 1e-4 ? "PASS" : "FAIL");
  // Exercise: only H=8 blocks run -> most SMs idle! Split T across blocks
  // (flash-decoding style) and merge with the same (m,l,acc) rule.
  return 0;
}
