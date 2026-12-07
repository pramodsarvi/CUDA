// pagerank.cu -- PageRank as repeated sparse matrix-vector product (SpMV).
//   r_new[v] = (1-d)/N + d * ( sum_{u->v} r[u]/outdeg[u]  +  dangling_mass/N )
// Two GPU SpMV mappings over the IN-edge CSR (the transpose):
//   scalar : one thread per row v        (load-imbalanced on skewed graphs)
//   warp   : one warp per row v + shuffle reduction (warp-centric)
// CPU reference in double precision; GPU in float -> compare with a tolerance.
//
// NOT compiled or run by the author (no nvcc available).
// Build: nvcc -O2 -std=c++17 -o pagerank pagerank.cu
// Run  : ./pagerank --tiny   |   ./pagerank [n=1000000] [avg_deg=8] [skew=1.0] [iters=20]
#include <string>
#include "graph_common.h"

__global__ void make_contrib(const float* r, const int* outdeg, float* c, float* dsum,
                             int n) {
  int u = blockIdx.x * blockDim.x + threadIdx.x;
  if (u >= n) return;
  if (outdeg[u] > 0) c[u] = r[u] / outdeg[u];
  else { c[u] = 0.f; atomicAdd(dsum, r[u]); }  // dangling vertex: its rank is redistributed
}

__global__ void spmv_scalar(const int* in_row, const int* in_col, const float* c,
                            const float* dsum, float* rn, int n, float d) {
  int v = blockIdx.x * blockDim.x + threadIdx.x;
  if (v >= n) return;
  float s = 0.f;
  for (int e = in_row[v]; e < in_row[v + 1]; ++e) s += c[in_col[e]];  // gather
  rn[v] = (1.f - d) / n + d * (s + *dsum / n);
}

__global__ void spmv_warp(const int* in_row, const int* in_col, const float* c,
                          const float* dsum, float* rn, int n, float d) {
  int v = (int)(((long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5);
  int lane = threadIdx.x & 31;
  if (v >= n) return;  // uniform per warp, so the shuffle below is safe
  float s = 0.f;
  for (int e = in_row[v] + lane; e < in_row[v + 1]; e += 32) s += c[in_col[e]];
  for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
  if (lane == 0) rn[v] = (1.f - d) / n + d * (s + *dsum / n);
}

int main(int argc, char** argv) {
  bool tiny = (argc > 1 && std::string(argv[1]) == "--tiny");
  const float d = 0.85f;
  int n, iters;
  std::vector<Edge> edges;
  if (tiny) {  // 0->1 0->2 1->2 2->0 3->2  (hand-traced in the README)
    n = 4; iters = 2;
    edges = {{0, 1, 1}, {0, 2, 1}, {1, 2, 1}, {2, 0, 1}, {3, 2, 1}};
  } else {
    n = argc > 1 ? atoi(argv[1]) : 1000000;
    double avg = argc > 2 ? atof(argv[2]) : 8.0;
    double skew = argc > 3 ? atof(argv[3]) : 1.0;
    iters = argc > 4 ? atoi(argv[4]) : 20;
    edges = gen_edges(n, (long long)(n * avg), skew);  // DIRECTED, no symmetrize
  }
  CSR gin = build_csr(n, edges, false, true);  // transpose: row v lists in-neighbours
  print_degree_stats(gin);
  std::vector<int> outdeg(n, 0);
  for (const Edge& e : edges) if (e.u != e.v) outdeg[e.u]++;
  std::vector<double> ref = cpu_pagerank(gin, outdeg, d, iters);

  int *in_row, *in_col, *od;
  float *ra, *rb, *c, *dsum;
  CUDA_CHECK(cudaMalloc(&in_row, (n + 1) * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&in_col, gin.m * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&od, n * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&ra, n * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&rb, n * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&c, n * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&dsum, sizeof(float)));
  CUDA_CHECK(cudaMemcpy(in_row, gin.row.data(), (n + 1) * sizeof(int), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(in_col, gin.col.data(), gin.m * sizeof(int), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(od, outdeg.data(), n * sizeof(int), cudaMemcpyHostToDevice));

  for (int variant = 0; variant < 2; ++variant) {
    std::vector<float> init(n, 1.0f / n);
    CUDA_CHECK(cudaMemcpy(ra, init.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    float *cur = ra, *nxt = rb;
    GpuTimer t;
    t.start();
    for (int it = 0; it < iters; ++it) {
      CUDA_CHECK(cudaMemset(dsum, 0, sizeof(float)));
      make_contrib<<<(n + 255) / 256, 256>>>(cur, od, c, dsum, n);
      if (variant == 0)
        spmv_scalar<<<(n + 255) / 256, 256>>>(in_row, in_col, c, dsum, nxt, n, d);
      else
        spmv_warp<<<(int)(((long long)n * 32 + 255) / 256), 256>>>(in_row, in_col, c, dsum,
                                                                   nxt, n, d);
      std::swap(cur, nxt);
    }
    float ms = t.stop();
    CUDA_CHECK(cudaGetLastError());
    std::vector<float> out(n);
    CUDA_CHECK(cudaMemcpy(out.data(), cur, n * sizeof(float), cudaMemcpyDeviceToHost));
    double maxerr = 0, sum = 0;
    for (int v = 0; v < n; ++v) {
      maxerr = std::max(maxerr, std::fabs((double)out[v] - ref[v]) * n);  // error in units of 1/N
      sum += out[v];
    }
    printf("%-14s %d iters  %8.3f ms  sum(r)=%.5f  max|err|*N=%.2e  %s\n",
           variant == 0 ? "scalar(row/thr)" : "warp(row/warp)", iters, ms, sum, maxerr,
           maxerr < 1e-2 ? "PASS" : "FAIL");
    if (tiny) {
      printf("r:");
      for (float x : out) printf(" %.7f", x);
      printf("\n");
    }
  }
  return 0;
}
