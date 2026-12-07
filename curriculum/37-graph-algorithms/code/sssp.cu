// sssp.cu -- single-source shortest paths with positive integer weights.
// GPU: frontier-based parallel Bellman-Ford (a.k.a. "worklist relaxation"),
//      warp per frontier vertex, atomicMin to relax, per-vertex flag to dedupe pushes.
// CPU reference: Dijkstra with a binary heap.
//
// NOT compiled or run by the author (no nvcc available).
// Build: nvcc -O2 -std=c++17 -o sssp sssp.cu
// Run  : ./sssp --tiny   |   ./sssp [n=500000] [avg_deg=8] [skew=1.0] [src=0]
#include <string>
#include "graph_common.h"

__global__ void relax_warp(const int* row, const int* col, const int* w, int* dist,
                           int* flag, const int* fin, int fsize, int* fout,
                           int* fout_n) {
  int gw = (int)(((long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5);
  int lane = threadIdx.x & 31;
  if (gw >= fsize) return;
  int u = fin[gw];
  if (lane == 0) flag[u] = 0;  // u is being processed: it may be queued again if lowered
  __threadfence();             // order the flag clear before the dist[u] read below
  __syncwarp();
  // volatile read: dist[u] may be lowered concurrently by another warp; either value is
  // fine (if lowered later, u was re-queued by that warp).
  int du = *((volatile int*)&dist[u]);
  for (int e = row[u] + lane; e < row[u + 1]; e += 32) {
    int v = col[e];
    int nd = du + w[e];                 // no overflow: du < INF_DIST, w <= small
    if (nd < dist[v]) {                 // cheap filter before the atomic
      int old = atomicMin(&dist[v], nd);
      if (nd < old) {                   // we strictly improved v
        __threadfence();                // publish the new dist[v] before touching flag[v]; else a
                                        // popper that sees flag==1 (no re-queue) may read stale dist
        if (atomicExch(&flag[v], 1) == 0) {   // first improver this round queues it
          fout[atomicAdd(fout_n, 1)] = v;
        }
      }
    }
  }
}

int main(int argc, char** argv) {
  bool tiny = (argc > 1 && std::string(argv[1]) == "--tiny");
  CSR g;
  int src = 0;
  if (tiny) {
    g = build_csr(6, tiny_edges(false), true, false);
  } else {
    int n = argc > 1 ? atoi(argv[1]) : 500000;
    double avg = argc > 2 ? atof(argv[2]) : 8.0;
    double skew = argc > 3 ? atof(argv[3]) : 1.0;
    src = argc > 4 ? atoi(argv[4]) : 0;
    g = build_csr(n, gen_edges(n, (long long)(n * avg / 2), skew), true, false);
  }
  print_degree_stats(g);
  const int n = g.n;
  std::vector<int> ref = cpu_dijkstra(g, src);

  int *row, *col, *w, *dist, *flag, *qa, *qb, *cnt;
  CUDA_CHECK(cudaMalloc(&row, (n + 1) * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&col, g.m * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&w, g.m * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&dist, n * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&flag, n * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&qa, n * sizeof(int)));  // dedupe flag => <= n entries per round
  CUDA_CHECK(cudaMalloc(&qb, n * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&cnt, sizeof(int)));
  CUDA_CHECK(cudaMemcpy(row, g.row.data(), (n + 1) * sizeof(int), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(col, g.col.data(), g.m * sizeof(int), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(w, g.w.data(), g.m * sizeof(int), cudaMemcpyHostToDevice));
  std::vector<int> d0(n, INF_DIST), f0(n, 0);
  d0[src] = 0;
  f0[src] = 1;
  CUDA_CHECK(cudaMemcpy(dist, d0.data(), n * sizeof(int), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(flag, f0.data(), n * sizeof(int), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(qa, &src, sizeof(int), cudaMemcpyHostToDevice));

  int *cur = qa, *nxt = qb, fsize = 1, rounds = 0;
  long long pops = 0;
  GpuTimer t;
  t.start();
  while (fsize > 0) {
    CUDA_CHECK(cudaMemset(cnt, 0, sizeof(int)));
    long long threads = (long long)fsize * 32;
    relax_warp<<<(int)((threads + 255) / 256), 256>>>(row, col, w, dist, flag, cur,
                                                      fsize, nxt, cnt);
    CUDA_CHECK(cudaGetLastError());
    int next = 0;
    CUDA_CHECK(cudaMemcpy(&next, cnt, sizeof(int), cudaMemcpyDeviceToHost));
    if (tiny) printf("round %d: processed %d vertices, next frontier size %d\n", rounds,
                     fsize, next);
    pops += fsize;
    std::swap(cur, nxt);
    fsize = next;
    ++rounds;
  }
  float ms = t.stop();
  std::vector<int> out(n);
  CUDA_CHECK(cudaMemcpy(out.data(), dist, n * sizeof(int), cudaMemcpyDeviceToHost));
  printf("rounds=%d  vertex-pops=%lld (n=%d; pops/n>1 means re-relaxation)  %.3f ms  %s\n",
         rounds, pops, n, ms, out == ref ? "PASS" : "FAIL");
  if (tiny) {
    printf("dist:");
    for (int x : out) printf(" %d", x);
    printf("\n");
  }
  return 0;
}
