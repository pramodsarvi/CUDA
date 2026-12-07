// bfs.cu -- level-synchronous BFS on the GPU, four variants:
//   mode 0: top-down, thread-per-frontier-vertex
//   mode 1: top-down, warp-per-frontier-vertex   (warp-centric mapping)
//   mode 2: bottom-up only
//   mode 3: direction-optimising hybrid (Beamer): top-down(warp) <-> bottom-up
//
// NOT compiled or run by the author (no nvcc was available). Treat as a careful
// draft; fix any typos the compiler finds and tell the course maintainer.
//
// Build: nvcc -O2 -std=c++17 -o bfs bfs.cu
// Run  : ./bfs --tiny                 (6-vertex graph from the README, per-level trace)
//        ./bfs [n=1000000] [avg_deg=8] [skew=1.0] [src=0]
//        skew=1.0 uniform degrees; skew=3.0 hub-heavy (compare modes 0 and 1!)
// Bottom-up needs an UNDIRECTED graph (in-neighbours == out-neighbours); we symmetrize.
#include <string>
#include "graph_common.h"

// ---------------------------------------------------------------- kernels
// Top-down, one thread per frontier vertex. Divergent + imbalanced on skewed graphs:
// a thread whose vertex has degree 100000 keeps its whole warp waiting.
__global__ void td_thread(const int* row, const int* col, int* dist, const int* fin,
                          int fsize, int* fout, int* fout_n, int* mf_out, int level) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= fsize) return;
  int u = fin[i];
  for (int e = row[u]; e < row[u + 1]; ++e) {
    int v = col[e];
    // cheap read first (avoids atomics on already-visited vertices), CAS decides the winner
    if (dist[v] == -1 && atomicCAS(&dist[v], -1, level + 1) == -1) {
      int p = atomicAdd(fout_n, 1);
      fout[p] = v;
      atomicAdd(mf_out, row[v + 1] - row[v]);  // sum of degrees of NEXT frontier
    }
  }
}

// Top-down, one WARP per frontier vertex: the 32 lanes stride through u's adjacency
// list, so neighbouring lanes read neighbouring col[] entries (coalesced) and a hub's
// list is shared by 32 lanes instead of serialising on one.
__global__ void td_warp(const int* row, const int* col, int* dist, const int* fin,
                        int fsize, int* fout, int* fout_n, int* mf_out, int level) {
  int gw = (int)(((long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5);  // global warp id (64-bit math: no overflow for n > 67M)
  int lane = threadIdx.x & 31;
  if (gw >= fsize) return;  // whole warp exits together
  int u = fin[gw];
  for (int e = row[u] + lane; e < row[u + 1]; e += 32) {
    int v = col[e];
    if (dist[v] == -1 && atomicCAS(&dist[v], -1, level + 1) == -1) {
      int p = atomicAdd(fout_n, 1);
      fout[p] = v;
      atomicAdd(mf_out, row[v + 1] - row[v]);
    }
  }
}

// Bottom-up: every UNVISITED vertex looks for ANY neighbour on the current frontier
// (dist == level). First hit -> adopt it as parent and stop (early exit = the win).
// No atomics needed to claim v: only v's own thread writes dist[v].
__global__ void bottom_up(const int* row, const int* col, int* dist, int n, int level,
                          int* nf_out, int* mf_out, unsigned long long* examined) {
  int v = blockIdx.x * blockDim.x + threadIdx.x;
  if (v >= n || dist[v] != -1) return;
  unsigned long long looked = 0;
  for (int e = row[v]; e < row[v + 1]; ++e) {
    ++looked;
    if (dist[col[e]] == level) {  // a neighbour is on the frontier
      dist[v] = level + 1;
      atomicAdd(nf_out, 1);
      atomicAdd(mf_out, row[v + 1] - row[v]);
      break;
    }
  }
  atomicAdd(examined, looked);
}

// Build an explicit queue of vertices with dist == level (needed when we switch
// from bottom-up back to top-down, because bottom-up never builds a queue).
__global__ void gather_level(const int* dist, int n, int level, int* q, int* qn) {
  int v = blockIdx.x * blockDim.x + threadIdx.x;
  if (v < n && dist[v] == level) q[atomicAdd(qn, 1)] = v;
}

// ---------------------------------------------------------------- host driver
struct Dev {
  int *row, *col, *dist, *qa, *qb, *cnt;  // cnt[0]=next size, cnt[1]=next sum-degree
  unsigned long long* exam;
};

static std::vector<int> run_bfs(const CSR& g, int src, int mode, float* ms_out,
                                bool verbose) {
  const int n = g.n;
  const double ALPHA = 14.0, BETA = 24.0;  // thresholds suggested by Beamer et al.
  Dev d;
  CUDA_CHECK(cudaMalloc(&d.row, (n + 1) * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d.col, g.m * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d.dist, n * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d.qa, n * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d.qb, n * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d.cnt, 2 * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d.exam, sizeof(unsigned long long)));
  CUDA_CHECK(cudaMemcpy(d.row, g.row.data(), (n + 1) * sizeof(int), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d.col, g.col.data(), g.m * sizeof(int), cudaMemcpyHostToDevice));

  std::vector<int> init(n, -1);
  init[src] = 0;
  CUDA_CHECK(cudaMemcpy(d.dist, init.data(), n * sizeof(int), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d.qa, &src, sizeof(int), cudaMemcpyHostToDevice));

  int *cur = d.qa, *nxt = d.qb;
  int level = 0, fsize = 1;
  long long mf = g.deg(src);   // edges leaving the frontier
  long long mu = g.m;          // edges not yet "consumed" by a frontier
  bool bu = (mode == 2);
  GpuTimer t;
  t.start();
  while (fsize > 0) {
    if (mode == 3) {
      if (!bu && (double)mf > (double)mu / ALPHA) {
        bu = true;                                   // frontier touches many edges: flip
      } else if (bu && (double)fsize < (double)n / BETA) {
        bu = false;                                  // frontier tiny again: flip back
        CUDA_CHECK(cudaMemset(d.cnt, 0, 2 * sizeof(int)));
        gather_level<<<(n + 255) / 256, 256>>>(d.dist, n, level, cur, d.cnt);
      }
    }
    CUDA_CHECK(cudaMemset(d.cnt, 0, 2 * sizeof(int)));
    CUDA_CHECK(cudaMemset(d.exam, 0, sizeof(unsigned long long)));
    if (bu) {
      bottom_up<<<(n + 255) / 256, 256>>>(d.row, d.col, d.dist, n, level, d.cnt,
                                          d.cnt + 1, d.exam);
    } else if (mode == 0) {
      td_thread<<<(fsize + 255) / 256, 256>>>(d.row, d.col, d.dist, cur, fsize, nxt,
                                              d.cnt, d.cnt + 1, level);
    } else {  // modes 1 and 3 (top-down half): warp per vertex
      long long threads = (long long)fsize * 32;
      td_warp<<<(int)((threads + 255) / 256), 256>>>(d.row, d.col, d.dist, cur, fsize,
                                                     nxt, d.cnt, d.cnt + 1, level);
    }
    CUDA_CHECK(cudaGetLastError());
    int h[2];
    unsigned long long ex = 0;
    CUDA_CHECK(cudaMemcpy(h, d.cnt, 2 * sizeof(int), cudaMemcpyDeviceToHost));  // syncs
    CUDA_CHECK(cudaMemcpy(&ex, d.exam, sizeof(ex), cudaMemcpyDeviceToHost));
    if (verbose)
      printf("level %d: %-9s frontier=%d  edges leaving frontier=%lld  -> next=%d%s\n",
             level, bu ? "bottom-up" : "top-down", fsize, mf, h[0],
             bu ? "" : "");
    (void)ex;
    mu -= mf;
    std::swap(cur, nxt);
    fsize = h[0];
    mf = h[1];
    ++level;
  }
  *ms_out = t.stop();
  std::vector<int> dist(n);
  CUDA_CHECK(cudaMemcpy(dist.data(), d.dist, n * sizeof(int), cudaMemcpyDeviceToHost));
  cudaFree(d.row); cudaFree(d.col); cudaFree(d.dist); cudaFree(d.qa); cudaFree(d.qb);
  cudaFree(d.cnt); cudaFree(d.exam);
  return dist;
}

int main(int argc, char** argv) {
  bool tiny = (argc > 1 && std::string(argv[1]) == "--tiny");
  CSR g;
  int src = 0;
  if (tiny) {
    g = build_csr(6, tiny_edges(false), true, false);
  } else {
    int n = argc > 1 ? atoi(argv[1]) : 1000000;
    double avg = argc > 2 ? atof(argv[2]) : 8.0;
    double skew = argc > 3 ? atof(argv[3]) : 1.0;
    src = argc > 4 ? atoi(argv[4]) : 0;
    g = build_csr(n, gen_edges(n, (long long)(n * avg / 2), skew), true, false);
  }
  print_degree_stats(g);
  std::vector<int> ref = cpu_bfs(g, src);
  const char* names[4] = {"top-down thread/vertex", "top-down warp/vertex",
                          "bottom-up only", "hybrid (direction-optimising)"};
  for (int mode = 0; mode < 4; ++mode) {
    float ms = 0;
    std::vector<int> d = run_bfs(g, src, mode, &ms, tiny && mode == 3);
    bool ok = (d == ref);
    printf("%-30s %8.3f ms   %s\n", names[mode], ms, ok ? "PASS" : "FAIL");
    if (tiny && mode == 3) {
      printf("dist:");
      for (int v : d) printf(" %d", v);
      printf("\n");
    }
  }
  return 0;
}
