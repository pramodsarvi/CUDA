// graph_common.h -- shared helpers for the module-37 graph examples.
// NOT compiled/tested by the author (no nvcc available when written). Read the
// README "Honesty" section. Every .cu file in this folder includes this header,
// so keep all files in the same directory.
//
// Contents: CUDA_CHECK, GpuTimer, edge generator (with degree skew), CSR builder,
// the 6/8-vertex hand-traced "tiny" graph, and CPU reference algorithms.
#pragma once
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <numeric>
#include <queue>
#include <utility>
#include <vector>

#define CUDA_CHECK(x)                                                         \
  do {                                                                        \
    cudaError_t err_ = (x);                                                   \
    if (err_ != cudaSuccess) {                                                \
      fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(err_),   \
              __FILE__, __LINE__);                                            \
      exit(1);                                                                \
    }                                                                         \
  } while (0)

struct GpuTimer {
  cudaEvent_t a, b;
  GpuTimer() { cudaEventCreate(&a); cudaEventCreate(&b); }
  ~GpuTimer() { cudaEventDestroy(a); cudaEventDestroy(b); }
  void start() { cudaEventRecord(a); }
  float stop() {  // milliseconds
    cudaEventRecord(b);
    cudaEventSynchronize(b);
    float ms = 0;
    cudaEventElapsedTime(&ms, a, b);
    return ms;
  }
};

struct Edge { int u, v, w; };

// ---------------------------------------------------------------- generator
static inline uint64_t rng_next(uint64_t& s) {  // xorshift64*
  s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
  return s * 2685821657736338717ULL;
}
static inline double rng_unit(uint64_t& s) {  // in [0,1)
  return (rng_next(s) >> 11) * (1.0 / 9007199254740992.0);
}

// m random edges. Source uniform. Target = floor(n * U^skew):
//   skew = 1.0 -> uniform targets (all degrees about equal, "Erdos-Renyi like")
//   skew = 3.0 -> targets pile up on low vertex ids (a few huge hubs, long tail)
// Weights are 1..16 (positive, needed by SSSP). Self loops are skipped.
static inline std::vector<Edge> gen_edges(int n, long long m, double skew,
                                          uint64_t seed = 12345) {
  uint64_t s = seed * 0x9E3779B97F4A7C15ULL + 1;
  std::vector<Edge> e;
  e.reserve(m);
  for (long long i = 0; i < m; ++i) {
    int u = (int)(rng_unit(s) * n);
    int v = (int)(std::pow(rng_unit(s), skew) * n);
    if (u >= n) u = n - 1;
    if (v >= n) v = n - 1;
    if (u == v) continue;
    e.push_back({u, v, 1 + (int)(rng_next(s) % 16)});
  }
  return e;
}

// ---------------------------------------------------------------- CSR
// row[v]..row[v+1] indexes into col[] / w[]: the neighbours of v.
struct CSR {
  int n = 0;
  int m = 0;  // number of stored (directed) entries = col.size()
  std::vector<int> row, col, w;
  int deg(int v) const { return row[v + 1] - row[v]; }
};

// symmetrize: store both (u,v) and (v,u)  (undirected graph).
// transpose : store (v,u) instead of (u,v) (gives IN-edges of every vertex).
static inline CSR build_csr(int n, const std::vector<Edge>& edges, bool symmetrize,
                            bool transpose) {
  std::vector<Edge> E;
  E.reserve(edges.size() * (symmetrize ? 2 : 1));
  for (const Edge& x : edges) {
    if (x.u == x.v) continue;
    Edge a = x;
    if (transpose) std::swap(a.u, a.v);
    E.push_back(a);
    if (symmetrize) E.push_back({a.v, a.u, a.w});
  }
  CSR g;
  g.n = n;
  g.row.assign(n + 1, 0);
  for (const Edge& x : E) g.row[x.u + 1]++;
  for (int i = 0; i < n; ++i) g.row[i + 1] += g.row[i];  // exclusive scan
  g.m = (int)E.size();
  g.col.resize(g.m);
  g.w.resize(g.m);
  std::vector<int> pos(g.row.begin(), g.row.end() - 1);
  for (const Edge& x : E) {
    int p = pos[x.u]++;
    g.col[p] = x.v;
    g.w[p] = x.w;
  }
  return g;
}

static inline void print_degree_stats(const CSR& g) {
  int mx = 0;
  for (int v = 0; v < g.n; ++v) mx = std::max(mx, g.deg(v));
  printf("graph: n=%d  stored edges m=%d  avg deg=%.2f  max deg=%d\n", g.n, g.m,
         g.n ? (double)g.m / g.n : 0.0, mx);
}

// The hand-traced tiny graph from the README (undirected, weighted).
//   0-1 (4)  0-2 (1)  1-3 (1)  2-3 (5)  3-4 (2)  4-5 (3)
// with_extra adds a second component  6-7 (1)  (used by connected components).
static inline std::vector<Edge> tiny_edges(bool with_extra) {
  std::vector<Edge> e = {{0, 1, 4}, {0, 2, 1}, {1, 3, 1},
                         {2, 3, 5}, {3, 4, 2}, {4, 5, 3}};
  if (with_extra) e.push_back({6, 7, 1});
  return e;
}

// ---------------------------------------------------------------- CPU references
static inline std::vector<int> cpu_bfs(const CSR& g, int src) {
  std::vector<int> dist(g.n, -1);
  std::queue<int> q;
  dist[src] = 0;
  q.push(src);
  while (!q.empty()) {
    int u = q.front(); q.pop();
    for (int e = g.row[u]; e < g.row[u + 1]; ++e) {
      int v = g.col[e];
      if (dist[v] < 0) { dist[v] = dist[u] + 1; q.push(v); }
    }
  }
  return dist;
}

static const int INF_DIST = 0x3fffffff;

static inline std::vector<int> cpu_dijkstra(const CSR& g, int src) {
  std::vector<int> d(g.n, INF_DIST);
  typedef std::pair<int, int> P;
  std::priority_queue<P, std::vector<P>, std::greater<P> > pq;
  d[src] = 0;
  pq.push({0, src});
  while (!pq.empty()) {
    P t = pq.top(); pq.pop();
    int u = t.second;
    if (t.first > d[u]) continue;  // stale entry
    for (int e = g.row[u]; e < g.row[u + 1]; ++e) {
      int v = g.col[e], nd = d[u] + g.w[e];
      if (nd < d[v]) { d[v] = nd; pq.push({nd, v}); }
    }
  }
  return d;
}

// Connected components via union-find; label of a component = its smallest vertex id.
static inline std::vector<int> cpu_cc(const CSR& g) {
  std::vector<int> p(g.n);
  std::iota(p.begin(), p.end(), 0);
  struct F { static int find(std::vector<int>& p, int x) {
    while (p[x] != x) { p[x] = p[p[x]]; x = p[x]; } return x; } };
  for (int u = 0; u < g.n; ++u)
    for (int e = g.row[u]; e < g.row[u + 1]; ++e) {
      int a = F::find(p, u), b = F::find(p, g.col[e]);
      if (a != b) p[std::max(a, b)] = std::min(a, b);  // smaller id becomes root
    }
  std::vector<int> label(g.n);
  for (int v = 0; v < g.n; ++v) label[v] = F::find(p, v);
  return label;  // root is always the minimum id because we hook max under min
}

// PageRank, pull form. gin = IN-edge CSR (transpose). outdeg[u] = out-degree.
// Dangling vertices (outdeg 0) spread their rank uniformly.
static inline std::vector<double> cpu_pagerank(const CSR& gin,
                                               const std::vector<int>& outdeg,
                                               double d, int iters) {
  int n = gin.n;
  std::vector<double> r(n, 1.0 / n), rn(n);
  for (int it = 0; it < iters; ++it) {
    double dang = 0;
    for (int u = 0; u < n; ++u) if (outdeg[u] == 0) dang += r[u];
    for (int v = 0; v < n; ++v) {
      double s = 0;
      for (int e = gin.row[v]; e < gin.row[v + 1]; ++e) {
        int u = gin.col[e];
        s += r[u] / outdeg[u];
      }
      rn[v] = (1.0 - d) / n + d * (s + dang / n);
    }
    r.swap(rn);
  }
  return r;
}
