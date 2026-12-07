// cc.cu -- connected components, two GPU algorithms vs a union-find CPU reference.
//   A) label propagation  (thread per vertex, label[v] = min(label of v and neighbours))
//   B) hook + pointer-jumping, edge-parallel, in the spirit of Shiloach-Vishkin
//      (min-label hooking with atomicMin, then compress trees). See README for the
//      differences from the original PRAM algorithm.
// Both converge to label = smallest vertex id in the component, so we compare arrays directly.
//
// NOT compiled or run by the author (no nvcc available).
// Build: nvcc -O2 -std=c++17 -o cc cc.cu
// Run  : ./cc --tiny   |   ./cc [n=1000000] [avg_deg=2.0] [skew=1.0]
//        (avg_deg ~2 makes several components; try a long path to see LP lose: ./cc --path 100000)
#include <string>
#include "graph_common.h"

// ---- A) label propagation (in place / asynchronous: may converge faster than the
//         synchronous hand trace in the README, never slower, same answer)
__global__ void lp_step(const int* row, const int* col, int* label, int n, int* changed) {
  int v = blockIdx.x * blockDim.x + threadIdx.x;
  if (v >= n) return;
  int mine = label[v], m = mine;
  for (int e = row[v]; e < row[v + 1]; ++e) m = min(m, label[col[e]]);
  if (m < mine) {
    label[v] = m;
    *changed = 1;
  }
}

// ---- B) hooking: one thread per DIRECTED edge (src[e] -> col[e]); both directions
//         are stored so each edge is examined from both ends.
__global__ void hook(const int* src, const int* dst, int m, int* parent, int* changed) {
  int e = blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= m) return;
  int pu = parent[src[e]], pv = parent[dst[e]];
  if (pu < pv) {                       // attach the larger label under the smaller
    int old = atomicMin(&parent[pv], pu);
    if (pu < old) *changed = 1;
  }
}
// pointer jumping: parent[v] <- parent[parent[v]]. Repeat until nothing changes;
// afterwards every vertex points directly at its tree root (a "star").
__global__ void jump(int* parent, int n, int* changed) {
  int v = blockIdx.x * blockDim.x + threadIdx.x;
  if (v >= n) return;
  int p = parent[v], pp = parent[p];
  if (pp != p) {
    parent[v] = pp;
    *changed = 1;
  }
}

__global__ void iota_kernel(int* a, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) a[i] = i;
}

static bool fetch_flag(int* d_flag) {  // read + clear a device flag
  int h = 0;
  CUDA_CHECK(cudaMemcpy(&h, d_flag, sizeof(int), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemset(d_flag, 0, sizeof(int)));
  return h != 0;
}

int main(int argc, char** argv) {
  std::string a1 = argc > 1 ? argv[1] : "";
  CSR g;
  if (a1 == "--tiny") {
    g = build_csr(8, tiny_edges(true), true, false);
  } else if (a1 == "--path") {  // worst case for label propagation: diameter n-1
    int n = argc > 2 ? atoi(argv[2]) : 100000;
    std::vector<Edge> e;
    for (int i = n - 1; i > 0; --i) e.push_back({i, i - 1, 1});
    g = build_csr(n, e, true, false);
  } else {
    int n = argc > 1 ? atoi(argv[1]) : 1000000;
    double avg = argc > 2 ? atof(argv[2]) : 2.0;
    double skew = argc > 3 ? atof(argv[3]) : 1.0;
    g = build_csr(n, gen_edges(n, (long long)(n * avg / 2), skew), true, false);
  }
  print_degree_stats(g);
  const int n = g.n, m = g.m;
  std::vector<int> ref = cpu_cc(g);

  std::vector<int> hsrc(m);  // expand row_ptr into a per-edge source id (COO "src")
  for (int u = 0; u < n; ++u)
    for (int e = g.row[u]; e < g.row[u + 1]; ++e) hsrc[e] = u;

  int *row, *col, *src, *lab, *par, *flag;
  CUDA_CHECK(cudaMalloc(&row, (n + 1) * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&col, m * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&src, m * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&lab, n * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&par, n * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&flag, sizeof(int)));
  CUDA_CHECK(cudaMemcpy(row, g.row.data(), (n + 1) * sizeof(int), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(col, g.col.data(), m * sizeof(int), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(src, hsrc.data(), m * sizeof(int), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(flag, 0, sizeof(int)));
  const int B = 256;
  GpuTimer t;

  // ---- A
  iota_kernel<<<(n + B - 1) / B, B>>>(lab, n);
  int rounds = 0;
  t.start();
  do {
    lp_step<<<(n + B - 1) / B, B>>>(row, col, lab, n, flag);
    ++rounds;
  } while (fetch_flag(flag));
  float msA = t.stop();
  std::vector<int> outA(n);
  CUDA_CHECK(cudaMemcpy(outA.data(), lab, n * sizeof(int), cudaMemcpyDeviceToHost));
  printf("label propagation : %d rounds (last one only confirms)  %.3f ms  %s\n", rounds,
         msA, outA == ref ? "PASS" : "FAIL");

  // ---- B
  iota_kernel<<<(n + B - 1) / B, B>>>(par, n);
  int hook_rounds = 0, jump_rounds = 0;
  t.start();
  while (true) {
    hook<<<(m + B - 1) / B, B>>>(src, col, m, par, flag);
    bool any = fetch_flag(flag);
    ++hook_rounds;
    if (!any) break;  // no edge could lower any label: every edge is inside one tree
    do {
      jump<<<(n + B - 1) / B, B>>>(par, n, flag);
      ++jump_rounds;
    } while (fetch_flag(flag));
  }
  float msB = t.stop();
  std::vector<int> outB(n);
  CUDA_CHECK(cudaMemcpy(outB.data(), par, n * sizeof(int), cudaMemcpyDeviceToHost));
  // After the final hook round with no change we did not run another jump, but the jump
  // loop before it already flattened all trees, so outB is star-shaped.
  printf("hook + jump (SV-style): %d hook rounds, %d jump rounds  %.3f ms  %s\n",
         hook_rounds, jump_rounds, msB, outB == ref ? "PASS" : "FAIL");
  if (a1 == "--tiny") {
    printf("labels:");
    for (int x : outB) printf(" %d", x);
    printf("\n");
  }
  return 0;
}
