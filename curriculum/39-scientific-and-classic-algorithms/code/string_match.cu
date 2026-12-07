// string_match.cu -- exact single-pattern matching: one thread per text alignment, with a shared-memory text tile.
// Build: nvcc -O2 -std=c++14 -o string_match string_match.cu
// Run:   ./string_match
// NOTE: written without access to nvcc; not compiled by the author. Fix typos if your compiler complains.
//
// Design: KMP/DFA matching is inherently sequential along the text (state depends on all previous chars). Instead we
// test every alignment independently ("brute force, but massively parallel"). The tile needs (m-1) extra characters
// of OVERLAP at its right edge, exactly like a stencil halo.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <string>
#include <cuda_runtime.h>

#define CUDA_CHECK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1);} } while (0)

#define MAXPAT 64
#define TILE 256
__constant__ char c_pat[MAXPAT];   // pattern is read by every thread, same address -> constant-cache broadcast

// Version 1: every thread reads text straight from global memory (neighbouring threads' windows overlap by m-1 chars).
__global__ void match_global(const char* text, int n, int m, unsigned int* count, unsigned char* hit) {
  int p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p + m > n) return;
  bool ok = true;
  for (int k = 0; k < m && ok; ++k) ok = (text[p + k] == c_pat[k]);
  if (ok) { hit[p] = 1; atomicAdd(count, 1u); }
}

// Version 2: block stages TILE + m - 1 chars in dynamic shared memory (coalesced load), then matches from shared.
extern __shared__ char s_text[];
__global__ void match_tiled(const char* text, int n, int m, unsigned int* count, unsigned char* hit) {
  int base = blockIdx.x * TILE;
  for (int k = threadIdx.x; k < TILE + m - 1; k += blockDim.x)
    s_text[k] = (base + k < n) ? text[base + k] : 0;
  __syncthreads();
  int p = base + threadIdx.x;
  if (threadIdx.x >= TILE || p + m > n) return;
  bool ok = true;
  for (int k = 0; k < m && ok; ++k) ok = (s_text[threadIdx.x + k] == c_pat[k]);
  if (ok) { hit[p] = 1; atomicAdd(count, 1u); }
}

int main() {
  const int n = 1 << 24;
  const std::string pat = "ACGTTGCAAC";   // m = 10
  const int m = (int)pat.size();
  std::vector<char> text(n);
  srand(11);
  for (int i = 0; i < n; ++i) text[i] = "ACGT"[rand() % 4];
  for (int i = 1000; i + m < n; i += 99991) memcpy(&text[i], pat.data(), m);   // plant some guaranteed matches

  // CPU reference
  std::vector<unsigned char> ref(n, 0);
  unsigned int cpu_count = 0;
  for (int p = 0; p + m <= n; ++p)
    if (memcmp(&text[p], pat.data(), m) == 0) { ref[p] = 1; ++cpu_count; }

  char* d_text; unsigned int* d_count; unsigned char* d_hit;
  CUDA_CHECK(cudaMalloc(&d_text, n)); CUDA_CHECK(cudaMalloc(&d_count, sizeof(unsigned int))); CUDA_CHECK(cudaMalloc(&d_hit, n));
  CUDA_CHECK(cudaMemcpy(d_text, text.data(), n, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpyToSymbol(c_pat, pat.data(), m));

  for (int v = 0; v < 2; ++v) {
    CUDA_CHECK(cudaMemset(d_count, 0, sizeof(unsigned int)));
    CUDA_CHECK(cudaMemset(d_hit, 0, n));
    if (v == 0) match_global<<<(n + TILE - 1) / TILE, TILE>>>(d_text, n, m, d_count, d_hit);
    else        match_tiled<<<(n + TILE - 1) / TILE, TILE, (TILE + m - 1)>>>(d_text, n, m, d_count, d_hit);
    CUDA_CHECK(cudaGetLastError());
    unsigned int g;
    std::vector<unsigned char> hit(n);
    CUDA_CHECK(cudaMemcpy(&g, d_count, sizeof(g), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hit.data(), d_hit, n, cudaMemcpyDeviceToHost));
    bool same = (hit == ref);
    printf("%-7s matches gpu=%u cpu=%u, positions identical: %s -> %s\n", v == 0 ? "global" : "tiled", g, cpu_count,
           same ? "yes" : "NO", (g == cpu_count && same) ? "PASS" : "FAIL");
  }
  cudaFree(d_text); cudaFree(d_count); cudaFree(d_hit);
  return 0;
}
