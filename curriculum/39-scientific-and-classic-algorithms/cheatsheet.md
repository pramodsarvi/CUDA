# Module 39 Cheat Sheet: Classic Algorithms, GPU Design

(The code was not compiled by the author: treat it as a design study. No benchmark numbers are given anywhere; formulas only.)

## The design questions
1. Unit of independent work? 2. What data is shared between neighbouring units (reuse)? 3. Longest dependency chain (span)?
4. Bytes moved per useful op? 5. Is the problem big enough to beat launch + transfer cost?

## Algorithm at a glance

| Algorithm | Redesign | Parallel unit | Key formula | File |
|---|---|---|---|---|
| 2D stencil | tile + halo in shared mem | cell | loads/output = `1 + 4/T` (5-pt), `(1+2/T)^2` (9-pt) | `stencil_halo.cu` |
| FFT radix-2 | bit-reverse, then `log2 N` butterfly stages | butterfly (`N/2` per stage) | `(N/2) log2 N` butterflies, `5 N log2 N` flops | `fft.cu` |
| N-body | tile the reused bodies | body `i` | traffic `16 N^2 / B` bytes, ~20 flops/interaction | `nbody.cu` |
| Monte Carlo | counter-based RNG + tree reduction | sample | error `~ c / sqrt(N)`; pi: `1.642/sqrt(N)` | `montecarlo.cu` |
| LCS / edit dist | anti-diagonal wavefront, 3 rolling buffers | cell on diagonal | waves `= n+m-1`, work `nm` | `lcs_wavefront.cu` |
| Matrix chain | wavefront over chain length | cell `(i,j)` | triples `(n-1)n(n+1)/6` | `matrix_chain.cu` |
| String match | test all alignments; overlap `m-1` | alignment | tile loads `(TILE+m-1)/TILE` per byte | `string_match.cu` |
| Floyd-Warshall | 3-phase blocked (min,+) | tile element | tiles/round: `1`, `2(nb-1)`, `(nb-1)^2` | `floyd_warshall.cu` |
| Image pipeline | fuse stages, keep intermediate in shared | pixel | fused vs unfused bytes/px: ~7.8 vs 15 (T=16, ideal) | `image_pipeline.cu` |

## Recurrences / formulas to remember
* FFT split: `X[k] = E[k] + w^k O[k]`, `X[k+N/2] = E[k] - w^k O[k]`, `w = exp(-2 pi i / N)`.
* FFT thread map (stage `len`): `half = len/2; group = t/half; j = t%half; i0 = group*len + j; i1 = i0 + half; w = exp(-2 pi i j / len)`.
* Bit reversal: `rev(i) = __brev(i) >> (32 - log2N)`. N=8 order: `0,4,2,6,1,5,3,7`.
* LCS: `match ? L[i-1][j-1]+1 : max(L[i-1][j], L[i][j-1])`. Edit: `min(up+1, left+1, diag + (a!=b))`, borders `i`, `j`.
* Wave `d = i+j`; valid rows `max(1,d-m) .. min(n,d-1)`; cell reads: up/left from wave `d-1`, diag from wave `d-2`.
* Matrix chain: `cost[i][j] = min_k cost[i][k] + cost[k+1][j] + p[i] p[k+1] p[j+1]`.
* Floyd-Warshall: `d[i][j] = min(d[i][j], d[i][k] + d[k][j])`; blocked: phase 1 diag tile, phase 2 row+col tiles, phase 3 the rest.
* Sobel: `gx = (p02+2p12+p22) - (p00+2p10+p20)`, `gy = (p20+2p21+p22) - (p00+2p01+p02)`.
* Monte Carlo: `S_T = S0 exp((r - s^2/2)T + s sqrt(T) Z)`; Box-Muller `Z = sqrt(-2 ln u1) cos(2 pi u2)`; 10x less error = 100x samples.

## Memory-bound vs compute-bound (rule of thumb)
* Stencil (~0.6 flop/B), FFT (~0.3 flop/B), image filters, DP waves: **memory/latency-bound**: reduce bytes moved, fuse, tile.
* N-body tiled (~`1.25 B` flop/B), Monte Carlo: **compute-bound**: tune instruction mix, `rsqrtf`, double-precision cost.

## Pitfall checklist
- [ ] `__syncthreads()` reached by *all* threads of the block (no early `return` before it).
- [ ] Tile loaded once, barrier, use, barrier again before reloading (write-after-read hazard).
- [ ] Halo / overlap sized right (`1 + 4/T` stencil; `m-1` string; corners only if the stencil needs them).
- [ ] Ping-pong buffers for time stepping (never update stencil in place).
- [ ] Rolling DP buffers: handle borders by computation, not by reading stale entries.
- [ ] Integers: `INF + INF` must not overflow (`INF = 1<<29`).
- [ ] RNG: counter-based, never "seed + tid" with a weak generator; exact CPU replay needs integer-only decisions.
- [ ] Floating-point GPU vs CPU: compare with tolerances (FMA, summation order); use `==` only for integer results.
- [ ] Padding when sizes are not multiples of the tile (mass-0 bodies, clamped loads, INF rows).
- [ ] Many small launches (waves) => consider tiling the wavefront or a persistent / cooperative kernel.

## When NOT to use the GPU (or this hand-written version)
* Production FFT / RNG / sorting: use cuFFT / cuRAND / Thrust or CUB.
* Tiny problems: launch + PCIe transfer dominate.
* Sparse graphs: Floyd-Warshall is `O(N^3)` regardless; use per-source SSSP.
* One pattern in CPU-resident text: transfer-bound.
* `N` in the millions for N-body: use tree/FMM methods, not all-pairs.
* Smooth low-dimensional integrals: quadrature beats Monte Carlo.

## Build
`nvcc -O2 -std=c++14 -o <name> <file>.cu && ./<name>` (add `-arch=sm_XX` if needed). Each program prints PASS/FAIL against a CPU reference.
