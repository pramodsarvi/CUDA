# Module 39 Exercises: Scientific and Classic Algorithms

Graded from easy (1-3) to hard (8-10). Answers to computational questions are given at the end. Remember the
code in `code/` was never compiled by the author; the programming exercises assume you fix any typos first.

## Part A: Exercises

### Exercise 1 (easy): halo arithmetic
A 2D 5-point stencil uses `T x T` output tiles.
a. How many global loads per output (ignoring caches) with `T = 8` and with `T = 32`?
b. A 9-point box stencil (3x3 neighbourhood, includes diagonals) needs the corners of the halo. Write the loads-per-output formula as a function of `T`, and evaluate at `T = 16`.
c. A radius-2 *star* stencil (neighbours up to 2 cells away along x and y only). Write the formula.

### Exercise 2 (easy): FFT by hand
Using the bit-reversal + butterfly procedure of README section 4, compute the 4-point FFT of
a. `x = [1, 0, 0, 0]`
b. `x = [1, 1, 1, 1]`
Show the array after bit reversal and after each stage.

### Exercise 3 (easy): N-body traffic
For `N = 8192` bodies stored as 16-byte `float4`, `B = 256`, compute global bytes loaded (no caches) by the naive and tiled kernels (leading term only). What is the ratio?

### Exercise 4 (medium): Monte Carlo sample size
You want the dart-throwing estimate of `pi` to have a standard error of `1e-4`.
a. Using `stderr = 4 sqrt(p(1-p)/N)` with `p = pi/4`, how many samples are needed?
b. If the budget allows only 100x fewer samples, what error do you get?
c. Explain why replacing `seed + tid` seeding of a weak generator by a counter-based generator is more than a style choice.

### Exercise 5 (medium): LCS and edit distance wavefront
a. Fill the LCS table for `a = "AGCAT"` (rows) and `b = "GAC"` (columns). List the anti-diagonals (as sets of `(i,j)`), and give the number of waves and the maximum wave width.
b. How many bytes do the three rolling diagonal buffers use versus the full table, for `n = m = 20000` with 4-byte ints?
c. Compute the edit distance of `"kitten"` and `"sitting"` and state which cells of the table are on the main anti-diagonal wave `d = 7`.

### Exercise 6 (medium): blocked Floyd-Warshall bookkeeping
a. For `N = 1024`, `BS = 32`: how many kernel launches does the naive version use and how many the blocked version? How many tiles are processed in each phase of one round?
b. Why can the tiles in phase 3 run in any order (or all concurrently) but phase 2 must wait for phase 1?
c. What breaks if `dist[i][i]` is initialised to `INF` instead of 0?

### Exercise 7 (medium-hard, programming): extend the stencil
Modify `stencil_halo.cu` to a **9-point box average** (3x3 mean). (i) fill halo corners too; (ii) keep the CPU reference in sync; (iii) verify PASS. Then change `T` to 8 and to 32 and note any compile/launch issues (32x32 = 1024 threads is allowed, but think about shared memory use).

### Exercise 8 (hard, programming + design): fix the matrix-chain tail
In `matrix_chain.cu`, wave `L` has only `n-L+1` cells, each looping over `L-1` splits serially.
a. Implement a variant with **one block per cell** `(i, j = i+L-1)`: threads stride over `k`, each tracks its local minimum, then a shared-memory tree reduces to the block minimum.
b. For `n = 512`, give the number of threads active in the last wave (`L = n`) for the original and for your version (block of 128 threads).
c. Argue when the original is still better.

### Exercise 9 (hard, design): tile the wavefront
For `n = m = 2048`, cell-level waves = 4,095 launches. Design a tiled LCS: 32x32 tiles, tile-level waves, and the in-tile computation.
a. How many tile-level waves and what is the maximum number of tiles in one wave?
b. Which boundary data (how many ints) must a tile read from its left, upper and diagonal neighbours? Where does it write its results for them?
c. Compare launches, and discuss what limits parallelism at the corners.

### Exercise 10 (hard, essay): when NOT to use the GPU
Pick two algorithms from this module and write half a page each on a concrete scenario where the CPU (or a library) is the better choice. Use the work/span and bytes-moved arguments, not slogans.

---

## Part B: Quiz (answers below)

**Q1.** In the stencil tile, why must even out-of-grid threads reach `__syncthreads()`?
**Q2.** Why does the FFT input need bit-reversal when stages are executed bottom-up?
**Q3.** How many butterflies does a radix-2 FFT of `N = 1024` points perform? How many stages?
**Q4.** In `nbody_tiled`, what is a second `__syncthreads()` at the end of the tile loop protecting?
**Q5.** What does it mean for an RNG to be "counter-based", and why does it help the CPU/GPU exact-match test?
**Q6.** Which cells of an `n x m` LCS table are independent of each other?
**Q7.** Why can we keep only three diagonals, and what do we lose by doing so?
**Q8.** Why does KMP not parallelise over the text directly, and what overlap guarantees no missed matches when chunking?
**Q9.** What is the dependency structure that forces the 3 phases in blocked Floyd-Warshall?
**Q10.** Fusing grayscale into the Sobel kernel increases some work. Which, and why is it still a win when memory-bound?
**Q11.** True or false: "Stencils are compute-bound, which is why tiling them is always essential." Explain.
**Q12.** The Monte Carlo error is `c / sqrt(N)`. By what factor must `N` grow to cut error to a tenth?

---

## Answers

### Exercise 1
a. Formula `1 + 4/T`: `T = 8` -> 1.5; `T = 32` -> 1.125 (naive: 4).
b. Needs `(T+2)^2` loads for `T^2` outputs: `(1 + 2/T)^2`; at `T = 16`: `(1.125)^2 = 1.2656`.
c. Halo strips are 2 wide on each of 4 sides, no corners: `(T^2 + 4*2*T) / T^2 = 1 + 8/T`.

### Exercise 2
a. Bit-reversed order (indices 0,2,1,3): `[1,0,0,0]`. Stage 1: `(1,0) -> (1,1)`, `(0,0) -> (0,0)`: `[1,1,0,0]`. Stage 2: j=0: `u=1, v=0` -> `a0=1, a2=1`; j=1: `u=1, v=0*(-i)=0` -> `a1=1, a3=1`. Result `[1,1,1,1]` (the transform of an impulse is flat).
b. Bit reversal `[1,1,1,1]`. Stage 1: `(1,1) -> (2,0)` twice: `[2,0,2,0]`. Stage 2: j=0: `u=2,v=2` -> `a0=4, a2=0`; j=1: `u=0, v=0` -> `a1=0, a3=0`. Result `[4,0,0,0]` (a constant has only a DC component).

### Exercise 3
Naive: `N^2 * 16 = 67,108,864 * 16 = 1,073,741,824` bytes (1 GiB). Tiled: divided by `B = 256`: `4,194,304` bytes (4 MiB). Ratio = `B = 256`. (Real hardware caches change absolute numbers; this is the idealised count.)

### Exercise 4
a. `4 sqrt(0.7854 * 0.2146) = 1.642`; `N = (1.642 / 1e-4)^2 = (16,420)^2 ~ 2.7e8` samples.
b. Error scales as `1/sqrt(N)`: 100x fewer samples -> 10x larger error = `1e-3`.
c. Weak generators (e.g. simple LCGs, or xorshift with nearby seeds) can produce streams that are strongly correlated for adjacent seeds, so the "independent" samples are not independent and the error estimate is wrong; counter-based generators are designed so that different `(seed, stream, counter)` triples give statistically independent-looking outputs and need no state.

### Exercise 5
a. Table (rows A,G,C,A,T; columns G,A,C), with a leading 0 row/column:
```
        G  A  C
   A    0  1  1
   G    1  1  1
   C    1  1  2
   A    1  2  2
   T    1  2  2
```
LCS length 2. Waves `d = i+j` from 2 to 8: 7 waves. Widths (n=5, m=3): d=2:1, d=3:2, d=4:3, d=5:3, d=6:3, d=7:2, d=8:1; maximum width 3 (= min(n,m)), total 15 cells. Check: 1+2+3+3+3+2+1 = 15 = 5*3. OK.
b. Three buffers: `3 * 20001 * 4 = 240,012` bytes (~240 KB). Full table: `20001^2 * 4 = 1,600,160,004` bytes (~1.6 GB).
c. `E(kitten, sitting) = 3`. For `n = 6, m = 7`, wave `d = 7` contains `(i, 7-i)` for `i` from `max(1, 7-7)=1` to `min(6, 6) = 6`: `(1,6),(2,5),(3,4),(4,3),(5,2),(6,1)`. (Wave `d = n+m = 13` holds only the final cell (6,7).)

### Exercise 6
a. Naive: 1024 launches. Blocked: `nb = 32` rounds x 3 = 96 launches. Per round: phase 1 = 1 tile; phase 2 = `2*31 = 62` tiles; phase 3 = `31^2 = 961` tiles; total 1024 = `32^2`.
b. Phase 3 tile `(a,b)` reads only the *finished* tiles `(a,kb)` and `(kb,b)` and its own old values; it writes only itself, and no phase-3 tile reads another phase-3 tile's output in the same round. Phase 2 tiles need the diagonal tile *after* its internal k-loop is complete.
c. The in-place update relies on `d[k][k] = 0`, which guarantees round `k` never changes row `k` or column `k` while other threads read them. With `INF` on the diagonal that guarantee is gone for graphs with negative edges, and `d[i][i]` no longer means "distance from i to itself" (it would end up as the shortest cycle through `i`, or `INF`). For non-negative weights the off-diagonal answers happen to stay correct, but the diagonal is wrong and any code that assumes `d[i][i] = 0` (e.g. the no-race argument above) breaks.

### Exercise 7 (sketch)
Load a `(T+2) x (T+2)` tile: either let corner threads also load the diagonal halo cells (4 extra `if`s) or use the strided-loop loader from `image_pipeline.cu`. Output `= (sum of 9 shared cells) / 9`. CPU reference sums the 9 cells in the same order, tolerance ~1e-4. With `T = 32`, a `(34 x 34)` float tile = 4,624 bytes, fine; the limit is 1024 threads per block.

### Exercise 8 (sketch)
a. `blockIdx.x` = cell index `i`; each thread computes `local = min over k = i + threadIdx.x; k < j; k += blockDim.x` of the split cost; shared-memory tree reduction (like `block_sum` in `montecarlo.cu` but with `min` on `long long`); thread 0 writes `cost[i][j]`.
b. Last wave `L = 512`: one cell. Original: 1 thread active (looping 511 times). New: 128 threads active in one block, each doing about 4 iterations. (Still only one SM busy: the parallelism is inherently limited to the number of cells in the wave; but the latency of the wave drops about 100x.)
c. Early waves (small `L`, many cells): the original has thousands of independent threads each with a short loop; the block-per-cell version wastes most of each block's threads because `L-1 < blockDim`.

### Exercise 9 (sketch)
a. Tiles per side `= 2048/32 = 64`; tile-level waves `= 64 + 64 - 1 = 127`; maximum 64 tiles in a wave (the main anti-diagonal).
b. A tile needs the bottom row (32 ints) of the tile above, the right column (32 ints) of the tile to its left, and the single corner value (1 int) from the up-left tile: 65 ints. It writes its own bottom row and right column (and corner is a subset) to global memory (or to a boundary array) for its neighbours.
c. Launches 127 instead of 4,095. Inside a tile, the cell waves (63 per tile) run in shared memory with `__syncthreads()` between them (cheap compared with a launch). Parallelism at the corners is still low: the first wave has 1 tile, the last has 1 tile; in the middle 64 tiles x 32 threads each.

### Exercise 10 (guidance)
Good arguments: Floyd-Warshall on a sparse graph (use per-source Dijkstra), FFT of tiny transforms (batch or stay on CPU), string search of one pattern in CPU-resident text (transfer-bound), LCS of two short strings (launch-bound), Monte Carlo of a smooth low-dimensional integral (use quadrature). Each argument should cite work, span, and the bytes that have to cross PCIe or global memory.

### Quiz
**A1.** `__syncthreads()` is a block-wide barrier; if some threads exit early, the others may wait forever (undefined behaviour). Out-of-range threads still help load the tile.
**A2.** Bottom-up merging combines elements whose indices differ in the lowest bit first; that requires the leaf order produced by recursive even/odd splitting, which is bit-reversed index order.
**A3.** `(N/2) log2 N = 512 * 10 = 5120` butterflies, 10 stages.
**A4.** It stops fast threads from loading the *next* tile into shared memory while slower threads are still reading the *current* tile (write-after-read hazard).
**A5.** The random value is a pure function of `(seed, stream, counter)`; no hidden state. The CPU can recompute precisely the same integers (and with integer-only tests, the same decisions), so exact equality can be tested.
**A6.** All cells on the same anti-diagonal (`i + j` constant).
**A7.** Cell `(i,j)` reads only diagonals `d-1` and `d-2`. You lose the ability to trace back the actual subsequence/edit script (need the table or Hirschberg's divide and conquer) and any recomputation of old cells.
**A8.** The automaton state after position `t` depends on state after `t-1`. For chunking, read `m-1` extra characters beyond each chunk's end and report only matches that *start* in the chunk's own range; no match is missed or double-counted.
**A9.** Round `kb` of tile updates: diagonal tile first (depends on itself), then the row/column tiles (depend on the finished diagonal tile), then the rest (depend on the finished row and column tiles).
**A10.** Halo pixels get converted to gray redundantly by neighbouring blocks (about `(T+2)^2/T^2` conversions per pixel). It still wins because gray conversion is cheap arithmetic, while the saved write+read of the intermediate image are expensive memory transactions.
**A11.** False. A 5-point stencil does ~5 flops per 8 bytes: memory-bound. Tiling reduces redundant loads and helps, but on GPUs with good caches the naive version is not far behind for small 2D stencils; the benefit depends on radius, dimensionality, and cache behaviour.
**A12.** 100x more samples.
