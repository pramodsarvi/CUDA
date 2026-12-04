# 005 – Tiled matrix multiply

**Problem with the naive kernel:** every thread re-reads a whole row of A and
column of B from slow global memory. Neighbouring threads read the *same* data.

**Fix:** load a small tile once into fast shared memory, reuse it.

```
        B (columns)
        +----+----+----+
        | b0 | b1 | b2 |   <- tile t of B
        +----+----+----+
A       C = A x B
+----+      each block computes one TILE x TILE piece of C
| a0 |  ->  walking across A's row-tiles and down B's column-tiles:
+----+
| a1 |      for t in tiles:
+----+          1. all threads load A-tile and B-tile to shared mem
                2. __syncthreads()
                3. multiply-accumulate from shared mem
                4. __syncthreads()
```

Why two `__syncthreads()`? First: don't compute before the tile is loaded.
Second: don't overwrite the tile while another thread is still reading it.

Edge handling: N=100 isn't a multiple of 16, so out-of-range loads are padded with 0.

Run: `nvcc tiled_matmul.cu -o tiled && ./tiled` (both diffs should be ~0).
