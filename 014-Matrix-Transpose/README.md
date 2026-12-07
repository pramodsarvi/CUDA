# 014 – Matrix transpose: coalescing and bank conflicts

`out[x][y] = in[y][x]`. No arithmetic at all, so speed is **purely memory behaviour**.

```
naive:   read  in[y*W + x]   neighbours (x, x+1, ...) are adjacent    -> coalesced
         write out[x*H + y]  neighbours are H floats apart            -> strided, ~32x more transactions

tiled:   1. read a tile as rows                (coalesced)
         2. flip it in shared memory
         3. write the tile as rows of OUTPUT   (coalesced)
```

## Bank conflicts (new idea)
Shared memory is split into **32 banks**; word k lives in bank `k % 32`.
Threads of a warp touching *different* banks proceed in parallel;
touching the *same* bank is serialized.

```
t[32][32]:   column read t[tx][ty] -> addresses ty + 32*tx -> all in bank ty  => 32-way conflict
t[32][33]:   address ty + 33*tx -> bank (ty + tx) % 32                         => conflict-free
```
That single `+ 1` is the fix.

Run: `nvcc transpose.cu -o transpose && ./transpose`
