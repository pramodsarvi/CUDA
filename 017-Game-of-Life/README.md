# 017 – Conway's Game of Life (2D stencil + double buffering)

Every cell looks at its 8 neighbours and decides its next state **at the same time**:

```
alive cell: stays alive with 2 or 3 live neighbours, otherwise dies
dead cell : becomes alive with exactly 3 live neighbours
```

## Why two buffers?
If thread A overwrote its cell in place, thread B (its neighbour) might read the
*new* value instead of the old one, which is a race and a wrong simulation.

```
generation 0 : d[0]  --kernel-->  d[1] : generation 1
generation 1 : d[1]  --kernel-->  d[0] : generation 2     (swap pointers, no copying)
```
Swapping which buffer is "current" is free; no data moves.

## Notes
- Edges wrap around (a torus) using `%`.
- A **glider** moves one cell diagonally every 4 generations: an easy visual check.
- Same idea as 013 (blur): a 2D stencil. A shared-memory tile with halo would speed it up.
- In a real program, run many generations on the GPU and copy back only when you want to display.

Run: `nvcc life.cu -o life && ./life`
