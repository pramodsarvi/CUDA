# 015 – Bitonic sort (a sorting network)

Most sorts decide *what to compare next* from the data. A **sorting network**
compares **fixed pairs** in a fixed order, so every comparison in a stage is
independent: ideal for a GPU.

```
n = 8:   k=2        k=4          k=8
         j=1        j=2  j=1     j=4  j=2  j=1        <- 6 stages = log n (log n + 1) / 2
```
Each stage: every thread `i` finds partner `i ^ j` and, if out of order, swaps.
`k` decides each pair's direction (ascending/descending), which builds
*bitonic* sequences (up then down) that the next level can merge.

- Work: O(n log² n) compares, more than quicksort's O(n log n), but **no data-dependent branching** and perfectly parallel.
- Needs n to be a power of two (pad with the maximum value otherwise).
- Each stage is one kernel launch; launches in one stream run in order, so no extra sync is needed between them.
- Optimisation (not shown): do small `j` stages inside one block in shared memory.

Run: `nvcc bitonic.cu -o bitonic && ./bitonic`
