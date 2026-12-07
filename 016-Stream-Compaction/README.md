# 016 – Stream compaction (filter) with scan

**Problem:** keep only elements that pass a test, packed densely, **in order**.
Looks serial ("append to the output") but the output position can be *computed*.

```
in      7  2  9  4  1  8  3  6        keep if > 4
flags   1  0  1  0  0  1  0  1        1) each thread tests its element
scan    0  1  1  2  2  2  3  3        2) exclusive prefix sum of flags = "how many kept before me"
out     7  9  8  6                    3) kept element i writes to out[scan[i]]
count = last scan + last flag = 3 + 1 = 4
```
Why not `atomicAdd(&counter, 1)` per kept element? It works, but the output
**order is random** and all threads fight over one counter. Scan gives each
thread its slot with no conflicts and keeps the order.

This is the payoff of example 009: scan turns "where do I write?" into arithmetic.
(Here the scan comes from Thrust, which ships with CUDA; 009 shows how it works inside.)

Run: `nvcc compact.cu -o compact && ./compact`
