# 008 – Histogram and atomics

**Problem:** count how often each byte value (0–255) appears. Many threads may
increment the *same* bin at the same moment.

```
thread A reads bin[7] = 5 ┐
thread B reads bin[7] = 5 ┤  both write 6  -> one count LOST (race condition)
```

`atomicAdd(&bin[7], 1)` makes read-modify-write indivisible, so no count is lost.
But atomics on one address are processed one at a time = **contention**.

## Privatization
```
Global only:   all threads ──► [ global bins ]        (everyone queues up)

Shared first:  block 0 ──► [ shared bins ]─┐
               block 1 ──► [ shared bins ]─┼─► [ global bins ]  (one merge per block)
               block 2 ──► [ shared bins ]─┘
```
Shared-memory atomics are much faster, and the global merge happens only
256 times per block instead of once per input byte.

Both kernels use a **grid-stride loop** so any grid size covers any N.

Run: `nvcc histogram.cu -o histogram && ./histogram`
