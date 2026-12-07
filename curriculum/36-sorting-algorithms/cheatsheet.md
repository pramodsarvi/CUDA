# Module 36 Cheatsheet - GPU Sorting

| Algo | Insight (one line) | Thread map | Work | Passes / steps | Stable | Use for |
|---|---|---|---|---|---|---|
| Odd-even | disjoint neighbour pairs alternate | t -> (2t+s, 2t+s+1) | n^2/2 | n | yes | n<=64, teaching |
| Bitonic | data-independent merge network | i partner i^j; asc iff (i&k)==0 | (n/4)logn(logn+1) | logn(logn+1)/2 | no | tiles in smem, comparator-only |
| Merge + merge path | binary search on cross-diagonal -> equal output slices | thread -> ITEMS outputs | n log n | log(n/tile) | yes | structs, stability, wide keys |
| LSD radix | per-tile histogram, digit-major scan, stable scatter | block = tile; rank in tile | n K/b | K/b | yes | int/float keys, big n |
| Sample sort | many splitters -> p buckets by binary search | same as radix, bucket id | ~n log p + bucket sorts | ~4-5 data passes | no | comparators, multi-GPU |
| Radix select | find k-th value digit by digit | histogram over matching prefix | n K/b | K/b + gather | n/a | top-k, k << n |

Key formulas (n=2^m keys, 32-bit): bitonic steps = m(m+1)/2 (m=20 -> 210); radix passes = 32/b (b=4 -> 8); merge passes = log2(n/tile).
Nominal traffic per pass ~ 8n bytes (read+write); radix ~ 8-12n per pass; N=2^20 -> 8 MiB per 8n pass.

Merge path: `lo=max(0,d-|B|), hi=min(d,|A|); while lo<hi: mid=(lo+hi)/2; A[mid]<=B[d-1-mid] ? lo=mid+1 : hi=mid` -> i=lo, j=d-i. Tie rule must match the merge (`<=`, A first).

Radix: offset[d][b] = exclusive_scan over digit-major hist; dst = offset[d][b] + rank-in-tile-of-same-digit. Floats: if signbit flip all bits else flip signbit.

Decision: tiny -> bitonic/odd-even in smem | top-k -> small k buffer / radix select | int/float -> radix | comparator or stable -> merge path | distributed -> sample sort.

Pitfalls: n not power of 2 (bitonic: pad with max); direction bit; merge-path bounds; unstable scatter (atomics); signed/float keys; sample-sort skew; ping-pong buffer parity after skipped passes.

Honesty reminder: code in this module was not compiled; only `trace_examples.py` was run.
