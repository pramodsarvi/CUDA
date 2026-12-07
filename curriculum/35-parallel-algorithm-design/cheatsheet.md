# Module 35 Cheatsheet - Parallel Algorithm Design

## Formulas
- Work W = total ops; span D = critical path; parallelism = W/D.
- Brent: max(W/p, D) <= T_p <= W/p + D.
- Amdahl: S = 1/((1-p) + p/N), limit 1/(1-p).  Gustafson: S = N - (N-1)s.

## Design questions, in order
1. Independent elements? -> one thread per element / grid-stride.
2. Associative combine? -> reduction tree or scan.
3. Data-dependent write address? -> atomics, then privatize; or compute address by scan/rank.
4. Work vs best serial? Trade extra work for span only if p is large.
5. Coalesced loads? Low divergence? Bank conflicts?
6. Memory-bound? count bytes: time >= bytes / bandwidth.

## Four redesigns
| Algo | Key trick | W | D | Gotcha |
|---|---|---|---|---|
| Reduce | tree, sequential addressing | n-1 | log n | barrier placement, padding, float order |
| Scan (Blelloch) | up-sweep, zero root, down-sweep | 2(n-1) | 2 log n | exclusive vs inclusive, tile totals, bank conflicts |
| Histogram | shared-memory private copy, merge | n + blocks*K | per-block contention | big K, skewed data |
| Merge by rank | position = own index + rank in other | n log n | log n | tie-break asymmetry |

## Hand-traces to remember
- Reduce [3 1 7 0 4 1 6 3] -> 25 (st=4: 7 2 13 3; st=2: 20 5; st=1: 25).
- Exclusive scan -> [0 3 4 11 11 15 16 22].
- Hist [2 0 2 1 2 3 0 2], K=4 -> [2 1 4 1].
- Merge [1 3 5 7] + [2 3 6 8] -> [1 2 3 3 5 6 7 8].

## Divergence rule
Branch on `tid < c` with c multiple of 32: no divergence. Branch on `tid % k`: divergence in every warp.

## Build
`nvcc -O2 -o x code/NN_name.cu && ./x` ; `python3 code/work_span.py`. Code was not compiled when written.
