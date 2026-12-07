# Module 37 Cheatsheet - GPU Graph Algorithms

(Code in `code/` is uncompiled/untested by the author; traces verified by `code/trace_examples.py`.)

## CSR
```
row_ptr[n+1] = exclusive scan of degrees      neighbours(v) = col_idx[row_ptr[v] .. row_ptr[v+1])
deg(v) = row_ptr[v+1]-row_ptr[v]              bytes = 4(n+1) + 4m  (+4m weights)
undirected => store both directions (m_stored = 2 x edges)     transpose (CSC) => in-edges
tiny example: row=[0,2,4,6,9,11,12]  col=[1,2,0,3,0,3,1,2,4,3,5,4]
```

## Algorithm at a glance
| Algo | Serial | Why not direct | GPU redesign | Span driver |
|---|---|---|---|---|
| BFS | queue | shared queue, check-then-set race | frontier arrays, level = kernel, `atomicCAS` claim | diameter D |
| Dir-opt BFS | - | top-down wastes edges when frontier huge | unvisited vertices pull, early exit; switch if m_f > m_u/alpha (alpha~14), back if n_f < n/beta (beta~24) | D |
| SSSP | Dijkstra heap | pop-min sequential | worklist Bellman-Ford, `atomicMin`, flag dedupe; delta-stepping to cut redundancy | hops on shortest paths |
| CC | union-find / DFS | sequential, racy | (A) min-label flood; (B) hook (`atomicMin` on parent) + pointer jump | A: D;  B: rounds x log(h) |
| PageRank | power iteration | (parallel already) irregular + skew | SpMV on in-edge CSR, pull, warp-per-row | T x log(maxdeg) |

## Mapping (one vertex -> ?)
```
thread/vertex : simple, idle lanes on skew      (util = sum deg / (32 x max deg))
warp/vertex   : lanes stride list, coalesced     (waste on deg < 32)
block/vertex  : hubs
bin by degree or edge-balanced merge-path : general fix
```
Hub example: 31 vertices deg 1 + 1 of deg 1000 -> thread mapping utilisation 1031/32000 = 3.2%.

## Hand-trace numbers to remember (tiny graph)
- BFS from 0: frontiers {0},{1,2},{3},{4},{5}; edges examined 2,4,3,2,1 = 12 = m.
- SSSP: dist = [0,4,1,5,7,10], 5 rounds (last empty).
- CC (with 6-7): LP 4 productive rounds; hook+jump 1 hook + 2 jump passes.
- PageRank (4 vertices, d=.85): iter1 [.25,.14375,.56875,.0375]; iter2 [.5209375,.14375,.2978125,.0375].

## Costs
- BFS work O(n+m); span D x log. Bottom-up worst O(D m), early exit makes it cheap on big frontiers.
- BF worst O(nm); Dijkstra O((n+m) log n).
- LP O(D m). Hook+jump O(m) per hook round + O(n) per jump pass.
- PageRank ~ 8m + 20n bytes/iter, ~2m flops -> bandwidth-bound; iterations ~ log(eps)/log(d).

## Atomics used
`atomicCAS(&dist[v],-1,l+1)` BFS claim | `atomicAdd(&count,1)` queue slot | `atomicMin(&dist[v],nd)` SSSP | `atomicMin(&parent[pv],pu)` hooking | `atomicExch(&flag[v],1)` dedupe | float `atomicAdd` only for dangling sum.

## Pitfalls
- Diameter large (roads): GPU frontier methods starve; consider CPU.
- Negative weights/cycles break SSSP; `INF+w` overflow (use INF=0x3fffffff).
- Bottom-up needs in-neighbours; directed graph => transpose.
- Dangling vertices leak PageRank mass.
- Hub atomics serialise; read before atomic; warp-aggregate.
- Host reads a counter each level => a sync per level.
- Our SV-style CC is NOT the original PRAM algorithm; no O(log n) claim.

## Run
```
cd code; nvcc -O2 -std=c++17 -o bfs bfs.cu   (same for sssp, cc, pagerank)
./bfs --tiny ; ./bfs 1000000 8 1.0 ; ./bfs 1000000 8 3.0 ; ./cc --path 100000 ; python3 trace_examples.py
```
