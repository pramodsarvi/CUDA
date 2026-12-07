# Module 37 - Graph Algorithms on the GPU: Design, Not Just Code

You asked for "some algorithms so I can understand the design". So every algorithm in this module is taught the same way:

1. **Serial baseline** - the textbook version you would write on a CPU.
2. **Why it does not map directly** - what breaks when 100,000 threads run it.
3. **The redesign** - the one insight that makes it parallel.
4. **Diagram** - data movement and thread mapping.
5. **Work / span / memory traffic** - with numbers traced by hand on a tiny graph.
6. **Runnable implementation** - in `code/`, with a CPU reference to check against.
7. **Pitfalls and when NOT to use it.**

> **Honesty notes (read first)**
> - **The CUDA code in `code/` has NOT been compiled or run by the author.** The machine used to write this module had no `nvcc`. The code was written carefully and reasoned through by hand, but expect to fix a typo or two. Each program checks its GPU answer against a CPU reference and prints PASS/FAIL, so you will know quickly whether it works.
> - **The hand-traced numbers in this README were checked by running `code/trace_examples.py`** (plain Python, no GPU). That script reproduces every trace below.
> - **There are no benchmark numbers here.** Performance statements are formulas or clearly labelled "illustrative". Measure on your own GPU.
> - Paper and book references give titles only; no links. Check bibliographic details yourself.

---

## 0. Vocabulary (define before use)

| Term | Meaning |
|---|---|
| **Graph** G = (V, E) | A set of **vertices** (nodes) V and **edges** E (connections). n = \|V\|, m = \|E\|. |
| **Directed / undirected** | A directed edge u->v goes one way. An undirected edge is stored as two directed edges (u->v and v->u). Then "stored edges" = 2 x (undirected edges). |
| **Degree** | Number of edges at a vertex. **Out-degree** = leaving, **in-degree** = arriving. |
| **Neighbour** | A vertex reachable by one edge. |
| **Diameter D** | Longest shortest-path (in hops) across the graph. Social networks: small (maybe tens). Road networks: huge (hundreds to thousands). This single number decides which algorithms are good on GPUs. |
| **Frontier** | In a level-by-level search, the set of vertices discovered in the last step and not yet expanded. |
| **Work W** | Total operations done by all threads. Serial algorithm has W = its runtime. |
| **Span S** (depth) | Length of the longest chain of operations that must happen one after another. With infinite processors, runtime ~ S. Real runtime ~ max(W / P, S). |
| **Work-efficient** | W of the parallel algorithm is within a constant of the best serial algorithm. |
| **Skew / power-law degree** | A few vertices ("hubs") have enormous degree, most have tiny degree. Typical for web, social, citation graphs. |
| **Atomic** | A read-modify-write that no other thread can interrupt (`atomicMin`, `atomicCAS`, `atomicAdd`). |
| **Warp** | 32 threads that execute in lock-step on one SM. |
| **Coalesced access** | Neighbouring lanes of a warp touch neighbouring addresses, so one memory transaction serves the whole warp. |

---

## 1. How to store a graph for a GPU: CSR

### 1.1 Serial baseline
On a CPU you might use `vector<vector<int>> adj` (one heap allocation per vertex) or a linked list. Both are pointer-chasing structures.

### 1.2 Why that fails on a GPU
No pointers-to-heap on device that thousands of threads can walk efficiently; every hop is a dependent, uncoalesced load. Copying it to the device is also awkward.

### 1.3 The design: **CSR (Compressed Sparse Row)**
Flatten all adjacency lists into **one array** `col_idx`, back to back, and keep a second array `row_ptr` that says where each vertex's list starts. Three plain arrays, no pointers.

Our running example (used throughout, undirected, edge weights in brackets):

```
   0 --(4)-- 1
   |         |
  (1)       (1)
   |         |
   2 --(5)-- 3 --(2)-- 4 --(3)-- 5
```

Adjacency (sorted): 0:[1,2]  1:[0,3]  2:[0,3]  3:[1,2,4]  4:[3,5]  5:[4].

```
vertex :   0     1     2     3       4     5
list   : [1,2] [0,3] [0,3] [1,2,4] [3,5]  [4]

col_idx = [ 1, 2 | 0, 3 | 0, 3 | 1, 2, 4 | 3, 5 | 4 ]
index     0  1   2  3   4  5   6  7  8   9 10  11
row_ptr = [ 0,      2,     4,     6,        9,    11,  12 ]     (n+1 entries)
              v0     v1     v2     v3        v4    v5   end
```

- Neighbours of v are `col_idx[row_ptr[v] .. row_ptr[v+1]-1]`.
- Degree of v = `row_ptr[v+1] - row_ptr[v]` (O(1), no counting).
- `row_ptr` is the **exclusive prefix sum of the degrees** (degrees 2,2,2,3,2,1 -> 0,2,4,6,9,11,12). That is exactly the scan from the scan module; building CSR on the GPU is "count degrees, scan, scatter".
- Weighted graphs add a parallel array `w[]` aligned with `col_idx`.

**Memory:** `4(n+1) + 4m` bytes for 32-bit ints (+ `4m` for weights). Tiny graph: 28 + 48 = 76 bytes.

**Why GPUs like it:** the lists of consecutive vertices are contiguous, so a warp that handles one vertex reads `col_idx` coalesced. Degree is free, so schedulers can balance by degree.

**Variants you will meet:**
- **COO** (edge list: `src[e], dst[e]`): perfectly balanced "one thread per edge", but 2x the index memory and no fast "all neighbours of v". Used in the connected-components hook kernel (we expand `row_ptr` into `src[]`).
- **CSC** = CSR of the transpose (in-edges). Needed for "pull" algorithms (PageRank, bottom-up BFS on directed graphs).

**Pitfalls:** 32-bit indices overflow beyond ~2.1 billion edges; vertex ids vs edge ids need different widths. Duplicate edges and self-loops are legal in CSR, so clean them if your algorithm cares (our generator drops self-loops but keeps duplicates, which is harmless for every algorithm here).

---

## 2. The cost model that drives every design below

Graph kernels are **memory-latency and irregularity bound**, not compute bound. Three recurring problems:

1. **Irregular, data-dependent access.** `dist[col_idx[e]]` jumps all over memory. Each such read pulls a 32-byte sector for 4 useful bytes: up to ~8x bandwidth waste (a standard sector size; exact effective waste depends on cache hits).
2. **Load imbalance from degree skew** (section 8).
3. **Parallelism that changes per step.** A BFS frontier may have 1 vertex, then 1,000,000, then 3. Launch configuration cannot be fixed; and tiny frontiers leave the GPU idle (and a kernel launch costs microseconds regardless).

Remember the roofline idea from earlier modules: arithmetic intensity here is a fraction of a flop per byte, so **count bytes, not flops**.

---

## 3. Breadth-First Search (BFS)

**Problem:** from a source s, find `dist[v]` = minimum number of edges from s to v, for every v.

### 3.1 Serial baseline
```
dist[*] = -1; dist[s] = 0; queue = [s]
while queue not empty:
    u = queue.pop_front()
    for v in neighbours(u):
        if dist[v] == -1:
            dist[v] = dist[u] + 1
            queue.push_back(v)
```
Work O(n + m). Each vertex enters the queue once, each edge looked at once (twice if undirected, once from each end).

### 3.2 Why it does not map directly
- The queue is one shared structure with a sequential head. 100,000 threads cannot all `pop_front`.
- "if dist[v] == -1 then set" is a **check-then-act race**: two threads can both see -1 and both enqueue v (duplicate work, and a parent/dist written twice).
- The loop order is inherently serial, but BFS has hidden parallelism: **all vertices at distance k are independent of each other**.

### 3.3 The redesign: level-synchronous BFS
Process one **level** per kernel launch. The queue is replaced by a **frontier array**. A kernel launch boundary is the barrier between levels. Inside a level everything is parallel:

```
Level k kernel (top-down):
   thread(s) <- each frontier vertex u
        for each neighbour v of u:
            if atomicCAS(dist[v], -1, k+1) succeeded:   # exactly one winner
                 append v to next frontier  (atomicAdd on a counter gives the slot)
```

`atomicCAS` fixes the race: only one thread observes -1 -> it alone "claims" v and enqueues it.

### 3.4 Diagram: data movement and thread mapping (top-down)

```
 frontier_in  [ 1  2 ]                    (device array, size fsize)
                 |  |
   warp 0 ----> u=1 lanes stride col_idx[row[1]..row[2]) = [0,3]
   warp 1 ----> u=2 lanes stride col_idx[row[2]..row[3]) = [0,3]
                 |
        v=0: dist[0]=0  (already visited)   -> skip   (random read of dist)
        v=3: dist[3]=-1 -> atomicCAS(-1 -> 2)
              warp0 wins -> slot = atomicAdd(&next_size,1) -> frontier_out[0]=3
              warp1 loses (CAS returns 2, not -1)
 frontier_out [ 3 ]   <- becomes frontier_in of the next launch
   host: read next_size (sync) -> decide launch size / direction
```

```mermaid
flowchart LR
  F[frontier_in] --> K[kernel: map vertex to thread or warp]
  K -->|read| CSR[row_ptr + col_idx coalesced]
  K -->|random read| D[dist array]
  K -->|atomicCAS winner| N[frontier_out + atomicAdd counter]
  N -->|swap buffers, host reads size| F
```

### 3.5 Hand trace (the tiny graph, source 0)

| Level | Frontier | Edges examined (sum of degrees) | Discovered |
|---|---|---|---|
| 0 | {0} | 2 | 1, 2 |
| 1 | {1,2} | 2 + 2 = 4 | 3 (found from both 1 and 2; CAS gives it to one) |
| 2 | {3} | 3 | 4 |
| 3 | {4} | 2 | 5 |
| 4 | {5} | 1 | - (empty -> stop) |

`dist = [0,1,1,2,3,4]`. Total edges examined = 2+4+3+2+1 = **12 = m** (all stored edges, as the formula says).
Note level 1: vertex 3 has two parents (1 and 2). **Races are real even on 6 vertices**; that is exactly the `atomicCAS` case. Also note `D = 4` levels => **4+1 kernel launches regardless of how many threads we have**; this is the span.

### 3.6 Work / span / traffic
- **Work:** O(n + m). Work-efficient.
- **Span:** O(D) levels x O(log) per level (atomics/scan). On high-diameter graphs (roads, D ~ thousands) you get thousands of tiny launches; the GPU starves. **A CPU can win.**
- **Traffic per level (top-down), 4-byte words:** read `row_ptr` for each frontier vertex (2 words), read `col_idx` for each examined edge (coalesced), *random* read of `dist[v]` per edge (up to a 32 B sector each), CAS + write for each newly discovered vertex.
  Total over the whole BFS ~ `4(2n) + 4m + (up to 32 B) x m` for random dist reads. For the tiny graph: 12 random `dist` reads. The random reads dominate on big graphs, which is why the **bottom-up** idea (next section) matters: it *avoids* examining most edges.

### 3.7 Mapping choices (code: `td_thread` vs `td_warp` in `bfs.cu`)
- **Thread per frontier vertex:** simplest; when degrees are skewed one thread loops over 100,000 neighbours while its warp mates sit idle (section 8).
- **Warp per frontier vertex:** 32 lanes stride through the list, coalesced `col_idx` reads, hub lists shared across lanes. Wastes lanes on degree-1 vertices.
- Production libraries bin the frontier by degree (small -> thread, medium -> warp, large -> whole block) or use a load-balanced search. See section 8.

---

## 3B. Direction-optimising BFS (top-down vs bottom-up)

### 3B.1 The observation
Look at a typical small-world graph. The middle levels have a gigantic frontier, and *most* of the work in a top-down step is wasted: you examine nearly every edge of the frontier, but nearly all of those edges point to vertices **already visited** (or to vertices that several frontier members all try to claim).

### 3B.2 The redesign (Beamer et al., "Direction-Optimizing Breadth-First Search")
Flip the question. Instead of "frontier vertices push to neighbours" (**top-down**), ask every **unvisited** vertex: "do you have *any* neighbour on the frontier?" (**bottom-up**). The key trick: **stop at the first hit** (early exit). If 30% of v's neighbours are on the frontier and positions are roughly random, v expects to scan about 1/0.3 = 3.3 neighbours, not all 100 (illustrative expectation, not a measurement).

Bottom-up bonus for GPUs: no atomics to claim v (only v's own thread writes `dist[v]`), no frontier queue (the frontier is just "dist == level"), perfectly regular "one thread per vertex" mapping. It requires **in-neighbours**: on an undirected graph they equal out-neighbours; on a directed graph you need the transpose (CSC).

### 3B.3 Diagram

```
TOP-DOWN (push)                          BOTTOM-UP (pull)
frontier vertices examine ALL            every UNVISITED vertex scans its list
their edges                              until it finds one frontier neighbour

  F --> a        examine edge F->a ...     a  <-- looks at: p(visited,no) q(F: YES, stop)
  F --> b                                  b  <-- looks at: F? YES (first one) stop
  F --> c  (already visited: waste)        c  (visited: skipped entirely, 0 work)
  cost ~ sum of frontier degrees = m_f     cost ~ sum over unvisited of (position of first hit)
  good when m_f small                      good when frontier is huge / m_f large
```

```mermaid
flowchart TD
  S[start level] --> C{m_f greater than m_u / alpha ?}
  C -->|yes| BU[bottom-up step]
  C -->|no| TD[top-down step]
  BU --> E{frontier size less than n / beta ?}
  E -->|yes| BACK[gather frontier into queue, switch to top-down]
  E -->|no| BU
```
`m_f` = sum of degrees of frontier vertices, `m_u` = edges still unexplored. Beamer's suggested constants are alpha ~ 14 and beta ~ 24 (our code uses them as defaults; tune per graph).

### 3B.4 Hand trace on the tiny graph (level 1, frontier {1,2})
Unvisited vertices {3,4,5} each scan their list until a frontier neighbour appears:
- v=3: list [1,2,4] -> first neighbour 1 is on frontier -> **1 look, stop**. dist[3]=2.
- v=4: list [3,5] -> neither on frontier -> 2 looks, no hit.
- v=5: list [4] -> 1 look, no hit.

Bottom-up looks = 1+2+1 = **4**, top-down at the same level examined **4**. A tie on a 6-vertex path-like graph, as expected: the trick pays only when the frontier is large relative to unvisited degrees. (The tiny graph is for understanding the mechanics, not for showing the speed-up.)
`bfs --tiny` prints the per-level modes chosen. By my reading of the code's rule: at level 0, m_f = 2 and m_u = 12, and 2 > 12/14, so the hybrid goes bottom-up immediately and stays there (frontier size is never below n/24 = 0.25 until the frontier is empty). Tiny graphs trip the heuristic trivially; that is fine and still correct, and it is a reminder the thresholds are tuned for big graphs.

### 3B.5 Cost model
- Top-down level cost ~ `m_f` edge examinations (+ atomics for each discovery).
- Bottom-up level cost ~ `sum over unvisited v of (index of first frontier neighbour, or full degree if none)`. Worst case it scans ALL edges of unvisited vertices (bad when the frontier is small: most scans find nothing). Hence the switch rule.
- Hybrid cost is the cheaper of the two per level, subject to the heuristics being right.

### 3B.6 Pitfalls / when NOT to use
- **High-diameter, low-degree graphs (roads, meshes):** frontier never gets big; bottom-up never triggers; you simply pay the many-launch cost.
- **Directed graphs:** you must hold the transpose too (2x memory).
- Bottom-up gets parents "any frontier neighbour", not a specific one; fine for BFS trees, careful if you need deterministic parents.
- The switch heuristic uses `m_u` approximated as `m` minus consumed frontier edges. It is a heuristic, not an exact count.
- Switching back to top-down needs a queue; we build it with `gather_level`.

---

## 4. Single-Source Shortest Paths (SSSP)

**Problem:** weighted graph, positive weights; `dist[v]` = minimum total weight from s.

### 4.1 Serial baseline: Dijkstra
```
dist[*] = INF; dist[s] = 0; heap = {(0,s)}
while heap not empty:
    (d,u) = heap.pop_min()            # the closest unsettled vertex
    if d > dist[u]: continue
    for (v,w) in neighbours(u):
        if d + w < dist[v]: dist[v] = d + w; heap.push((dist[v], v))
```
Work O((n+m) log n). Each vertex is "settled" exactly once, in increasing distance order.

### 4.2 Why it does not map directly
`pop_min` picks ONE vertex per step, and the next step depends on what that relaxation did. That is an inherently sequential chain of n steps (span ~ n log n). A global priority queue is also a terrible shared structure on a GPU.

### 4.3 The redesign: relax many, accept redundant work
Give up Dijkstra's "settle each vertex once, in order". Use **Bellman-Ford style** relaxation: *any* vertex whose distance recently decreased can relax its edges now, **in parallel**, and distances only go down (`atomicMin`), so order does not affect the final answer. The price: a vertex may be relaxed more than once (a later, shorter path arrives after it already propagated a longer one).

To avoid re-scanning every vertex each round, keep a **frontier (worklist)** of vertices whose distance changed last round (same machinery as BFS). BFS is the special case "all weights 1, relax each vertex once".

### 4.4 Diagram

```
round r:  frontier = vertices whose dist dropped in round r-1
   warp(u): du = dist[u]
            lanes stride edges (u,v,w):
                 nd = du + w
                 old = atomicMin(&dist[v], nd)       # monotone, order independent
                 if nd < old:                          # we improved v
                     if atomicExch(&flag[v],1)==0:     # dedupe: queue v once
                          next_frontier.push(v)
   flag[u] is cleared when u is popped, so it can re-enter if lowered again
```
```mermaid
flowchart LR
  F[frontier: dist changed] --> W[warp per vertex]
  W -->|nd = du + w| M[atomicMin on dist v]
  M -->|improved and flag was 0| NF[next frontier]
  NF --> F
```

### 4.5 Hand trace (weights from the drawing; synchronous rounds)
Dijkstra: dist = [0, 4, 1, 5, 7, 10]. (Settle order 0,2,1,3,4,5: d(3)=min(4+1, 1+5)=5.)

| Round | Frontier processed | Relaxations that improve | dist after |
|---|---|---|---|
| 1 | {0} | 1 <- 0+4=4, 2 <- 0+1=1 | [0,4,1,inf,inf,inf] |
| 2 | {1,2} | 3 <- min(4+1, 1+5) = 5 (1 gives 5, 2 gives 6; atomicMin keeps 5); 0 not improved | [0,4,1,5,inf,inf] |
| 3 | {3} | 4 <- 5+2 = 7 | [0,4,1,5,7,inf] |
| 4 | {4} | 5 <- 7+3 = 10 | [0,4,1,5,7,10] |
| 5 | {5} | nothing improves | final |

Matches Dijkstra. Vertex pops total = 1+2+1+1+1 = 6 = n, so no re-relaxation on this graph. Re-pops happen when a vertex is reached first by a path with few hops but high weight, and later by a path with more hops but lower weight. Concrete example (not in our graph): 0-3 with weight 10, and 0-1, 1-2, 2-3 each weight 1. Round 1 sets dist[3]=10 and dist[1]=1; round 2 sets dist[2]=2; round 3 lowers dist[3] to 3 and re-queues 3, which must propagate again to its neighbours. The counter `pops` in `sssp.cu` shows `pops/n > 1` when this occurs.

### 4.6 Work / span / traffic
- **Work:** worst case O(n*m) for Bellman-Ford; typically far less with frontiers but *not* work-efficient vs Dijkstra. This is the central trade: **extra work for parallelism**.
- **Span:** number of rounds <= n-1 (rounds = maximum number of edges on a shortest path, in the worst case). Same D-dependence as BFS.
- **Traffic:** per relaxation: read `col_idx`, `w` (coalesced), random read/atomic on `dist[v]`. Atomics on hubs serialise.

### 4.7 Taming the redundant work: delta-stepping (concept; not coded)
Meyer and Sanders, "Delta-stepping: a parallelizable shortest path algorithm". Group vertices into **buckets of width delta** by distance. Process the lowest non-empty bucket: *light* edges (weight <= delta) are relaxed repeatedly inside the bucket (parallel), *heavy* edges once when the bucket is done. delta -> infinity = Bellman-Ford (max parallelism, most redundant work); delta -> 0 ~ Dijkstra (min work, no parallelism). GPU implementations often simplify to **near/far** piles (two buckets). Choosing delta is graph-dependent (an assumption you must tune).

### 4.8 Pitfalls / when NOT to use
- **Negative weights:** `atomicMin` BF still converges unless there is a negative cycle; our code assumes positive ints and checks nothing. Negative cycles => infinite loop.
- **Integer overflow:** `INF + w` overflows. We use `0x3fffffff` and only relax from vertices with finite dist.
- **Float weights:** `atomicMin` on floats needs the int-reinterpret trick; out of scope.
- **Memory-bound but also atomic-bound** on hubs.
- If you need one SSSP on a small graph, a CPU Dijkstra is probably faster than the launch overheads.

---

## 5. Connected Components (CC)

**Problem:** label each vertex so two vertices have the same label iff they are connected (undirected graph).

### 5.1 Serial baseline
BFS/DFS from each unlabeled vertex, or **union-find** (disjoint sets): for each edge, `union(u, v)`. Near-linear work. Union-find is the code's CPU reference.

### 5.2 Why it does not map directly
DFS is inherently sequential (depth-first order). Union-find mutates a shared forest, and two unions racing on the same roots corrupt it unless done carefully.

### 5.3 Design A: label propagation
Each vertex starts with its own id as label. Repeat: `label[v] = min(label[v], labels of all neighbours)`. The minimum id floods outward one hop per round.

```
trace (synchronous, tiny graph + edge 6-7; two components {0..5} and {6,7}):
init     : 0 1 2 3 4 5 6 7
round 1  : 0 0 0 1 3 4 6 6      (v3 sees min(3,1,2,4)=1 ; v4 sees min(4,3,5)=3 ; v5 sees min(5,4)=4)
round 2  : 0 0 0 0 1 3 6 6
round 3  : 0 0 0 0 0 1 6 6
round 4  : 0 0 0 0 0 0 6 6
round 5  : unchanged -> stop (confirming round)
```
The label 0 travelled 4 hops (distance from 0 to 5), one hop per round. **Synchronous rounds = (largest distance from a component's minimum-id vertex to any vertex in it) + 1**, which is at most diameter + 1 (here both are 4, so 4 productive + 1 confirming). Final labels `[0,0,0,0,0,0,6,6]` = min id per component.

- **Work:** O(D * m) (every round touches all edges, even if most vertices are done). **Span:** O(D) rounds.
- **Great when** D is small (social graphs). **Terrible on a path graph of 100,000 vertices:** about 100,000 synchronous rounds. (`./cc --path 100000` is meant to show this; the in-place kernel can propagate several hops per round when threads happen to run in a favourable order, so the exact round count is untested and will be lower than n.)
- The code runs **in place** (asynchronous): a vertex can see a neighbour's label already updated in the same round, so it converges in <= the synchronous round count. Same answer.
- Cheap fix ideas: only reprocess vertices whose neighbours changed (frontier version); that reduces work, not span.

### 5.4 Design B: hooking + pointer jumping (Shiloach-Vishkin style)
The insight: stop propagating one hop at a time; **maintain a forest of trees, and merge whole trees**.

- `parent[v]`: pointer to another vertex in the same component. Initially `parent[v] = v` (every vertex a tree of one).
- **Hook:** for every edge (u,v), compare `parent[u]` and `parent[v]`; attach the larger under the smaller (`atomicMin(&parent[larger], smaller)`). Whole trees get glued, not just single vertices.
- **Pointer jumping (shortcutting):** `parent[v] = parent[parent[v]]`, repeated. Each pass **halves** the distance to the root, so a chain of length h flattens in about log2(h) passes. After it, every vertex points directly at its root ("star").
- Repeat hook+jump until no hook changes anything. Then every edge connects vertices with equal parent => same component.

Reference: Shiloach and Vishkin, "An O(log n) parallel connectivity algorithm". **Our code is the min-label hooking + jumping variant used on GPUs in this spirit; it is not the original PRAM algorithm** (the original has separate conditional/unconditional "star hooking" steps to *prove* the O(log n)-round bound). I do not claim that bound for our variant on adversarial inputs.

```
parent array as pointers (tiny graph + 6-7):

init       0  1  2  3  4  5  6  7        (each its own root)
hook 1     0  0  0  1  3  4  6  6        (each v lowered to min smaller neighbour label; edges read parents from BEFORE the round)
             tree: 5->4->3->1->0 ,  2->0 , 1->0 , 7->6
jump 1     0  0  0  0  1  3  6  6        (p[v] <- p[p[v]]: 3->1->0 becomes 3->0 ; 4->3->1 becomes 4->1 ; 5->4->3 becomes 5->3)
jump 2     0  0  0  0  0  0  6  6        (4->1->0 becomes 4->0 ; 5->3->0 becomes 5->0)
jump 3     unchanged -> stars
hook 2     no edge can lower any label  -> done
```
Result: **1 productive hook round + 2 productive jump rounds + confirming passes**, vs label propagation's 4 productive rounds, on a diameter-4 graph. On a path of n vertices label propagation needs about n rounds; hooking creates one long chain in the first hook, and jumping flattens it in ~log2(n) passes.

Diagram:
```
  hook (edge-parallel, thread per directed edge)        jump (vertex-parallel)
  e=(u,v): pu=parent[u], pv=parent[v]                   v: p = parent[v]
           if pu < pv: atomicMin(parent[pv], pu)            parent[v] = parent[p]
  reads: src[e], col[e] (coalesced), parent[] (random)  repeated until stable
  writes: parent[] (random atomics)
```
```mermaid
flowchart LR
  A[parent = identity] --> H[hook: atomicMin on larger parent]
  H --> J[jump until stars]
  J --> C{any hook changed a label?}
  C -->|yes| H
  C -->|no| D[done: parent is min id of component]
```

**Why correctness holds** (worth understanding): (1) `parent[v]` always holds a vertex in v's own component and never increases (atomicMin). (2) The program stops only when no edge has `parent[u] < parent[v]`; since both directions are stored, that means `parent[u] == parent[v]` for every edge, i.e. the label is constant on each component. (3) The smallest vertex of a component has `parent <= itself` and the parent is in the component, so it equals itself; hence the common label is the minimum id. Termination: the sum of labels strictly decreases when `changed` is set. Note hooking may overwrite a non-root's pointer; that can break a tree link, but never correctness, by the argument above (it can cost extra rounds).

### 5.5 Work / span / traffic
| | Work | Span (rounds) | Traffic per round |
|---|---|---|---|
| Label prop | O(D m) | D+1 | read all `col_idx` + random `label[]` read per edge = ~m random reads |
| Hook+jump | O(m) per hook round + O(n) per jump pass, #hook rounds typically small | hook rounds x (1 + log of tree height) | m edge reads (src+dst coalesced) + 2 random parent reads per edge + atomics; jump: 2 random reads per vertex |

Tiny numbers: m = 14 stored edges (7 undirected x 2). A label-prop round reads 14 neighbour labels (plus 8 own labels); 5 rounds = 70 neighbour-label reads. Hook+jump: hook round = 14 edge threads x 2 parent reads = 28; each jump pass = 8 vertices x 2 reads = 16, 3 passes = 48; the confirming hook round costs another 28. Total 28 + 48 + 28 = 104 reads vs 70 for label propagation. **At this size label propagation is cheaper**; hook+jump wins only when D is large (a path of n vertices: label prop ~ n x m reads, hook+jump ~ m + n log n). The point of the tiny example is mechanics, not speed.

### 5.6 Pitfalls / when NOT to use
- Label propagation on high-diameter graphs: do not.
- Hooking uses many atomics on low-numbered hub labels (contention); real implementations (e.g. "Afforest"-style sampling, not covered) reduce this.
- Graph must be symmetrised (both edge directions present) for the correctness argument above.
- For **strongly** connected components in directed graphs: a different, harder problem; not covered.
- If the graph fits on the CPU and you need it once, union-find is hard to beat.

---

## 6. PageRank as SpMV

**Problem:** score each vertex by importance: a vertex is important if important vertices link to it. Reference: Page, Brin, Motwani, Winograd, "The PageRank Citation Ranking: Bringing Order to the Web".

### 6.1 Serial baseline (power iteration)
```
r = 1/N for all
repeat T times (or until change < eps):
    for each vertex v:
        r_new[v] = (1-d)/N + d * sum over in-neighbours u of r[u] / outdeg[u]
```
`d` = damping (0.85 typical). Vertices with out-degree 0 ("dangling") would leak rank; fix: spread their rank uniformly (`+ d * dangling / N`).

### 6.2 Why it is almost already parallel (and what is hard)
Each `r_new[v]` is independent given the old `r` (Jacobi style): perfectly parallel across v. The difficulty is not dependence but **irregular memory access and load balance**: the inner sum has length = in-degree(v), which is power-law.

### 6.3 The insight: this is a sparse matrix-vector product
Let P be the N x N matrix with `P[v][u] = 1/outdeg[u]` if u->v. Then `r_new = (1-d)/N * 1 + d * P r` (+ dangling term). One PageRank iteration = **one SpMV** `y = P x` where `x[u] = r[u]/outdeg[u]` (precomputed per vertex, one tiny kernel). The CSR of P's rows is the **in-edge CSR** (transpose of the graph). So all the SpMV mapping knowledge from the sparse-linear-algebra module applies. "Pull" form: each output reads its inputs; **no atomics** on the output (the "push" form, scatter `r[u]/deg` into out-neighbours, needs `atomicAdd` on floats and gives non-deterministic rounding).

### 6.4 Diagram

```
 in-edge CSR (rows = destination v)               x[u] = r[u]/outdeg[u]
 row v:  [ u1 u2 u3 ... ]  -- gather -->  x[u1], x[u2], x[u3]   (random reads)
                                         |
   scalar mapping: thread t -> row v      sum sequentially
   warp mapping  : warp  w -> row v       lane l sums entries l, l+32, ...
                                          then shuffle-reduce 16,8,4,2,1 -> lane 0 writes r_new[v]
```
```mermaid
flowchart LR
  R[r old] --> X[kernel 1: x = r / outdeg, dangling sum]
  X --> S[kernel 2: SpMV pull over in-edge CSR]
  S --> RN[r new = (1-d)/N + d*(sum + dangling/N)]
  RN -->|swap| R
```

### 6.5 Hand trace (4 vertices, d = 0.85)
Edges: 0->1, 0->2, 1->2, 2->0, 3->2. Out-degrees [2,1,1,1]. In-neighbours: 0:{2}, 1:{0}, 2:{0,1,3}, 3:{}. In-edge CSR: `row = [0,1,2,5,5]`, `col = [2, 0, 0,1,3]`. `(1-d)/N = 0.0375`. Start r = 0.25 each.

Iteration 1: x = r/outdeg = [0.125, 0.25, 0.25, 0.25].
- r0 = 0.0375 + 0.85 * x[2] = 0.0375 + 0.2125 = **0.25**
- r1 = 0.0375 + 0.85 * x[0] = 0.0375 + 0.10625 = **0.14375**
- r2 = 0.0375 + 0.85 * (x0+x1+x3) = 0.0375 + 0.85*0.625 = **0.56875**
- r3 = 0.0375 (no in-edges) = **0.0375**
Sum = 1.0 (good invariant: no dangling vertices here).

Iteration 2: x = [0.125, 0.14375, 0.56875, 0.0375].
- r0 = 0.0375 + 0.85*0.56875 = **0.5209375**
- r1 = 0.0375 + 0.85*0.125 = **0.14375**
- r2 = 0.0375 + 0.85*(0.125 + 0.14375 + 0.0375) = **0.2978125**
- r3 = **0.0375**; sum = 1.0.
`./pagerank --tiny` prints these (float precision, ~7 digits).

### 6.6 Work / span / traffic
- **Work per iteration:** O(n + m). **Span per iteration:** O(log maxdeg) (the reduction), times T iterations. Iterations needed for tolerance eps ~ log(eps)/log(d) (the contraction factor is d).
- **Bytes per iteration (float/int, rough):** CSR `4(n+1) + 4m`, gather `x`: `4m` (random, effective more), write r: `4n`, kernel 1 reads r and outdeg and writes x: `12n`. Total ~ `8m + 20n`. Flops ~ `2m`. Intensity ~ 0.25 flop/byte or less => **bandwidth-bound** (roofline module). Tiny graph: m=5, n=4: ~ 40 + 80 = 120 bytes by the formula (illustrative accounting).
- **Mapping choice:** scalar (one thread/row) is fine when in-degrees are uniform and small (a few); warp/row pays off for medium-to-large degrees; for extreme skew use merge-path / edge-balanced SpMV (Merrill and Garland, "Merge-based parallel sparse matrix-vector multiplication"). See also Bell and Garland, "Efficient Sparse Matrix-Vector Multiplication on CUDA".

### 6.7 Pitfalls / when NOT to use
- Float `atomicAdd` (push form) is non-deterministic in rounding; pull avoids it.
- Dangling vertices must be handled or the rank mass leaks (sum(r) drifts below 1). The code checks `sum(r)`.
- fp32 accumulation over huge in-degree: error grows; compensate with double or Kahan if tolerance is tight.
- Convergence is the same as CPU; GPU does not change iteration count. If you only need top-k, other algorithms may need fewer iterations.
- Warp-per-row on a graph where nearly all rows have degree 1-3 wastes ~90% of lanes.

---

## 7. Putting the five together

| Algorithm | Serial work | GPU design trick | GPU work | Span driver | Memory behaviour |
|---|---|---|---|---|---|
| BFS | O(n+m) | frontier + atomicCAS claim | O(n+m) | diameter D | random `dist` reads |
| Dir-opt BFS | O(n+m) | bottom-up + early exit | <= O(D m) worst, often << m | D | regular scan, no atomics |
| SSSP | O((n+m) log n) | worklist relaxation + atomicMin | up to O(nm), usually much less | rounds ~ hops on shortest paths | random + atomic `dist` |
| CC (LP) | O(m alpha) | min label flood | O(D m) | D | random label reads |
| CC (SV-style) | O(m alpha) | hook trees + pointer jump | O(m) x rounds | ~ rounds x log h | atomics + random parents |
| PageRank | O(T(n+m)) | SpMV in-edge CSR | O(T(n+m)) | T x log deg | gather `x[u]` |

(alpha = inverse Ackermann; effectively constant.)

**Big lesson:** parallel graph algorithms usually *trade extra work for shorter span*, or *trade extra memory (transpose, queues) for fewer irregular accesses*. When the extra work is larger than the parallelism you gain (high-diameter, tiny frontiers), the GPU loses.

---

## 8. Load imbalance, degree skew, and warp-centric mapping

### 8.1 The problem in numbers
Threads in a warp run in lock-step, so a warp finishes when its **slowest** lane does. With **thread-per-vertex**, lane time ~ degree of its vertex.

Example: a warp of 32 vertices, 31 with degree 1 and one hub with degree 1000.
- Useful edge visits: 31 + 1000 = 1031.
- Lane-slots occupied: 32 lanes x 1000 steps = 32,000.
- Utilisation = 1031 / 32,000 ~ **3.2%**.
And the SM cannot move on until that warp ends; blocks with a hub stall their SM while others idle (inter-block imbalance, on top of intra-warp imbalance).

### 8.2 Warp-centric mapping (idea from Hong et al., "Accelerating CUDA Graph Algorithms at Maximum Warp")
Assign a **whole warp to one vertex**; lanes stride through its adjacency list:
```
for (e = row[u] + lane; e < row[u+1]; e += 32) ...
```
Hub (degree 1000): ceil(1000/32) = 32 steps, with the last step 1000 mod 32 = 8 lanes active... utilisation 1000/(32x32) = 97.7%. Degree-1 vertex: 1 step, 1 of 32 lanes busy: 3.1%.
Memory: lanes read consecutive `col_idx` words = coalesced.

```
thread-per-vertex            warp-per-vertex
 lane0: v0 |.|                warp: v0 [lane0 ]
 lane1: v1 |.|                warp: v1 [lane0 ]  <- wasteful for tiny degrees
 lane2: v2 |||||||||||||| hub warp: v2 [l0 l1 ... l31] [l0 l1 ... l31] ... (32 steps)
 ...    others idle           all lanes busy, coalesced
```

### 8.3 Degree-aware dispatch (the production answer)
No single mapping wins; **bin by degree**:

| Degree range | Mapping | Why |
|---|---|---|
| < ~32 | thread per vertex (or several vertices per warp) | no idle lanes |
| ~32 .. ~1000s | warp per vertex | lanes share list |
| very large | block (or several blocks) per vertex | one warp is still too slow for a million-edge hub |

Alternative: **edge-balanced / merge-path** mapping: give every thread an equal slice of the *edge* array and use binary search on `row_ptr` to find which vertex each slice belongs to. Perfect balance regardless of skew, at the cost of a search and more complex code (Merrill and Garland, "Merge-based parallel sparse matrix-vector multiplication"; for BFS see Merrill, Garland, Grimshaw, "Scalable GPU Graph Traversal"; a full framework: Wang et al., "Gunrock: A High-Performance Graph Processing Library on the GPU").

### 8.4 Atomic contention on hubs
Skew also hurts atomics: thousands of threads `atomicMin`/`atomicCAS`/`atomicAdd` on the same hub address serialise in the memory system. Mitigations: cheap non-atomic read first (we do `if (dist[v]==-1 && atomicCAS...)`), warp-aggregated atomics (one atomic per warp via `__ballot_sync`/`__popc`), or bottom-up traversal that needs no atomics at all.

### 8.5 Experiment to run (needs a GPU; I report no numbers)
`./bfs 1000000 8 1.0` vs `./bfs 1000000 8 3.0`. Same n and average degree, but skew 3 piles edges onto low ids. Predict (from section 8.1) which of "top-down thread/vertex" vs "top-down warp/vertex" widens its gap, then measure.

---

## 9. Choosing an algorithm: a decision guide

- **Is the graph high-diameter (road network, mesh)?** Prefer CPU or algorithms with fewer, fatter rounds (hook+jump for CC; delta-stepping with large delta for SSSP). Frontier BFS will launch thousands of tiny kernels.
- **Small-world / power-law?** Direction-optimising BFS, warp or degree-binned mapping, LP is fine for CC.
- **Do you run it many times on the same graph?** Then preprocessing (sorting by degree, reordering for locality, building the transpose) pays back. One-off? Build cost and host-device copy may exceed the compute.
- **Does it fit on one GPU?** CSR is ~ 8 bytes per edge (4 col + 4 weight) plus transposes. A graph with 4 billion edges exceeds 32-bit indexing and most GPU memory.

## 10. How to run the code

All programs share `code/graph_common.h` (CSR builder, generator, CPU references), so build inside `code/`:

```bash
cd code
nvcc -O2 -std=c++17 -o bfs      bfs.cu
nvcc -O2 -std=c++17 -o sssp     sssp.cu
nvcc -O2 -std=c++17 -o cc       cc.cu
nvcc -O2 -std=c++17 -o pagerank pagerank.cu
./bfs --tiny; ./sssp --tiny; ./cc --tiny; ./pagerank --tiny   # compare with the traces above
python3 trace_examples.py                                   # CPU-only: prints all traces
./bfs 1000000 8 1.0 ; ./bfs 1000000 8 3.0                   # uniform vs skewed
./cc --path 100000                                          # label propagation's worst case
```
Add `-arch=sm_XX` for your GPU if the default is not right. Every program prints PASS/FAIL versus its CPU reference. `-DNDEBUG` is irrelevant; there are no asserts.

Overflow caution: global warp ids are computed in 64-bit, but `int` vertex ids and `int` grid sizes still limit graphs to roughly 2^31 vertices/edges. The `__threadfence()` calls in `sssp.cu` (between `atomicMin` and the `flag` exchange, and after clearing `flag`) were added during review to avoid a lost re-queue under the CUDA memory model; like everything here they are untested.

Known design simplifications (so you do not mistake them for oversights): host reads one counter per level (a sync per level; production code uses device-side loop control or CUDA graphs); no degree binning; no multi-GPU; vertex ids are `int`; generator is a simple skew model (`v = n * U^skew`), not a real power-law (e.g. RMAT) generator.

## 11. Further reading (titles only)
- Beamer, Asanovic, Patterson, "Direction-Optimizing Breadth-First Search".
- Merrill, Garland, Grimshaw, "Scalable GPU Graph Traversal".
- Hong, Kim, Oguntebi, Olukotun, "Accelerating CUDA Graph Algorithms at Maximum Warp".
- Wang et al., "Gunrock: A High-Performance Graph Processing Library on the GPU".
- Meyer and Sanders, "Delta-stepping: a parallelizable shortest path algorithm".
- Shiloach and Vishkin, "An O(log n) parallel connectivity algorithm".
- Page, Brin, Motwani, Winograd, "The PageRank Citation Ranking: Bringing Order to the Web".
- Bell and Garland, "Efficient Sparse Matrix-Vector Multiplication on CUDA".
- Merrill and Garland, "Merge-based parallel sparse matrix-vector multiplication".
- Cormen, Leiserson, Rivest, Stein, "Introduction to Algorithms" (BFS, Dijkstra, Bellman-Ford, union-find).
