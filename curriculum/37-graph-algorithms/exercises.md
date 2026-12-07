# Module 37 - Exercises and Quiz

Graded: E1-E3 easy (paper), E4-E6 medium (paper + reasoning), E7-E8 medium (derive), E9-E10 hard (design/code). Answers are at the bottom; try first. Numbers in the answers were checked with small Python scripts (no GPU used).

---

## Exercises

### E1 (easy) Build CSR by hand
Directed graph, n = 4: edges 0->1, 0->3, 1->2, 3->2, 3->0. Write (a) the out-edge `row_ptr` and `col_idx` (neighbours sorted ascending), (b) the in-edge CSR (the transpose) that PageRank and bottom-up BFS use.

### E2 (easy) Top-down BFS trace
Undirected graph, n = 6, edges 0-1, 0-2, 0-3, 1-4, 2-4, 4-5. BFS from 0. For each level give the frontier and the number of edges examined (sum of degrees of the frontier). Which vertex is discovered by two frontier vertices in the same level, and what instruction makes that safe?

### E3 (easy) Thread-per-vertex utilisation
A warp holds 32 vertices: 30 of degree 1, one of degree 64, one of degree 2. (a) With thread-per-vertex, how many steps does the warp take, and what fraction of lane-slots do useful work? (b) With warp-per-vertex, what is the utilisation while processing the degree-64 vertex, and while processing a degree-1 vertex?

### E4 (medium) Why bottom-up can win
A unvisited vertex has 40 neighbours; 10 of them are on the current frontier, placed uniformly at random in its list. (a) Expected number of neighbours scanned in bottom-up before the first hit? (b) How many edges does a top-down step spend on those same 40 edges when it processes the frontier members? Why is the comparison not entirely fair to top-down? (Hint: top-down only pays for the frontier's edges, not for v.)

### E5 (medium) SSSP: synchronous relaxation rounds
Undirected, weights: 0-1 (2), 0-2 (7), 1-2 (3), 1-3 (8), 2-3 (1), 3-4 (4). Source 0. (a) Run Dijkstra: final distances. (b) Run frontier Bellman-Ford with synchronous rounds (each round reads distances from the start of the round, keeps a min). List dist and next frontier per round. (c) Count total "vertex pops". Is it more than n? Why?

### E6 (medium) Connected components: two algorithms
Undirected path 0-2-1-4-3 (edges 0-2, 2-1, 1-4, 4-3), n = 5. (a) Trace synchronous label propagation until no change. (b) Trace hook + pointer jumping (hook: for every directed edge (u,v) with parent[u] < parent[v], set parent[v] = min over such candidates, using parents from the start of the round; then jump until stable). How many productive hook rounds? (c) Which has fewer rounds here, and for what graph family does the gap become huge?

### E7 (medium) PageRank with a dangling vertex
3 vertices, edges 0->1, 1->2; vertex 2 has no out-edges. d = 0.85, start r = 1/3 each. Compute one iteration with dangling mass spread uniformly: `r_new[v] = (1-d)/N + d*(sum_in r[u]/outdeg[u] + dangling/N)`. Verify the sum is 1. What happens to sum(r) if you forget the dangling term?

### E8 (medium) Traffic estimate
For a graph with n = 10^6 vertices and m = 8x10^6 stored edges, using the formula in README 6.6 (`~8m + 20n` bytes per PageRank iteration), estimate bytes per iteration and the time per iteration on a GPU with bandwidth B GB/s (symbolic, then plug B = 500 as an illustrative number only). State two reasons the real time is likely higher.

### E9 (hard) Degree-binned frontier expansion
Design (pseudo-code or CUDA) a top-down BFS step that handles skew: split the frontier into three bins by degree (< 32, 32..1023, >= 1024) and launch thread, warp and block-per-vertex kernels. (a) How do you build the bins in one pass with atomics or a scan? (b) What are the costs (extra kernels, extra memory)? (c) When is it not worth it?

### E10 (hard) Warp-aggregated frontier push
In `td_warp`, every discovered vertex does its own `atomicAdd(fout_n, 1)`. Rewrite the push so one lane per warp performs one atomic for all lanes that discovered something in the current loop iteration, using `__ballot_sync`, `__popc`, `__ffs`/lane masks and `__shfl_sync`. Argue why it is correct and what it saves. Extra: it still has an `atomicAdd(mf_out, ...)` per vertex; fix it the same way.

---

## Quiz (answers below)

Q1. In CSR, how do you get the degree of vertex v, and what array is `row_ptr` the prefix sum of?
Q2. Why is `atomicCAS(&dist[v], -1, level+1)` used in top-down BFS rather than `if (dist[v]==-1) dist[v]=level+1`?
Q3. What graph property makes frontier-based BFS bad on GPUs?
Q4. Bottom-up BFS needs what extra data on a directed graph?
Q5. Why does SSSP on GPUs do more total work than Dijkstra, and what knob in delta-stepping controls the trade-off?
Q6. How many rounds does label propagation need, in terms of graph quantities?
Q7. What does pointer jumping do to a chain of length h, in how many passes?
Q8. Why is PageRank "pull" preferred over "push" on a GPU?
Q9. Why is PageRank bandwidth-bound? Give the rough arithmetic intensity.
Q10. Name two mappings for load-balancing skewed degrees and one cost of each.

---

## Answers

### E1
(a) Out-edges: 0:[1,3], 1:[2], 2:[], 3:[0,2]. `row_ptr = [0,2,3,3,5]`, `col_idx = [1,3,2,0,2]`. (Degrees 2,1,0,2; exclusive scan 0,2,3,3,5.)
(b) In-edges: 0:{3}, 1:{0}, 2:{1,3}, 3:{0}. `row_ptr = [0,1,2,4,5]`, `col_idx = [3,0,1,3,0]`.

### E2
Degrees: 0:3, 1:2, 2:2, 3:1, 4:3, 5:1 (sum 12 = 2 x 6 edges).
- Level 0: {0}, 3 edges -> discovers 1,2,3.
- Level 1: {1,2,3}, 2+2+1 = 5 edges -> discovers 4 (from both 1 and 2).
- Level 2: {4}, 3 edges -> discovers 5.
- Level 3: {5}, 1 edge -> nothing. Total 3+5+3+1 = 12 = m.
Vertex 4 is reached by 1 and 2 in the same level; `atomicCAS(-1 -> level+1)` lets exactly one thread succeed (and enqueue it).

### E3
(a) Lane time = degree, so the warp takes 64 steps. Useful work = 30 + 64 + 2 = 96 edge visits; lane-slots = 32 x 64 = 2048; utilisation = 96/2048 = 4.7%.
(b) Degree 64: 2 steps x 32 lanes = 64 slots, 64 used = 100%. Degree 1: 1 step, 1 lane of 32 = 3.1%. (Hence binning by degree.)

### E4
(a) For f marked items among N slots in random order, expected position of the first marked one = (N+1)/(f+1) = 41/11 ~ 3.7 neighbours (roughly 1/p = 4 for p = 25%).
(b) Top-down never scans v's list. It reaches v through the 10 frontier neighbours: each of them examines its edge to v, one CAS wins and 9 find v already claimed (the cheap `dist[v] == -1` pre-check usually skips the CAS). So v costs 10 edge examinations top-down versus ~3.7 bottom-up. The comparison is not fair at the level of a whole step: top-down also pays for frontier edges that lead to already-visited vertices, while bottom-up loses badly when the frontier is tiny, because then most unvisited vertices scan their entire list and find nothing. That is why the switch compares m_f with m_u / alpha.

### E5
(a) Dijkstra: d = [0, 2, 5, 6, 10] (d2 = min(7, 2+3) = 5; d3 = min(2+8, 5+1) = 6; d4 = 6+4 = 10).
(b) Rounds:
1. process {0}: dist [0,2,7,inf,inf], next {1,2}
2. process {1,2}: from 1 (2): v2 -> 5, v3 -> 10; from 2 (7): v3 -> 8. Keep min: dist [0,2,5,8,inf], next {2,3}
3. process {2,3}: from 2 (5): v3 -> 6; from 3 (8): v4 -> 12. dist [0,2,5,6,12], next {3,4}
4. process {3,4}: from 3 (6): v4 -> 10; from 4 (12): nothing. dist [0,2,5,6,10], next {4}
5. process {4}: nothing improves; next empty.
(c) Pops: 1 + 2 + 2 + 2 + 1 = 8 > n = 5. Vertices 2, 3, 4 were popped (and propagated) with non-final distances (2 had 7 before 5; 3 had 8 before 6; 4 had 12 before 10). That is the redundant work parallelism costs; Dijkstra settles each vertex once.

### E6
(a) Label propagation (synchronous): init [0,1,2,3,4]; r1 [0,1,0,3,1]; r2 [0,0,0,1,1]; r3 [0,0,0,1,0]; r4 [0,0,0,0,0]; r5 unchanged. 4 productive rounds (+1 confirming).
(b) Hook 1 gives [0,1,0,3,1] (jump changes nothing); hook 2 gives [0,0,0,1,1], jump -> [0,0,0,0,0]; hook 3 changes nothing. **2 productive hook rounds** (+ confirming).
(c) Hook+jump needs fewer here (2 vs 4). The gap is huge on high-diameter graphs: long paths, road networks, meshes (label propagation ~ diameter rounds; hook+jump roughly log of the tree height per hook round, with the caveat that our variant has no O(log n) guarantee).

### E7
Dangling = r2 = 1/3. base = 0.15/3 = 0.05. dangling/N = 1/9 = 0.1111.
- r0: no in-edges: 0.05 + 0.85 x (0 + 0.1111) = 0.05 + 0.09444 = 0.14444
- r1: in-neighbour 0 (outdeg 1): 0.05 + 0.85 x (1/3 + 0.1111) = 0.05 + 0.85 x 0.44444 = 0.42778
- r2: in-neighbour 1 (outdeg 1): 0.05 + 0.85 x (1/3 + 0.1111) = 0.42778
Sum = 0.14444 + 0.42778 + 0.42778 = 1.0. Without the dangling term the sum would be 3 x 0.05 + 0.85 x (1/3 + 1/3) = 0.15 + 0.5667 = 0.7167: mass leaks every iteration and keeps shrinking.

### E8
Bytes ~ 8 x 8x10^6 + 20 x 10^6 = 64x10^6 + 20x10^6 = 84x10^6 bytes = 84 MB. Time >= bytes / B = 84e6 / (B x 10^9) s = 0.084/B s... with B = 500 GB/s: 84e6 / 500e9 = 1.68e-4 s = 0.168 ms (illustrative lower bound, not a measurement). Real time is higher because (1) the gather `x[u]` is random: each 4-byte read can drag a 32-byte sector, so effective gather traffic is up to ~8x the 4m term (cache hits reduce this); (2) load imbalance and launch overhead (two kernels + a memset per iteration), plus reaching only a fraction of peak bandwidth.

### E9
(a) One pass: a classify kernel reads `deg(u)` for each frontier vertex and does a warp-aggregated `atomicAdd` into one of three bin counters/arrays; or three flagged arrays and three scans (stream compaction from the compaction example). (b) Costs: 1 classify kernel + up to 3 expansion kernels per level, extra O(frontier) memory for bins, more host/device syncs; tiny levels pay launch overhead x 4. (c) Not worth it when degrees are near uniform (road networks, meshes), when the graph is small, or when the frontier is mostly tiny. A single warp-per-vertex kernel (or edge-balanced search) may do as well.

### E10
Sketch inside the loop, with all 32 lanes executing the same iteration structure (the loop trip count differs per lane, so make the push happen where the whole warp participates, e.g. loop `for (base = row[u]; base < row[u+1]; base += 32)` so all lanes of the warp are active together since the warp works on the same vertex):
```
int e = base + lane;
bool found = false; int v;
if (e < end) { v = col[e]; found = (dist[v]==-1 && atomicCAS(&dist[v],-1,level+1)==-1); }
unsigned m = __ballot_sync(0xffffffffu, found);
int cnt = __popc(m);
int start = 0;
if (lane == __ffs(m) - 1 && cnt) start = atomicAdd(fout_n, cnt);   // leader only; guard m != 0
start = __shfl_sync(0xffffffffu, start, __ffs(m) - 1);              // broadcast (needs m != 0)
if (found) fout[start + __popc(m & ((1u << lane) - 1))] = v;
```
Guard the `__ffs`/shuffle when `m == 0` (skip the whole block with `if (m)`, which is warp-uniform because `m` is identical in all lanes). Correctness: each found lane gets a distinct slot start + (number of found lanes below it). Saves up to 31 of 32 atomics per iteration. For `mf_out`, sum the degrees of found lanes with a warp reduction (`__shfl_down_sync`) and let the leader add once.
(This sketch is uncompiled and untested, like the code in `code/`.)
Note: `code/bfs.cu` does not do this. Its loop `for (e = row[u]+lane; e < end; e += 32)` lets lanes drop out on the last iteration, which is unsafe for `__ballot_sync` with a full mask; the `base`-stepping loop above keeps all 32 lanes in the loop together (all lanes share the same vertex, so the trip count is warp-uniform).

### Quiz answers
A1. `row_ptr[v+1] - row_ptr[v]`; `row_ptr` is the exclusive prefix sum of the degree array (length n+1, last entry = m).
A2. The check-then-set races: two threads can both see -1 and both enqueue v. CAS makes exactly one succeed.
A3. Large diameter (many levels => many tiny kernel launches, little parallelism per level).
A4. The transpose (in-edge CSR / CSC), so an unvisited vertex can look at who points to it.
A5. Parallel relaxation lets vertices propagate non-final distances (re-relaxations); Dijkstra settles each vertex once but is sequential. The bucket width delta controls it: large delta ~ Bellman-Ford (parallel, more redundant work), small delta ~ Dijkstra (less work, less parallelism).
A6. For synchronous propagation: (largest distance from the component's minimum-id vertex) + 1 rounds, at most diameter + 1 (the +1 confirms no change). The in-place GPU kernel can be faster.
A7. It halves distance to the root each pass (`p[v] <- p[p[v]]`), so about log2(h) passes.
A8. Pull has each output written by one thread (no atomics, deterministic summation order within a row, no write conflicts); push scatters with float `atomicAdd`, which is contended on hubs and non-deterministic in rounding.
A9. About 2m flops against ~8m+ bytes -> ~0.25 flop/byte or less, far below the compute/bandwidth ratio of GPUs, so memory bandwidth limits it.
A10. Examples: warp-per-vertex (wastes lanes on low-degree vertices); degree binning (extra classification kernels/memory, more launches); edge-balanced merge-path (binary search overhead and more complex code); block-per-vertex (wasteful for anything but hubs).
