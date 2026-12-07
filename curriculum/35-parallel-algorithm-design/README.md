# Module 35 - Parallel Algorithm Design: How to Turn a Serial Algorithm into a GPU Algorithm

> Honesty note: the code in `code/` was written in an environment with no CUDA compiler or GPU. It has NOT been compiled or run. Every kernel has a CPU reference check built in, so the first thing to do on your machine is build and look for `OK` lines; fix any typos you find. All numbers in this README are formulas or hand-traced tiny examples, not benchmarks. Any speed statements are qualitative.

You asked for algorithms so you can understand the *design*. So this module is organised around one habit: for every algorithm we walk the same seven steps.

1. The serial baseline.
2. Why it does not map to a GPU directly.
3. The design insight (the redesign).
4. A diagram of data movement and thread mapping.
5. Work/span and memory-traffic analysis, with a tiny example traced by hand.
6. A runnable implementation (`code/`).
7. Pitfalls and when NOT to use it.

First we build the vocabulary (Part A), then a decision process (Part B), then four full redesigns (Part C).

---

## Part A - The vocabulary of parallel design

### A1. Work, span, parallelism
Model a computation as a DAG (directed acyclic graph): nodes are operations, edges are "must happen before".

- **Work W** (also T1): total number of operations = time on ONE processor.
- **Span D** (also depth, critical path, T-infinity): length of the longest dependency chain = time with INFINITE processors.
- **Parallelism** = W / D: the average number of operations you could do at once. If this is smaller than the number of cores, extra cores sit idle.

Example: summing n numbers serially: W = n-1 adds, D = n-1 (each add depends on the previous). Summing with a balanced tree: W = n-1 still, D = ceil(log2 n). Same work, much shorter span. That is the whole game.

### A2. Brent's theorem (greedy scheduling bound)
With p processors and a scheduler that never idles when work is available:

    max(W/p, D)  <=  T_p  <=  W/p + D

Read it as: time is at least the work divided by the machines, and at least the critical path; and a greedy schedule is never worse than the sum. Practical consequences:

- If p is small, W/p dominates: **the total amount of work matters**, so a work-inefficient algorithm (extra operations to shorten D) loses.
- If p is huge, D dominates: **span matters**.
- A GPU has tens of thousands of resident threads, but each does little per step, so you need BOTH W close to the best serial algorithm AND small D.

Worked numbers (`code/work_span.py`): reduction of n = 1024, W = 1023, D = 10.
p = 1: T <= 1033. p = 32: T <= 1023/32 + 10 = 41.97. p = 256: T <= 14.0. p = 1024: T <= 11.0.
Going from 256 to 1024 processors barely helps (14 -> 11) because the span floor of 10 is reached.

The "Brent trick" in practice: do NOT use one thread per element. Let each thread first add several elements serially (cheap, no sync), then do the tree on the partial sums. That reduces idle threads and total overhead (see reduction kernel V2).

### A3. Amdahl and Gustafson
- **Amdahl's law** (fixed problem size; note this p is a fraction, unlike the processor count p in Brent's bound): if fraction p of the original runtime can be parallelised over N processors,
  speedup S = 1 / ((1 - p) + p/N). Limit as N grows: 1/(1 - p).
  Numbers: p = 0.90: N = 2 -> 1.818, N = 10 -> 5.263, N = 100 -> 9.174, N -> infinity -> 10.
  Lesson: the 10% serial part (often host-side code, PCIe copies, kernel launches, a final reduction) caps you at 10x no matter the GPU.
- **Gustafson's law** (problem grows with the machine): if s is the serial fraction of the *parallel* run, scaled speedup = N - (N-1)s.
  s = 0.10, N = 10 -> 9.1; N = 100 -> 90.1.
  Lesson: GPUs are typically used to solve BIGGER problems, in which case the serial fraction often shrinks, and the pessimism of Amdahl is relaxed.

Use Amdahl to decide "is it worth porting this part?" and Gustafson to decide "can I scale the problem up?".

### A4. Decomposition: data vs task parallelism
- **Data parallelism**: same operation on many data items (vector add, reduction, histogram). Maps perfectly to SIMT. This is what GPUs are for.
- **Task parallelism**: different operations at once (e.g. decode video while computing features). On a GPU this is expressed with *streams* and by running different kernels concurrently; within a kernel it is usually warp specialisation. Coarse, few tasks.
- **Pipeline parallelism**: stages connected by queues; on GPU, overlap copy and compute with streams.
- **Recursive/divide-and-conquer**: split, solve halves, combine (merge sort, scan trees). The combine step is where the span goes.

Rule of thumb: first look for data parallelism across independent elements; if absent, look for a *reformulation* (scan, reduction, sorting-based) that exposes it. That is what the four redesigns below do.

### A5. Choosing the thread-to-data mapping
Four common mappings:

| Mapping | Thread i handles | Good for | Danger |
|---|---|---|---|
| One thread per output element | out[i] | elementwise, gather, stencil | uneven cost per element -> divergence |
| Grid-stride loop | i, i+G, i+2G... | any size, reductions, histogram | none big; the default |
| One thread per input, scatter | writes to computed address | merge-by-rank, histogram | write conflicts / atomics |
| One warp or block per row/segment | cooperative on a chunk | irregular segments (sparse rows, graph vertices) | idle lanes if segments are short |

Choose the mapping so that (a) consecutive threads touch consecutive addresses (coalescing), (b) threads in a warp do the same amount of work, (c) the number of threads is large enough to hide latency (thousands), (d) write destinations do not collide, or collisions are handled by atomics/privatization.

### A6. Divergence and memory-access thinking (the two questions to ask of every line)
1. **Divergence**: within one warp of 32 threads, do all lanes take the same branch and the same trip count? If lane 0 takes `if` and lane 1 `else`, both paths run one after the other. Problem is the *pattern*: `tid % 2 == 0` splits every warp; `tid < 64` splits no warp (warps 0,1 all true, rest all false).
2. **Memory**: for a warp's load `a[f(tid)]`, how many distinct 32-byte/128-byte segments does it touch? Contiguous = 1-4 transactions (coalesced). Strided or random = up to 32. For shared memory: do two lanes hit the same bank (32 banks, 4 bytes wide) with different addresses? That is a bank conflict and serialises.
3. **Arithmetic intensity** = FLOPs / bytes moved. Most of this module's kernels are memory-bound: time ~ bytes / bandwidth. So always count bytes. (Module 20 covers the roofline model formally.)

---

## Part B - The design decision flowchart

```mermaid
flowchart TD
  S[Serial algorithm] --> Q1{Are iterations or elements independent?}
  Q1 -- yes --> M1[Embarrassingly parallel: one thread per element, grid-stride loop]
  Q1 -- no --> Q2{Loop-carried dependency of a known shape?}
  Q2 -- "associative combine (a+b)" --> R[Reduction tree / Scan]
  Q2 -- "writes to data-dependent address" --> Q3{Collisions possible?}
  Q3 -- yes --> H[Atomics, then privatize in shared memory, then merge]
  Q3 -- no --> SC[Compute address in parallel via scan or rank, then scatter]
  Q2 -- "needs order between two sorted lists" --> MR[Rank / merge path]
  Q2 -- "truly sequential (state machine)" --> Q4{Can state be made associative, or many independent instances?}
  Q4 -- yes --> PS[Parallel over instances, or lift to a monoid and scan]
  Q4 -- no --> CPU[Keep on CPU or accept low parallelism]
  M1 --> C1{Is W close to serial W?}
  R --> C1
  H --> C1
  SC --> C1
  MR --> C1
  PS --> C1
  C1 -- no, much more --> C2[Trade: reduce work with per-thread serial chunks - Brent]
  C1 -- yes --> C3{Memory access coalesced? warp divergence low?}
  C2 --> C3
  C3 -- no --> C4[Remap threads, stage through shared memory, sort/bucket the data]
  C3 -- yes --> C5[Measure with profiler: memory-bound or compute-bound?]
  C4 --> C5
```

In words, the questions in order: (1) Where is the independence? (2) If a dependency exists, is it an associative one (reduce/scan)? (3) Is the output location known up front, or does it depend on the data (then compute it with scan/rank)? (4) What is W compared to the best serial W? (5) Is memory coalesced and divergence low? (6) Measure.

---

## Part C - Four worked redesigns

Throughout: n = number of elements, B = block size (threads per block), a warp = 32 threads, the code uses `int` so CPU comparison is exact.

### C1. Reduction (sum of n numbers)

**1. Serial baseline**
```
sum = 0
for i in 0..n-1: sum += a[i]
```
W = n-1, D = n-1.

**2. Why it does not map directly**
Every iteration reads `sum` written by the previous one: a loop-carried dependency. Naive "every thread does sum += a[i]" is a data race. Adding `atomicAdd` per element is correct but all threads serialise on ONE address: span becomes ~n again.

**3. Design insight**
Addition is associative, so the order of combination can be a balanced tree instead of a chain. Pair up elements, add pairs in parallel, repeat on the halves: ceil(log2 n) rounds. Between rounds we need a barrier (`__syncthreads()`), so the tree lives inside one block (shared memory); blocks combine their totals with one `atomicAdd` each (or a second kernel).

Second insight (design for the hardware): there are two ways to pair elements.
- *Interleaved* (V1): in round s (s=1,2,4..), thread tid with `tid % (2s) == 0` adds `x[tid+s]`. Active threads are 0,2,4.. then 0,4,8.. : spread through every warp -> warps stay alive with few useful lanes (divergence) for many rounds.
- *Sequential addressing* (V2): in round with stride st = B/2, B/4, .., 1, threads `tid < st` add `x[tid+st]`. Active threads are always the low ids, so entire warps drop out cleanly, and neighbours access neighbouring addresses.

**4. Diagram (n = 8, sequential addressing; one block of 4 active threads)**
```
index:     0   1   2   3   4   5   6   7
start:     3   1   7   0   4   1   6   3
st=4:     t0:0+4  t1:1+5  t2:2+6  t3:3+7      (threads 0-3 active)
after:     7   2  13   3   .   .   .   .
st=2:     t0:0+2  t1:1+3                        (threads 0-1 active)
after:    20   5   .   .
st=1:     t0:0+1                                (thread 0 active)
after:    25
```
Data movement: each round halves the number of live values; only the live prefix of shared memory is touched.

**5. Hand trace and analysis**
Input [3,1,7,0,4,1,6,3]. st=4: 3+4=7, 1+1=2, 7+6=13, 0+3=3. st=2: 7+13=20, 2+3=5. st=1: 20+5=25. Check: 3+1+7+0+4+1+6+3 = 25. Correct.
- Work: 4+2+1 = 7 = n-1 adds (work-efficient: equal to serial).
- Span: log2(8) = 3 rounds (+ barriers).
- General: W = n-1, D = ceil(log2 n), parallelism ~ n/log n.
- Memory traffic: read n elements once from global memory (4n bytes for int), write ~ one int per block. Time floor ~ 4n / bandwidth. The tree arithmetic is hidden. So reduction is **memory-bound**, and the right target is "approach peak bandwidth", not "minimise adds".
- Brent in the code: V2 loads with a grid-stride loop (each thread serially adds many elements) so only ~128 blocks x 256 threads are launched; this keeps W low per synchronisation and avoids launching a block per 256 elements.
- Warp occupancy for one 256-thread block (8 warps). V1: rounds with stride 1,2,4,8,16 leave at least one active lane in every one of the 8 warps (5 rounds with all warps issuing but only 128,64,32,16,8 lanes useful); stride 32 -> 4 warps, 64 -> 2 warps, 128 -> 1 warp. V2: stride 128 -> active tids 0-127 = warps 0-3 fully; 64 -> warps 0-1; 32 -> warp 0; then strides 16..1 run inside warp 0 only. So V2 retires whole warps early, V1 keeps all warps busy with mostly idle lanes.

**6. Implementation**: `code/01_reduction.cu` (V1 naive and V2 sequential, CPU reference). Float sums would NOT match the CPU bit-for-bit because floating-point addition is not associative; that is why the code uses int.

**7. Pitfalls / when not to use**
- Forgetting `__syncthreads()` between rounds, or placing it inside the `if (tid < st)` (deadlock/UB): barrier must be reached by all threads.
- Non-power-of-two n: pad with the identity element (0 for sum, -inf for max). The code handles this with bounds checks.
- Float: result order differs from CPU; compare with tolerance, not equality.
- Don't hand-write for production: use CUB or Thrust reduce (module 27 tours libraries). Hand-writing is for learning and for fused custom reductions.
- Very small n (a few thousand): launch overhead dominates; do it on the CPU or fuse into a neighbouring kernel.

---

### C2. Prefix sum (scan)

Exclusive scan of [a0..a(n-1)] gives out[i] = a0+...+a(i-1), out[0] = 0.

**1. Serial baseline**
```
acc = 0
for i in 0..n-1: out[i] = acc; acc += a[i]
```
W = n-1, D = n-1.

**2. Why it does not map directly**
Output i depends on output i-1; it looks inherently sequential. Yet scan is the *workhorse* of GPU algorithm design: it converts "where does my output go?" (a data-dependent, sequential-looking question) into a parallel primitive. Used for stream compaction, radix sort, sparse matrix building, variable-length output. (Examples 016 in this repo uses it.)

**3. Design insight**
Two parallel scan designs, with opposite trade-offs:
- **Hillis-Steele** (naive): in round k (offset 2^k) every element adds the element 2^k to its left. D = log2 n but W = about n log n (too much work; serial is n).
- **Blelloch** (work-efficient): two sweeps over a binary tree. Up-sweep = a reduction, leaving partial sums in tree nodes. Then set the root to the identity (0) and down-sweep: each node passes its own value to its left child and (own + old left child) to its right child. W = 2(n-1), D = 2 log2 n.
For arrays bigger than one block: scan each tile of 2B elements, scan the tile totals (recursively), add each tile's total-prefix to its tile.

**4. Diagram (n = 8, Blelloch)**
```
input          3   1   7   0   4   1   6   3
UP-SWEEP (reduce; right child += left child)
d=4 (pairs)    3   4   7   7   4   5   6   9
d=2            3   4   7  11   4   5   6  14
d=1            3   4   7  11   4   5   6  25   <- total 25
set root=0     3   4   7  11   4   5   6   0
DOWN-SWEEP (left gets parent, right gets parent+old left)
d=1            3   4   7   0   4   5   6  11
d=2            3   0   7   4   4  11   6  16
d=4            0   3   4  11  11  15  16  22   <- exclusive scan
```
Thread mapping: in a sweep with d active nodes, threads 0..d-1 each own one (left,right) pair; pair indices are `off*(2*tid+1)-1` and `off*(2*tid+2)-1`, with off doubling in the up-sweep and halving in the down-sweep.

**5. Hand trace and analysis** (verify every row yourself)
Up-sweep: d=4, off=1: pairs (0,1),(2,3),(4,5),(6,7): index1 = 3+1 = 4, index3 = 7+0 = 7, index5 = 4+1 = 5, index7 = 6+3 = 9 -> [3,4,7,7,4,5,6,9].
d=2, off=2: pairs (1,3) and (5,7): index3 = 4+7 = 11, index7 = 5+9 = 14 -> [3,4,7,11,4,5,6,14].
d=1, off=4: pair (3,7): index7 = 11+14 = 25 -> total 25. Root set to 0.
Down-sweep: d=1, off=4: pair (3,7): tmp = a[3] = 11; a[3] = a[7] = 0; a[7] = 0 + 11 = 11 -> [3,4,7,0,4,5,6,11].
d=2, off=2: pair (1,3): tmp=4; a[1]=0; a[3]=0+4=4. pair (5,7): tmp=5; a[5]=11; a[7]=11+5=16 -> [3,0,7,4,4,11,6,16].
d=4, off=1: pair (0,1): tmp=3; a[0]=0; a[1]=3. pair (2,3): tmp=7; a[2]=4; a[3]=4+7=11. pair (4,5): tmp=4; a[4]=11; a[5]=15. pair (6,7): tmp=6; a[6]=16; a[7]=22 -> [0,3,4,11,11,15,16,22].
Check against serial running sums of [3,1,7,0,4,1,6,3]: 0,3,4,11,11,15,16,22. Matches.

Counts for n=8:
| Algorithm | adds | rounds |
|---|---|---|
| Serial | 7 | 7 |
| Hillis-Steele | 7+6+4 = 17 (general n log n - (n-1)) | 3 |
| Blelloch | 7 up + 7 down = 14 | 6 |
For n = 1024 (from `work_span.py`): serial 1023, Hillis-Steele 9217, Blelloch 2046.
With Brent: T_p <= W/p + D. For p small, Blelloch wins on W; Hillis-Steele only pays off when p >= n (everything fits in one warp/small tile, since it needs no down-sweep and has half the rounds).
Memory traffic of the 3-phase global design in the code: phase 1 reads n and writes n; phase 3 reads n and writes n (adds offsets), plus O(n/B) for the sums, so about 4n words moved versus 2n for the ideal "single-pass" scan (decoupled look-back, used by CUB). Still O(n), memory-bound.
Bank conflicts: with stride-doubling indices in shared memory the code as written suffers increasing bank conflicts in deeper levels; the classic fix is padding the index (add `idx >> 5`). We left it out for clarity; see exercise 8.

**6. Implementation**: `code/02_scan.cu` (recursive host driver, tests sizes 8, 512, 513, 1000, 2^20, 2^20+12345 against the CPU).

**7. Pitfalls / when not to use**
- Exclusive vs inclusive: inclusive[i] = exclusive[i] + a[i]. Mixing them up is the commonest bug.
- The operator must be associative (sum, max, min, and, or; matrix multiply works; subtraction does not). Float scan is non-deterministic vs CPU.
- Padding a partial last tile with the identity element, otherwise garbage enters totals.
- Scan of a scan's totals needs recursion or a second kernel; do not assume n <= 2B.
- Don't write your own in production: `thrust::exclusive_scan` / `cub::DeviceScan`. Also, if you only need one total, use reduction (half the work).

---

### C3. Histogram

**1. Serial baseline**
```
h[0..K-1] = 0
for i in 0..n-1: h[x[i]]++
```
W = n, D = n.

**2. Why it does not map directly**
The loop iterations are independent in *reading* but they *write to a data-dependent address*. Two threads with the same value update the same bin: a race. The scatter pattern cannot be proven conflict-free statically, and the conflict rate depends on data (uniform data: few collisions; skewed data: heavy collisions).

**3. Design insight (three levels)**
- **L0 global atomics**: `atomicAdd(&h[x[i]], 1)`. Correct. Cost is determined by contention: same-address atomics serialise at L2.
- **L1 privatization**: each block keeps its own histogram copy in *shared memory* (fast, on-chip atomics, only the block's threads compete), then merges the K bins into the global histogram with K global atomics per block. Global atomics drop from n to (blocks x K).
- **L2 further**: replicate the shared histogram per warp, or sort/bucket first, or use register-level run-length merging when data are very skewed. (Exercise 6.)
The general principle: **reduce contention by giving each group of threads a private output, then reduce the privates.** It is the reduction idea applied to a scatter.

**4. Diagram**
```
 data  x[0..n)  ---- grid-stride ----> block 0 threads --atomic--> shared hist 0 \
                                        block 1 threads --atomic--> shared hist 1  >-- K atomics each --> global hist[K]
                                        block 2 threads --atomic--> shared hist 2 /
```
Thread mapping: thread t in the grid handles x[t], x[t+G], x[t+2G]... (G = total threads). Consecutive threads read consecutive bytes (coalesced). The *write* side is irregular, which is why privatization matters.

**5. Hand trace and analysis**
Tiny: K=4 bins, x = [2,0,2,1,2,3,0,2]. Serial: bin0 gets 2 (positions 1,6), bin1 gets 1, bin2 gets 4 (positions 0,2,4,7), bin3 gets 1 -> [2,1,4,1]; sum = 8 = n. 
Two blocks, 4 elements each: block0 sees [2,0,2,1] -> private [1,1,2,0]; block1 sees [2,3,0,2] -> private [1,0,2,1]. Merge: [1+1, 1+0, 2+2, 0+1] = [2,1,4,1]. Same answer.
- Work: n increments + (blocks x K) merge adds. Span: per-block, the contended bin determines it: if all n/blocks elements hit one bin, that bin's atomics serialise (n/blocks long) in shared memory, versus n long in global memory for L0.
- Atomic counts: L0 = n global atomics. L1 = n shared atomics + blocks*K global atomics (blocks=256, K=256 gives 65,536 global atomics regardless of n).
- Memory traffic: n bytes read (uint8 data), K*4 bytes of result: again dominated by one pass over the input. Whether you actually reach input-bandwidth depends on atomic throughput; profile it.
- Worst case data (all elements equal) is still serialised on a single address even in shared memory; privatization limits the damage to a block, not the whole grid.

**6. Implementation**: `code/03_histogram.cu` runs L0 and L1 on uniform and ~90%-one-bin data and checks both against the CPU. We do not print timings; add `cudaEvent` timing yourself and compare on your hardware.

**7. Pitfalls / when not to use**
- Large K (e.g. 65,536 bins) does not fit per-block in shared memory (48 KB default = 12,288 unsigned ints); privatize partially or use global atomics.
- Forgetting `__syncthreads()` after zeroing and before merging.
- Skipping the `if (s[b])` guard is harmless but wastes atomics on empty bins.
- Integer histogram counts are exact; float atomics are order-dependent.
- If K is tiny (2-4 bins), a per-thread register histogram plus a reduction can beat atomics.
- For one-off use, `cub::DeviceHistogram` exists.

---

### C4. Merging two sorted arrays (merge by ranking)

**1. Serial baseline**
```
i=j=k=0
while i<na and j<nb:
    if A[i] <= B[j]: C[k++] = A[i++] else C[k++] = B[j++]
copy the leftover tail
```
W = na+nb, D = na+nb. This is the inner step of merge sort.

**2. Why it does not map directly**
The two-pointer walk is sequential: which element goes to C[k] depends on all earlier comparisons. There is no obvious independent unit.

**3. Design insight**
Ask a different question: not "what goes in C[k]?" but "where does A[i] go?". Its final position is exactly (its index in A) + (number of B elements that must come before it). The second term is a binary search. Every element does this independently: a scatter to a computed, *collision-free* address (so no atomics are needed).
- For A[i]: `pos = i + lower_bound(B, A[i])` = i + count of B elements strictly less than A[i].
- For B[j]: `pos = j + upper_bound(A, B[j])` = j + count of A elements less than or equal to B[j].
The asymmetry (strict for A, non-strict for B) is the tie-break: equal values place A's copy before B's, guaranteeing every position 0..na+nb-1 is used exactly once. If you used lower_bound for both, equal elements would collide on one slot and leave another empty.

**4. Diagram**
```
A: 1 3 5 7        B: 2 3 6 8
Thread t (t < na): element A[t]   -> binary-search B -> write C[t + #(B<A[t])]
Thread t (t >= na): element B[t-na] -> binary-search A -> write C[j + #(A<=B[j])]

A[0]=1: 0 + #(B<1)=0 -> 0     B[0]=2: 0 + #(A<=2)=1 -> 1
A[1]=3: 1 + #(B<3)=1 -> 2     B[1]=3: 1 + #(A<=3)=2 -> 3
A[2]=5: 2 + #(B<5)=2 -> 4     B[2]=6: 2 + #(A<=6)=3 -> 5
A[3]=7: 3 + #(B<7)=3 -> 6     B[3]=8: 3 + #(A<=8)=4 -> 7
C = [1,2,3,3,5,6,7,8]   (slots 0..7 each filled once)
```

**5. Hand trace and analysis**
Verified above: A positions {0,2,4,6}, B positions {1,3,5,7}: a perfect partition of 0..7. C[0]=1 (A), C[1]=2 (B), C[2]=3 (A), C[3]=3 (B), C[4]=5 (A), C[5]=6 (B), C[6]=7 (A), C[7]=8 (B). Matches the serial merge.
- Work: (na+nb) binary searches, each ~log2(other length): W = O(n log n) versus serial O(n). It is NOT work-efficient. Span: O(log n) (one binary search).
- Brent says this loses when p is small, wins when p is large: for n = 2^20 elements the extra factor is about log2(2^19) ~ 19 comparisons per element.
- Memory traffic: reads of the other array during the binary search are scattered (non-coalesced at the bottom of the search; the top levels hit cache since all threads read the same pivots). Writes are a scatter to C: for sorted inputs, adjacent threads have adjacent outputs mostly, so writes are nearly coalesced.
- Improvement (design direction, not implemented): **merge path** partitions the output into equal chunks, does ONE binary search per chunk to find the matching (i,j) split on the "diagonal", then each thread/block merges its chunk serially (Brent trick again). W = O(n), D = O(log n + chunk). The exercise 7 asks you to design it.

**6. Implementation**: `code/04_merge_rank.cu` (tiny hand case + 1M x 0.78M case with many duplicates, vs `std::merge`).

**7. Pitfalls / when not to use**
- Same operator for both sides = collisions on ties (the most instructive bug; try it).
- Inputs must be sorted ascending with the same comparison used in the search.
- n log n work: for huge, sequentially-friendly merges, prefer a library merge (Thrust/CUB/ModernGPU style merge-path implementations).
- If the arrays are tiny, a single thread (or block) merge is simpler.

---

## Part D - What the four redesigns have in common

| Algorithm | Obstacle in serial form | Trick | Work vs serial | Span |
|---|---|---|---|---|
| Reduction | chain through `sum` | associativity -> tree | equal | log n |
| Scan | chain through `acc` | two-sweep tree | 2x | 2 log n |
| Histogram | data-dependent write address | privatize + reduce | ~equal | per-block contention |
| Merge | pointer walk | compute position by rank | log n x more | log n |

Recurring ideas: (1) change the question ("where does this go?"), (2) exploit associativity, (3) trade a bounded amount of extra work for shorter span, (4) privatize shared outputs, (5) keep traffic to about one or two passes over global memory, (6) validate against the CPU reference on odd sizes (non-powers of two, tiny, duplicates).

## How to use the module
1. Read A and B once; skim C.
2. For each algorithm, re-do the hand trace on a different array before reading the answer.
3. Build the code (`nvcc -O2`), see `OK` lines. Then do `exercises.md`.
4. Reference reading by exact title: *Programming Massively Parallel Processors* (Kirk and Hwu) has chapters on reduction, scan, histogram, merge; "Prefix Sums and Their Applications" (Guy Blelloch, technical report) for the scan formalism; "Parallel Prefix Sum (Scan) with CUDA" (Mark Harris, GPU Gems 3, chapter 39) for the Blelloch kernel; "Optimizing Parallel Reduction in CUDA" (Mark Harris, NVIDIA presentation) for the reduction variants.
