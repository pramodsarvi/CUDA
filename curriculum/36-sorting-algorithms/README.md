# Module 36 - GPU Sorting Algorithms: Design Rationale

> **Honesty note.** The code in `code/` was written without access to `nvcc` or a GPU and has **not been compiled or run**.
> The *algorithms* were checked by a pure-Python simulator (`code/trace_examples.py`) that mimics each kernel's thread mapping
> and asserts correctness against `sorted()` on hundreds of random inputs (including duplicates and non-power-of-two sizes). The traces in sections 2-5.5 and 7.5 are copied from that script's output; the tile-level radix diagram (5.4), the sample-sort trace (6.5) and the exercise answers were recomputed by hand during review but are not script output. If `nvcc` rejects something, treat it as a debugging exercise.
> This module contains **no measured benchmarks**; speed statements are formulas or qualitative.

You asked to *understand the design*. So this module is organised around one question per algorithm:
**what had to change from the textbook (serial) version for a GPU, and why?** Each algorithm section has the same seven parts:

1. Serial baseline  2. Why it does not map to a GPU  3. The design insight  4. Diagram (data movement + thread mapping)
5. Work / span / memory traffic with a hand trace  6. Runnable code  7. Pitfalls and when NOT to use it

## 0. Vocabulary (read first)

| Term | Meaning |
|---|---|
| **Work (W)** | Total operations summed over all threads (what one core would do). |
| **Span (S)** | Length of the longest chain of dependent steps (what infinite cores would still need). A GPU wants small span *and* work near the serial optimum. |
| **Comparison sort** | Only learns about order by comparing two keys. Lower bound: Omega(n log n) comparisons. |
| **Non-comparison sort** | Uses the key's bits/digits (radix). Can beat n log n; costs O(n * passes). |
| **Stable** | Equal keys keep their input order. Radix sort *requires* a stable inner step. |
| **Compare-exchange** | Put the smaller of two elements at the lower index. |
| **Sorting network** | A fixed schedule of compare-exchanges that sorts any input. The schedule does not depend on the data. |
| **Bitonic sequence** | Rises then falls (or a rotation of that), e.g. `1 3 7 9 8 4 2 0`. |
| **Radix / digit** | Key split into chunks of `b` bits; radix R = 2^b buckets. |
| **Histogram / scan** | Count per bucket / prefix sum of those counts (module on scan; *exclusive* scan of `[2,1,3]` is `[0,2,3]`). |
| **Coalesced** | Neighbouring threads touch neighbouring addresses so memory accesses combine into few transactions. |
| **Memory traffic** | Bytes moved to/from global memory. Sorting is almost always **memory-bound**, so traffic, not comparisons, predicts speed. |
| **Ping-pong buffers** | Read from buffer A, write to buffer B, swap roles each pass. |

Running example used everywhere: `a = [5, 2, 7, 1, 6, 3, 8, 4]` (n = 8, so log2 n = 3).

---

## 1. Why sorting is hard on a GPU (the design constraints)

The serial champions - quicksort, serial merge sort, heapsort - share three properties that clash with a GPU:

* **Data-dependent control flow.** Quicksort's partition loop branches on data, so threads in one warp (32 lockstep threads) diverge.
* **Serial dependencies.** A merge step `if (a[i] <= b[j]) take a else take b` needs the previous step's `i, j`. One merge is a chain of n dependent steps.
* **Irregular, unbalanced recursion.** Quicksort pivots produce uneven pieces; parallel work shrinks to nothing at the leaves.

A GPU wants: thousands of independent threads, uniform control flow, coalesced access, few global synchronisations
(each kernel launch is a global barrier), and data reuse in shared memory/registers. The four design families below are four
different compromises:

| Family | Trick that removes the problem |
|---|---|
| Sorting networks (odd-even, bitonic) | Make the comparison schedule *data-independent* -> no divergence, trivial thread mapping. Pay with extra work. |
| Merge sort + merge path | Binary-search the output split so every thread merges an *equal, independent* piece. Keeps n log n work. |
| LSD radix sort | Replace comparison by digit counting; histogram + scan turn "where does my key go?" into arithmetic. O(n) per pass. |
| Sample sort / top-k selection | Split into independent buckets (or discard most data) with one cheap pass so later work is small and local. |

---

## 2. Odd-even transposition sort

### 2.1 Serial baseline
Bubble sort: repeatedly swap adjacent out-of-order pairs. O(n^2) work, serial.

### 2.2 Why it does not map directly
Bubble sort's pass is sequential: compare (0,1), then (1,2) - the second comparison depends on the first's result. Neighbouring pairs *overlap*, so you cannot run them at once.

### 2.3 Design insight
Compare only **disjoint** pairs in a phase. Even phase: pairs (0,1),(2,3),(4,5)...; odd phase: (1,2),(3,4)... Disjoint pairs are fully independent -> one thread per pair. After n phases the array is sorted (known result for this algorithm). No data-dependent *schedule*, only a data-dependent swap.

### 2.4 Diagram
```
phase even:  [0 1] [2 3] [4 5] [6 7]     thread t handles pair (2t, 2t+1)
phase odd:    0 [1 2] [3 4] [5 6]  7     thread t handles pair (2t+1, 2t+2)
```
(each `[x y]` = one compare-exchange by one thread; 7 untouched at the odd phase)

### 2.5 Hand trace on `[5 2 7 1 6 3 8 4]`
```
start         5 2 7 1 6 3 8 4
phase 0 even  2 5 1 7 3 6 4 8      pairs (0,1)(2,3)(4,5)(6,7): all four swap
phase 1 odd   2 1 5 3 7 4 6 8      pairs (1,2)(3,4)(5,6): all three swap
phase 2 even  1 2 3 5 4 7 6 8      (0,1) swap, (2,3) swap, (4,5) swap, (6,7) ok
phase 3 odd   1 2 3 4 5 6 7 8      (1,2) ok, (3,4) swap, (5,6) swap -> sorted after 4 phases here; the guarantee is n=8 phases
```
(phases 4-7 change nothing; the algorithm cannot know that without a check, since there is no global "done" flag.)

* **Work:** about n/2 compares per phase x n phases. For n=8: phases alternate 4 and 3 compares -> 4x(4+3) = **28** compare-exchanges. General: ~n^2/2.
* **Span:** n phases = O(n). Each phase is one kernel launch -> **n launches**.
* **Traffic:** each phase reads + writes ~n elements = 8n bytes for 32-bit keys, so n phases = 8n^2 bytes. For n = 2^20 that is 8.8 TB of nominal traffic - hopeless.

### 2.6 Code: `code/01_sorting_networks.cu` (`oddEvenPhase`).

### 2.7 Pitfalls / when NOT
Quadratic. Use it only as a teaching device, for tiny arrays inside one warp/block (n <= ~32-64) where launch/sync costs dominate anyway, or when elements are spread across devices with only neighbour communication (its original motivation: linear arrays of processors).

---

## 3. Bitonic sort (network design and why)

### 3.1 Serial baseline
Merge sort: sort halves, merge. Bitonic is the *same recursive shape*, but the merge is replaced by a data-independent network.

### 3.2 Why merge does not map
The serial merge is a chain of n dependent decisions. We need a merge whose comparisons are known **in advance** and are independent within a step.

### 3.3 Design insight (the bitonic merge)
**Fact.** Take a bitonic sequence of length 2m. Compare element i with element i+m for all i < m and put min at i, max at i+m ("half-cleaner"). Then (a) every element of the lower half <= every element of the upper half, and (b) *each half is itself bitonic*. So recurse on both halves independently with distance m/2, m/4, ... 1. After log2(2m) steps the sequence is sorted.

**Sort from it.** Two sorted halves become a bitonic sequence if one is sorted ascending and the other descending. So: sort pairs (alternating directions), merge into bitonic sequences of 4, merge into 8, ... Stage `k` (k = 2, 4, ..., n) builds sorted runs of size k out of bitonic ones; inside stage k, steps use partner distance j = k/2, k/4, ..., 1.

**Thread mapping (the whole kernel):** thread i has partner `p = i ^ j` (flip bit j). Only the lower index (`p > i`) acts. Direction is ascending iff `(i & k) == 0` - so alternating blocks sort in alternating directions, producing bitonic input for the next stage.

### 3.4 Diagram: n = 8 network (stage k, distance j)
```
index   0 1 2 3 4 5 6 7
k=2 j=1 |-| |-| |-| |-|          dir:  asc desc asc desc   (blocks of 2 alternate)
k=4 j=2 |---| |---|  ...         pairs (0,2)(1,3) asc; (4,6)(5,7) desc
k=4 j=1 |-| |-| |-| |-|          pairs (0,1)(2,3) asc; (4,5)(6,7) desc
k=8 j=4 pairs (0,4)(1,5)(2,6)(3,7)   all ascending
k=8 j=2 pairs (0,2)(1,3)(4,6)(5,7)
k=8 j=1 pairs (0,1)(2,3)(4,5)(6,7)
```
```mermaid
flowchart LR
  A[n unsorted] --> B[stage k=2: sort pairs, alternate dir]
  B --> C[stage k=4: j=2,1]
  C --> D[stage k=8: j=4,2,1]
  D --> E[sorted n]
```

### 3.5 Hand trace on `[5 2 7 1 6 3 8 4]` (every line = one network step = one kernel launch/`__syncthreads`)
```
start        5 2 7 1 6 3 8 4
k=2 j=1      2 5 7 1 3 6 8 4    (0,1) asc: 5,2 -> 2,5 | (2,3) DESC: 7,1 already larger-first, stays | (4,5) asc: 6,3 -> 3,6 | (6,7) desc: 8,4 stays
k=4 j=2      2 1 7 5 8 6 3 4    asc blocks (0..3): (0,2) 2,7 ok; (1,3) 5,1 -> 1,5 | desc block (4..7): (4,6) 3,8 -> 8,3; (5,7) 6,4 ok
k=4 j=1      1 2 5 7 8 6 4 3    asc: (0,1) 2,1 -> 1,2; (2,3) 7,5 -> 5,7 | desc: (4,5) 8,6 ok; (6,7) 3,4 -> 4,3
k=8 j=4      1 2 4 3 8 6 5 7    all asc: (0,4) 1,8 ok; (1,5) 2,6 ok; (2,6) 5,4 -> 4,5; (3,7) 7,3 -> 3,7
k=8 j=2      1 2 4 3 5 6 8 7    (0,2) ok; (1,3) ok; (4,6) 8,5 -> 5,8; (5,7) 6,7 ok
k=8 j=1      1 2 3 4 5 6 7 8    (2,3) 4,3 -> 3,4; (6,7) 8,7 -> 7,8; others ok
```
Check the design: after row `k=4 j=1` the array is `[1 2 5 7 | 8 6 4 3]` - ascending left half, descending right half, a bitonic sequence of length 8, exactly what stage k=8 needs. Then j=4 (the half-cleaner) leaves every element of `[1 2 4 3]` <= every element of `[8 6 5 7]`, and each half is again bitonic.

* **Steps:** log2(n)(log2(n)+1)/2. n=8 -> 3x4/2 = **6** steps (matches the trace). n = 2^20 -> 20x21/2 = **210** steps.
* **Work:** n/2 compare-exchanges per step: n=8 -> 6 x 4 = **24** (vs 28 for odd-even; serial merge sort ~ n log2 n = 24, coincidence at tiny n). General: (n/4) log n (log n + 1) = O(n log^2 n).
* **Span:** O(log^2 n) steps - excellent. **Work is log n times more than optimal** - the price of being data-independent.
* **Traffic, naive (one kernel per step):** each step reads+writes n keys = 8n bytes. n = 2^20: 210 steps x 8 MiB = **1680 MiB** nominal (4 MiB of data!). Caches may absorb part; don't assume.
* **Traffic, tiled (the real design):** steps with j smaller than the tile size touch only elements inside a tile. Load a tile of 2^t elements into shared memory, do *all* its inner steps there, write back once. Only the steps with j >= tile size go to global memory. `bitonicSortShared` shows the extreme: whole sort in one block (n <= 1024) = 1 read + 1 write per key.

### 3.6 Code: `bitonicStep` (global), `bitonicSortShared` (shared memory) in `code/01_sorting_networks.cu`.

### 3.7 Pitfalls / when NOT
* n must be a power of two: pad with the max key (`UINT_MAX`) and drop padding afterwards.
* Not stable (equal keys can swap).
* O(n log^2 n) work loses to radix/merge for big arrays. **Use for:** sorting small tiles in shared memory (<= a few thousand keys), when the key type has only a comparator (no radix form), and as the in-block building block inside other sorts; also when you want completely predictable timing.
* Direction bug: forgetting that alternate blocks sort descending breaks the bitonic precondition.

---

## 4. Merge sort with merge-path partitioning

### 4.1 Serial baseline
Bottom-up merge sort: runs of 1 -> 2 -> 4 ... Each pass merges neighbouring sorted runs with two pointers. O(n log n) work, optimal for comparisons, stable.

### 4.2 Why it does not map directly
* Early passes: many small merges -> plenty of parallelism (one thread per merge). Late passes: **one** giant merge of n/2 + n/2 -> one thread does everything. Span of the last pass is O(n).
* Even in mid passes, giving a thread "one merge" gives unequal work if run lengths are uneven, and neighbouring threads read far-apart addresses (uncoalesced).

### 4.3 Design insight: merge path
Draw the merge as a path through a grid with A along one axis and B along the other. Cell (i, j) is "i elements of A and j of B consumed". Each step moves right (take from B) or down (take from A). The **cross-diagonal** `i + j = d` contains exactly the states after d outputs. The path crosses each diagonal **once**, and crossing is *monotone*, so a **binary search along the diagonal** finds it:

```
mergePath(A, B, d):          # how many of first d outputs come from A?
    lo = max(0, d - |B|); hi = min(d, |A|)
    while lo < hi:
        mid = (lo+hi)//2
        if A[mid] <= B[d-1-mid]: lo = mid+1     # A[mid] is within first d outputs
        else:                    hi = mid
    return lo                                    # i ; then j = d - i
```
Now give each thread an equal slice of *output* [d0, d1). Two binary searches (at d0 and d1) tell it which slice of A and B to read; then it merges its private slice serially. **Every thread does exactly the same amount of work, regardless of the data**, and work for the whole merge is O(n) plus O((n/ITEMS) log n) for searches.

### 4.4 Diagram (A=`1 3 5 7 9 11`, B=`2 4 6 8 10 12`, 3 threads, 4 outputs each)
```
            B:  2  4  6  8 10 12          diagonal d=4 hits path at (i=2,j=2)
        A  +--------------------------     diagonal d=8 hits path at (i=4,j=4)
        1  | \
        3  |   \              thread0: outputs 0..3   reads A[0:2] B[0:2]
        5  |     \  (path)    thread1: outputs 4..7   reads A[2:4] B[2:4]
        7  |       \          thread2: outputs 8..11  reads A[4:6] B[4:6]
        9  |         \
       11  |           \
```
### 4.5 Hand trace (`d=4`): `lo=max(0,4-6)=0, hi=min(4,6)=4`.
* mid=2: `A[2]=5 <= B[4-1-2=1]=4`? No -> hi=2.
* mid=1: `A[1]=3 <= B[2]=6`? Yes -> lo=2. Done: i=2, j=2. Check: first 4 outputs are 1,2,3,4 = A[0:2] + B[0:2]. Correct.

`d=8`: lo=2, hi=6. mid=4: `A[4]=9 <= B[3]=8`? No -> hi=4. mid=3: `A[3]=7 <= B[4]=10`? Yes -> lo=4. i=4, j=4: first 8 outputs are 1..8. Correct.

Simulator output: `part 0: A[0:2]=[1,3] B[0:2]=[2,4]`, `part 1: A[2:4]=[5,7] B[2:4]=[6,8]`, `part 2: A[4:6]=[9,11] B[4:6]=[10,12]`.

**Tie-breaking = stability:** the `<=` sends equal keys from A first; the serial merge uses the same `A[i] <= B[j]`. If the two disagree, a key is duplicated or lost - the classic merge-path bug.

### 4.6 Complexity and traffic
* **Work:** O(n log n) total (log2 n passes x O(n)); **span:** O(log n) passes x O(log n) search + O(ITEMS) merge = O(log^2 n) + small. Work-optimal and low span - best of both.
* **Traffic:** each pass reads n and writes n keys: 8n bytes. Passes = log2(n / initial_run). In the code, tiles of 4 are insertion-sorted first, so n = 2^20 needs log2(2^20/4) = **18 passes x 8 MiB = 144 MiB** nominal. Production code first sorts big tiles (e.g. thousands of keys) in shared memory (bitonic or odd-even in registers), cutting passes to ~log2(n/tile). Compare with naive bitonic's 1680 MiB: same data, ~12x less nominal traffic.
* Merge path's other superpower: it is a *general* "split two sorted sequences" tool, also used for sorted-set union/intersection and database joins.

### 4.7 Code: `code/02_merge_path_sort.cu`. Simplifications: reads straight from global memory (neighbour threads read pieces ITEMS apart -> poorly coalesced); production code stages a tile of A and B in shared memory, using merge path once per *block* and again per thread inside shared memory.

### 4.8 Pitfalls / when NOT
Needs a comparator that is a strict weak order; binary-search bounds `lo = max(0, d-|B|)`, `hi = min(d, |A|)` are easy to get wrong at edges (lone last run, empty B); a slice must not straddle two merge pairs (the code requires ITEMS to divide 2*width). **Use when:** keys are complex (structs, strings via indices, custom comparators), you need stability, or key width is large (64-bit and up, radix cost grows with bits). Often wins when there is a comparator but no cheap radix form.

---

## 5. LSD radix sort (histogram + scan + scatter) - why it wins

### 5.1 Serial baseline: counting sort
Count occurrences of each digit value, prefix-sum the counts into start offsets, place each key at `offset[digit]++`. O(n + R). **Radix sort** repeats this per digit from least significant (LSD) to most. Correctness requires each pass to be **stable**: pass 2 must not undo the order established by pass 1 among keys with the same digit.

### 5.2 Why the serial scatter does not map
`offset[digit]++` is a global counter shared by all threads: either atomics (contended, and **not deterministic or stable**) or serial. Atomics give the wrong *order* for equal digits.

### 5.3 Design insight
Split the input into tiles (one per block). Give each (digit, tile) pair its own private counter range:

1. **Histogram:** block b counts digit d in its tile -> `hist[d][b]`.
2. **Scan in digit-major order:** exclusive scan over `hist[0][0..B-1], hist[1][0..B-1], ...`. Value at (d, b) = number of keys with smaller digit anywhere + keys with the same digit in *earlier tiles*. That is exactly where block b's first key with digit d must land.
3. **Scatter:** key goes to `offset[d][b] + (rank among earlier keys in this tile with the same digit)`.

Rank within the tile is computed locally (no atomics) so the order is preserved: stable. "Why it wins": each pass is **O(n) work, perfectly coalesced reads, fully parallel**, and the only global synchronisations are kernel boundaries. The scatter writes are semi-random, but because a tile writes each digit's keys *contiguously*, they form up to R sequential runs per tile - much better than fully random writes. With `b` bits per pass and `K`-bit keys: passes = K/b.

### 5.4 Diagram
```
keys (tiles of 4):  [13 6 9 2] [14 5 10 1]      pass 1: digit = bits 1..0
digits:             [ 1 2 1 2] [ 2 1  2 1]
hist[d][tile]:   d0: 0 0 | d1: 2 2 | d2: 2 2 | d3: 0 0       (digit-major)
flat:            0 0 2 2 2 2 0 0
excl. scan:      0 0 0 2 4 6 8 8     -> offs[d][b] = scan[d*2 + b]
tile0: digit1 keys 13,9 -> offs[1][0]=0 -> pos 0,1 ; digit2 keys 6,2 -> offs[2][0]=4 -> pos 4,5
tile1: digit1 keys 5,1  -> offs[1][1]=2 -> pos 2,3 ; digit2 keys 14,10-> offs[2][1]=6 -> pos 6,7
output:  13 9 5 1 6 2 14 10      <- sorted by lowest digit, ties in input order (stable)
```
```mermaid
flowchart LR
  K[keys] --> H[per-tile histogram, digit-major]
  H --> S[exclusive scan]
  S --> X[stable scatter to out]
  X -->|swap buffers, next digit| K
```

### 5.5 Full trace (4-bit keys, 2 bits per pass, so R=4 and 2 passes)
Input `[13 6 9 2 14 5 10 1]` = binary `1101 0110 1001 0010 1110 0101 1010 0001`.
```
pass shift=0: digits=[1 2 1 2 2 1 2 1] hist=[0 4 4 0] offsets=[0 0 4 8] -> [13 9 5 1 6 2 14 10]
pass shift=2: digits=[3 2 1 0 1 0 3 2] hist=[2 2 2 2] offsets=[0 2 4 6] -> [1 2 5 6 9 10 13 14]
```
Check pass 2 by hand: digits of `[13 9 5 1 6 2 14 10]` at bits 3..2 are 13=1101->11=3, 9=1001->10=2, 5=0101->01=1, 1->0, 6=0110->01=1, 2->0, 14=1110->3, 10=1010->2. Offsets `[0 2 4 6]`: digit 0 keys (1, 2) at 0,1; digit 1 keys (5, 6) at 2,3; digit 2 keys (9, 10) at 4,5; digit 3 keys (13, 14) at 6,7. Result sorted.

### 5.6 Complexity and traffic
* **Work:** O(n * K/b). **Span:** (K/b) passes x (O(log) scan + O(tile)). Total work O(n) for fixed-width keys - beats n log n.
* **Traffic per pass (32-bit keys):** histogram reads 4n bytes; scatter reads 4n and writes 4n (plus the tiny histogram/scan array of R*B words, B = n/tile). Pass ~ 12n bytes if the key array is read twice; fused/single-read designs get closer to 8n. For n=2^20, 8 passes (4 bits each): ~8 x 12 MiB = **96 MiB** nominal, or ~64 MiB with a one-read design. Fewer passes (more bits/digit) cut traffic but R grows: histogram/scan arrays R*B grow and per-block shared counters get bigger; 4-8 bits is the usual sweet spot.
* **Key-value pairs:** values move too (scatter reads + writes values): traffic roughly doubles for 32-bit values.

### 5.7 Pitfalls / when NOT
* **Signed ints / floats:** radix sorts *unsigned bit patterns*. Ints: flip the sign bit. Floats: if sign bit set, flip *all* bits, else flip the sign bit (and undo afterwards). NaNs need a policy.
* Wide keys (64/128-bit, long strings) mean many passes; consider merge sort or sorting only the 'discriminating' bits (compute `max ^ min` to skip passes).
* Small n (< ~10^4): launch overhead and the scan dominate; a single-block bitonic/merge sort wins.
* Stability bug: using atomics for rank, or an unstable local ranking, silently breaks multi-pass correctness.
* Needs an O(n) temp buffer (ping-pong).
* **Use when:** fixed-width integer/float keys (the common case), large n. This is why library sorts (e.g. CUB / Thrust on primitive types) are radix-based. See Merrill & Grimshaw for the production design.

### 5.8 Code: `code/03_radix_sort.cu`. Simplification: in-tile rank is an O(TILE) loop per thread. Production: warp-level `match`/`ballot` + popcount, plus a local sort in shared memory so scatter writes are coalesced.

---

## 6. Sample sort

### 6.1 Serial baseline
Quicksort with *many* pivots: choose p-1 splitters, partition into p buckets, sort each bucket.

### 6.2 Why quicksort does not map
Partitioning around one pivot gives only 2 pieces per pass (log n sequential levels, low parallelism at the top, bad balance when pivots are unlucky).

### 6.3 Design insight
Use *many* splitters at once so one pass yields p independent buckets - enough to fill the GPU and small enough (n/p) to sort in shared memory. Balance comes from **oversampling**: take s*p random samples, sort them, use every s-th as a splitter. Larger s -> more even buckets.

Classification = binary search of the key in the sorted splitters (log p compares, splitters cached in shared memory). Then the scatter is **identical** to radix sort's: per-tile histogram over bucket ids, digit-major scan, stable local-rank scatter. Sample sort is "radix sort where the digit is `which bucket`, found by search instead of by bit-slicing" - so it works for comparison-only keys.

### 6.4 Diagram
```
keys --sample--> sorted sample --every s-th--> splitters s1<s2<...<s(p-1)
key k --binary search--> bucket b (s_b-1 < k <= s_b)
tiles -> hist[bucket][tile] -> scan -> scatter -> buckets contiguous
each bucket sorted independently (shared memory / small sort)   => concatenation is sorted
```
### 6.5 Hand trace
`a = [9 3 14 1 7 12 5 10 2 15 8 4]` (n=12), p=3, splitters {5, 10}. Rule: bucket = number of splitters strictly less than key, so key 5 -> bucket 0, key 10 -> bucket 1.
Tiles of 4: `[9 3 14 1]` -> buckets `[1 0 2 0]`; `[7 12 5 10]` -> `[1 2 0 1]`; `[2 15 8 4]` -> `[0 2 1 0]`.
hist (bucket-major, columns = tiles): bucket0 `[2 1 2]`, bucket1 `[1 2 1]`, bucket2 `[1 1 1]` -> flat `2 1 2 1 2 1 1 1 1` -> exclusive scan `0 2 3 5 6 8 9 10 11` (total 12 check: last offset 11 + last count 1).
Scatter tile0: 3 -> offs[b0][t0]=0 -> pos 0; 1 -> pos 1; 9 -> offs[b1][t0]=5 -> pos 5; 14 -> offs[b2][t0]=9 -> pos 9. Bucket sizes are 5, 4, 3 (ideal 4,4,4). Then each bucket is sorted separately; the concatenation is globally sorted because buckets are ordered by splitters.

### 6.6 Complexity
Sampling+sorting the sample: O(sp log(sp)) (tiny). Classification O(n log p), scatter O(n), bucket sorts O((n/p) log(n/p)) each, in parallel. Traffic: one read of keys for the histogram, one read + write for the scatter, then local sorts (ideally a single read+write if a bucket fits in shared memory): ~ 5 read-or-write sweeps over the data in total (1 read for the histogram, read+write for the scatter, read+write for local sorts) versus roughly 8 x (2 to 3) = 16-24 sweeps for 8-pass radix on 32-bit keys, and it works for comparison-only types. (Leischner, Osipov and Sanders present it as faster than the comparison-based GPU sorts of their era; this module has no measurements of its own, so treat that as history, not a promise.)

### 6.7 Pitfalls / when NOT
Skew: many duplicates can make one bucket huge (all equal keys land in one bucket). Fix by tie-breaking with the index (sort (key, index) pairs) or detecting equal splitters. Oversampling factor and splitter quality determine worst-case bucket size; verify with the largest-bucket printout in the demo. Needs bucket sizes small enough for the local sort. On a single GPU with plain integer keys, radix is usually simpler and as fast; sample sort shines for comparators and for **multi-GPU/distributed** sorting, where the bucket = destination device and the scatter is the network exchange.

---

## 7. Top-k selection (don't sort what you don't need)

### 7.1 Serial baseline
Heap of size k (O(n log k)) or quickselect (O(n) expected) to find the k-th element.

### 7.2 Why they do not map
A heap is a pointer-chasing, sequentially updated structure; every thread inserting would need locks. Quickselect partitions with data-dependent recursion.

### 7.3 Design insight: radix select
Instead of ordering anything, find the **value of the k-th smallest** by narrowing its bits from the top. For each digit (MSD first): histogram the digit among only keys that match the prefix chosen so far; walk the histogram to see which bucket holds rank k; fix that digit; subtract the counts of lower buckets from k. After K/b passes you know the exact k-th key. One more pass gathers all keys < kth plus enough keys == kth. Data volume does not shrink per pass here (each pass still scans all n and tests the prefix) - production code compacts the survivors to shrink later passes (Alabi et al., "Fast K-Selection Algorithms for Graphics Processing Units").

For small k (k <= ~32-256), a per-thread/per-warp **register or shared-memory top-k buffer** plus a final merge is often faster than radix select (typical in ML kernels); selecting a top-k per row of a matrix (batch of rows) maps naturally to one block per row.

### 7.4 Diagram
```
pass for digit at shift s:      keys matching prefix --(digit histogram, 16 bins)--> hist
host/one thread: walk hist, pick digit d where cumulative count >= remaining rank
                 remaining rank -= count of buckets below d ; prefix |= d << s
after last digit: prefix == k-th value;  gather pass: x<kth -> out ; x==kth -> out while need>0
```
### 7.5 Hand trace: smallest 3 of `[13 6 9 2 14 5 10 1]`, 2 bits per pass
```
shift=2: hist=[2 2 2 2]  need rank 3: bucket0 holds ranks 1-2, bucket1 holds 3-4 -> digit 1, remaining rank = 3-2 = 1, prefix=01xx
shift=0: among keys with top bits 01 = {6 (0110), 5 (0101)}: hist=[0 1 1 0] -> rank 1 lies in digit 1 (=5), remaining 1, prefix=0101=5
k-th value = 5. Gather x<5: {2, 1} plus one key equal to 5 -> {1, 2, 5}.
```
The sorted array is `[1 2 5 6 9 10 13 14]`, so top-3 smallest = `{1,2,5}`. Check.
* **Work:** O(n * K/b) with tiny span; **traffic:** ~ (K/b) x 4n read bytes + final 4n + k writes. For 32-bit keys, 4 bits/pass, n=2^20: 8 x 4 MiB + 4 MiB = **36 MiB** nominal, vs ~96 MiB for a full radix sort - and the result ordering is not produced. Savings are modest (~2.7x) if k is large; the win is large when you can shrink survivors or when k is tiny.
* "Largest k" = apply the same on bit-complemented keys.

### 7.6 Pitfalls / when NOT
Output is unordered (sort the k results afterwards if needed). Duplicates around the k-th value must be handled (the `need` counter). Atomics for gather make order non-deterministic. If k ~ n, just sort. If n is small, a block-level sort is simpler. Float keys need the same bit transform as radix sort.

---

## 8. Comparison table

(n keys, 32-bit; log = log2; "traffic" counted as nominal global bytes in units of n)

| Algorithm | Work | Span | Nominal traffic | Stable | Needs | Best when |
|---|---|---|---|---|---|---|
| Odd-even transposition | ~n^2/2 | n | 8n x n | yes | - | teaching, n<=64 in a warp |
| Bitonic, naive | (n/4) log n (log n+1) | log^2 n | 8n x steps (210 for 2^20) | no | n=2^m | tiny/medium n, comparator-only |
| Bitonic, tiled in smem | same | same | ~8n x (global steps only) | no | n=2^m | block-level sort |
| Merge sort + merge path | n log n | log^2 n | 8n x passes (log(n/tile)) | yes | comparator | structs, stability, wide keys |
| LSD radix | n K/b | (K/b)(log) | ~8-12n x K/b | yes | fixed-width key bits | large n, int/float keys |
| Sample sort | n log p + n + bucket sorts | small | ~4-5 passes | no (unless built so) | comparator, good splitters | comparators at scale, multi-GPU |
| Radix select (top-k) | n K/b | K/b | ~4n x K/b | n/a | key bits | k << n, no full order |

**Decision flow**
```
n < ~1000-2000?            -> one block, bitonic/odd-even in shared memory
need only k smallest/largest? -> k tiny: register/smem buffer; else radix select
key is plain int/float?    -> radix sort (library: CUB/Thrust)
key needs comparator / stability / struct? -> merge sort with merge path
distributed or multi-GPU?  -> sample sort
```
Worked reasoning for choosing: traffic is what you pay for. Radix = 8 passes for 32-bit; merge sort = log2(n/tile) passes (e.g. 2^20 with 1024-key tiles -> 10 passes); naive bitonic = 210 passes. Pass counts decide, not comparison counts.

---

## 9. How to use the code

```
cd code
python3 trace_examples.py                 # runs anywhere; prints all traces from this README
nvcc -O2 -std=c++14 -o sorting_networks     01_sorting_networks.cu   && ./sorting_networks
nvcc -O2 -std=c++14 -o merge_path_sort      02_merge_path_sort.cu    && ./merge_path_sort
nvcc -O2 -std=c++14 -o radix_sort           03_radix_sort.cu         && ./radix_sort
nvcc -O2 -std=c++14 -o sample_sort_topk     04_sample_sort_topk.cu   && ./sample_sort_topk
```
Each program checks its result against a CPU `std::sort` reference and prints `OK`/`MISMATCH`. Suggested way to learn: run the Python trace, then read the matching kernel, then do `exercises.md`. To compare speed on *your* GPU, wrap kernels in `cudaEvent` timers and compare against `thrust::sort`; record your own numbers (none are supplied here).

## 10. References (titles only)
* Batcher, "Sorting Networks and their Applications" (1968) - bitonic and odd-even merge networks.
* Cormen, Leiserson, Rivest, Stein, *Introduction to Algorithms* - sorting networks, radix sort, selection, work/span.
* Kirk and Hwu, *Programming Massively Parallel Processors* - parallel merge and radix sort chapters.
* Satish, Harris, Garland, "Designing Efficient Sorting Algorithms for Manycore GPUs".
* Green, McColl, Bader, "GPU Merge Path: A GPU Merging Algorithm".
* Merrill and Grimshaw, "High Performance and Scalable Radix Sorting: A Case Study of Implementing Dynamic Parallelism for GPU Computing".
* Leischner, Osipov, Sanders, "GPU Sample Sort".
* Alabi, Blanchard, Gordon, Steinbach, "Fast K-Selection Algorithms for Graphics Processing Units".
