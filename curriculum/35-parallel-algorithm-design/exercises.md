# Module 35 Exercises

Answers to quiz at the bottom; exercises 1-4 have worked answers at the end of each; 7 has an answer; 5, 6, 8-10 are open-ended (hints inline). Code files are in `code/` (uncompiled when written; build first).

## Graded exercises

### Level 1 (pencil and paper)
**1. Amdahl.** A program spends 20% of time in a serial setup/copy phase. (a) Max speedup for infinite processors? (b) Speedup with N=8? (c) What fraction p is needed for a 50x limit?
Answer: (a) 1/0.2 = 5. (b) 1/(0.2+0.8/8) = 1/0.3 = 3.333. (c) 1/(1-p) = 50 -> p = 0.98.

**2. Brent.** A computation has W = 4096 and D = 12. Give the Brent upper bound for p = 16, 256, 4096. Which p gives diminishing returns?
Answer: 4096/16+12 = 268; 4096/256+12 = 28; 4096/4096+12 = 13. Going 256 -> 4096 (16x more processors) gains only 28 -> 13, since D = 12 dominates.

**3. Reduction trace.** Trace sequential-addressing reduction on [2,5,1,4,3,3,0,6]. List the array after each round and count adds.
Answer: st=4: [5,8,1,10]; st=2: [6,18]; st=1: [24]. Check 2+5+1+4+3+3+0+6 = 24. Adds 4+2+1 = 7.

**4. Scan trace.** Do Blelloch exclusive scan by hand on [1,2,3,4,5,6,7,8], showing up-sweep, root zeroing and down-sweep.
Answer: up: [1,3,3,7,5,11,7,15] -> [1,3,3,10,5,11,7,26] -> [1,3,3,10,5,11,7,36]. Root=0. Down d=1: [1,3,3,0,5,11,7,10]; d=2: pair(1,3): tmp=3, a1=0, a3=3; pair(5,7): tmp=11, a5=10, a7=21 -> [1,0,3,3,5,10,7,21]; d=4: (0,1): a0=0,a1=1; (2,3): a2=3,a3=6; (4,5): a4=10,a5=15; (6,7): a6=21,a7=28 -> [0,1,3,6,10,15,21,28]. Matches running sums.

### Level 2 (reading and small code changes)
**5. Inclusive scan.** Modify `02_scan.cu` so it outputs the inclusive scan (hint: add the input element to each output, or shift). Check against a CPU reference.
**6. Histogram variants.** In `03_histogram.cu`, make K a compile-time macro and test K=16 and K=4096. For K=4096 the shared array is 16 KB; is it ok? Then design (don't necessarily code) a per-warp privatized version: how many copies fit per block, and what is the merge step?
**7. Merge tie-break experiment.** In `04_merge_rank.cu`, change B's search to `lower_bound_dev` and run the tiny case [1 3 5 7] / [2 3 6 8]. Predict which slot is double-written and which is never written, then run.
Answer: A[1]=3 -> 1+#(B<3)=1+1=2. B[1]=3 with lower_bound on A -> 1+#(A<3)=1+1=2. Both write slot 2; slot 3 is never written (stale memory).

### Level 3 (design)
**8. Bank conflicts in scan.** In the scan tile kernel, the indices at level d have stride 2*off. For off=1 the access pattern of a warp is stride 2 words (2-way conflict); at off=2, 4-way, etc. Add the padding `idx += idx >> 5` and explain why it helps.
**9. Merge path.** Design the diagonal binary search: given output position k, find i (and j = k-i) such that A[0..i) and B[0..j) are exactly the first k outputs. State the invariant, the search range for i (max(0,k-nb) .. min(k,na)), and the comparison. Then say what W and D become for chunk size c.
**10. Redesign your own.** Pick one: (a) counting the number of elements satisfying a predicate, (b) maximum and its index, (c) run-length encoding. For each: serial baseline, obstacle, insight, work/span, memory traffic. (Hints: (a) is reduction of 0/1; (b) reduction with a pair (value,index) operator, which is associative if ties pick the smaller index; (c) flag run starts, scan the flags to get output positions, scatter.)

## Quiz (answers below)

1. Define work and span. Which does Brent's lower bound max(W/p, D) correspond to?
2. Why is `atomicAdd` on a single global counter a poor reduction?
3. In the reduction, why must `__syncthreads()` be outside the `if (tid < st)`?
4. Is Hillis-Steele scan work-efficient? Give its work for n = 8.
5. What operator property is required for reduction and scan trees?
6. In merge-by-rank, why use strict comparison for one array and non-strict for the other?
7. What does privatization do to the number of global atomics in the histogram?
8. Give one reason GPU reduction is memory-bound.
9. Amdahl or Gustafson: "my problem grows when I get more GPUs".
10. True or false: `tid % 2 == 0` creates divergence, `tid < 64` (block of 256) does not.

### Quiz answers
1. Work = total operations (time on 1 processor); span = longest dependency chain (time on infinite processors). max(W/p, D) says time cannot beat the work share or the critical path.
2. All threads serialise on one address, so span ~ n; no tree.
3. A barrier must be reached by all threads of the block; otherwise some threads wait forever or behaviour is undefined, and later rounds read unsynchronised data.
4. No. W = n log n - (n-1); 17 adds for n = 8 vs 7 serial.
5. Associativity (identity element needed for padding). Commutativity helps ordering but is not needed for scan trees as written here since order of operands is preserved.
6. Ties: equal elements must get distinct output slots; strict for one and non-strict for the other makes A's copy precede B's, producing a permutation of the positions.
7. From n (one per element) to blocks x K (one per bin per block); the n updates become shared-memory atomics.
8. Each element is read once and used for one add; arithmetic intensity is about 1 add per 4 bytes, far below the machine's compute/bandwidth ratio.
9. Gustafson.
10. True: `tid % 2` puts both branches in every warp; `tid < 64` aligns with warp boundaries (warps 0 and 1 all true, 2-7 all false).
