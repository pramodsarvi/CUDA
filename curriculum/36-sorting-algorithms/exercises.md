# Module 36 Exercises - GPU Sorting Design

The CUDA code is uncompiled (see README). Use `code/trace_examples.py` to check hand work. Short answers follow each exercise; quiz answers are at the end.

## Graded exercises

**E1 (warm-up, pen and paper). Odd-even transposition.** Trace `[4 3 2 1]` phase by phase. How many phases until sorted? How many compare-exchanges are executed in a full n-phase run?
*Answer:* phase0 even `3 4 1 2`; phase1 odd `3 1 4 2`; phase2 even `1 3 2 4`; phase3 odd `1 2 3 4`. Sorted after 4 phases (= n; reversed input is the worst case). Compares: even phases 2, odd phases 1, over 4 phases = 2+1+2+1 = 6.

**E2 (warm-up). Bitonic step count and work.** For n = 16 compute the number of steps and total compare-exchanges. Then the number of steps for n = 2^20.
*Answer:* log n = 4 -> 4*5/2 = 10 steps, 8 compares each = 80. For n=2^20: 20*21/2 = 210 steps.

**E3 (pen and paper). Bitonic by hand.** Trace `[3 7 4 8 6 2 1 5]` with the (k, j, direction) rule, writing the array after each of the 6 steps. Verify by calling `bitonic([3,7,4,8,6,2,1,5])` in `trace_examples.py`.
*Hint:* after k=4 j=1 the left half must be ascending and the right half descending.

**E4 (reading code). Partner arithmetic.** In `bitonicStep`, which threads act when n=8, j=2? Which direction does thread 5 use at k=4? Why does only `p > i` act?
*Answer:* threads 0,1,4,5 (bit 1 clear, so `i^2 > i`). `(5 & 4) != 0` -> descending. Without `p > i` both threads of a pair would swap and race/cancel.

**E5 (pen and paper). Merge path.** A=`[2 4 6 8 10]`, B=`[1 3 5 7 9]`. Run `mergePath` at diag 3, 5, 7 and list each slice.
*Answer (diag 5):* lo=max(0,5-5)=0, hi=5. mid=2: A[2]=6 <= B[2]=5? no -> hi=2. mid=1: A[1]=4 <= B[3]=7? yes -> lo=2. i=2, j=3: first five outputs 1,2,3,4,5 = A[0:2]={2,4} plus B[0:3]={1,3,5}. Do diag 3 and 7 yourself, then check with `merge_path` in the Python file.

**E6 (hand trace + reasoning). Radix stability.** Run one pass of 2-bit radix (shift 0) on `[7 3 5 1]` as two tiles `[7 3] [5 1]` using the digit-major layout. Show hist, scan, and each key's destination. What breaks if the histogram is tile-major (`hist[tile][digit]`) before the same scan?
*Answer:* digits `[3 3 1 1]`. Digit-major flat = d0:[0,0] d1:[0,2] d2:[0,0] d3:[2,0] = `0 0 0 2 0 0 2 0`; exclusive scan = `0 0 0 0 2 2 2 4`. Tile0 digit3 offset = scan[3*2+0] = scan[6] = 2 -> 7,3 go to positions 2,3. Tile1 digit1 offset = scan[1*2+1] = scan[3] = 0 -> 5,1 go to positions 0,1. Output `[5 1 7 3]`: sorted by the low digit (1,1,3,3) and stable. A tile-major layout would place all of tile 0's keys (every digit) before tile 1's, so keys would not be grouped by digit and the result would be wrong.

**E7 (implementation). Skip useless passes.** In `03_radix_sort.cu`, compute min and max (`thrust::minmax_element`) and skip any pass whose digit bits are identical across all keys (bits where `max ^ min` is zero). Test with keys < 2^16: output must be identical with half the passes. Careful: skipping an odd number of passes changes which buffer holds the result.

**E8 (implementation). Floats.** Add a pre/post kernel pair mapping `float` to an order-preserving `unsigned` (sign bit set -> flip all bits, else flip the sign bit) and back; sort floats with the radix sort. Test with negatives, 0.0 and -0.0. Decide and document what you do with NaN.

**E9 (design). Sample-sort skew.** Make `testSampleSort` use keys with only 10 distinct values. Predict, then observe, the largest bucket. Implement one fix (tie-break with the element index, or detect equal splitters and skip sorting buckets that contain a single value).

**E10 (analysis). Choose and justify** an algorithm and give nominal traffic in units of n (no benchmarks): (a) 10^8 float keys; (b) 10^6 records sorted by a custom comparator, stability required; (c) 2000 keys per row, 10^5 independent rows; (d) smallest 10 of 10^8 keys; (e) 32 keys per warp inside another kernel.
*Sketch:* (a) radix + float transform, 8 passes of 4 bits (or 4 of 8 bits). (b) merge sort with merge path on indices/records. (c) one block per row, bitonic or block-level radix in shared memory. (d) per-thread register top-10 + merge, or radix select. (e) warp-level odd-even/bitonic in registers with shuffles.

## Quiz

1. Why can bitonic sort assign threads without looking at data values?
2. What is the span of bitonic sort and what is its extra cost versus merge sort?
3. In merge path, why is binary search valid on a cross-diagonal?
4. What goes wrong if the merge-path search uses `<` but the serial merge uses `<=`?
5. Why is the radix histogram laid out digit-major?
6. Why does every LSD radix pass (including the first) have to be stable?
7. How many passes does a 64-bit key with 8-bit digits need?
8. Name two failure modes of sample sort and a mitigation for each.
9. Why is radix select cheaper than radix sort for top-k, and what does it not give you?
10. Sorting is memory-bound. Why can naive bitonic on 2^20 keys (210 steps) lose to merge sort (18 passes) although bitonic has the smaller span?

### Quiz answers
1. The compare-exchange schedule depends only on index bits (`i ^ j`, `i & k`), never on key values.
2. O(log^2 n) steps. Work is O(n log^2 n) vs O(n log n) for merge sort, and, untiled, many more global-memory passes.
3. Along the diagonal the predicate "A[mid] belongs among the first d outputs" is monotone (true then false) because both inputs are sorted.
4. Ties are resolved differently by the split and the merge, so keys can be duplicated or dropped at slice boundaries, and stability breaks.
5. One exclusive scan then gives each (digit, tile) its exact start: all of digit d across tiles in order comes before digit d+1, and earlier tiles come first within a digit.
6. Each pass sorts only by its own digit; ties on that digit must keep the order produced by previous passes, which encodes the lower digits. An unstable pass destroys it. (The first pass only needs stability for the final order of equal full keys to be input order, but an unstable first pass is harmless for key-only sorts; for key-value sorts keep it stable.)
7. 64/8 = 8 passes.
8. Skew from duplicates or poor splitters -> oversample, tie-break by index; buckets too big for shared memory -> raise p or recurse on large buckets.
9. It only builds small histograms to find the k-th value and does one gather; it never scatters all n keys. It does not return the k results in sorted order.
10. Time follows bytes moved: about 210 x 8n vs 18 x 8n nominal. Span only matters when the GPU is not already saturated, and at 2^20 keys it is.
