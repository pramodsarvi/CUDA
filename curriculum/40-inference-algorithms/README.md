# Module 40: Inference Algorithms (the design behind LLM serving)

You asked for algorithms so you can understand the *design*. So this module is organised around one question per algorithm: **why is it shaped the way it is?** Each of the ten algorithms follows the same seven-step template:

1. **Serial baseline** - the obvious version you would write on a CPU.
2. **Why it does not map to a GPU directly** - the specific obstacle (memory traffic, a sequential dependency, irregular data, a global reduction...).
3. **Design insight** - the one idea that fixes it.
4. **Diagram** - data movement and thread mapping.
5. **Work / span / memory traffic** - and a **tiny example traced by hand** (every number was also checked by running `code/inference_algos.py`).
6. **Implementation** - where to find it in `code/`.
7. **Pitfalls and when NOT to use it.**

## Honesty notes (read first)

- **The CUDA files (`*.cu`) were written without access to `nvcc` or a GPU and have not been compiled or run.** Expect to fix a typo or two. Each has a CPU check inside and prints PASS/FAIL, so you will know quickly. Build line is in each file header.
- **`code/inference_algos.py` was actually run** (pure Python, stdlib only) and passes all its asserts. It is the executable reference for every hand trace below.
- There are **no benchmark numbers** in this module. Where I give figures they are formulas or arithmetic on stated assumptions. Real speedups depend on your GPU, model, batch, and sequence length: measure them.
- Papers are cited by exact title only (list at the end).

## Vocabulary

| Term | Meaning |
|---|---|
| **Token** | One unit of text the model reads/writes (roughly a word piece). |
| **Prefill** | Processing the whole prompt at once. Big matrix multiplies: compute-bound. |
| **Decode** | Generating one new token per step, per sequence. Reads all weights and the whole KV cache for tiny arithmetic: memory-bandwidth-bound. |
| **Logits** | The raw scores (one per vocabulary word) output by the model. `softmax(logits)` = probabilities. |
| **Attention** | For a query vector q: scores `s_j = q . k_j` over all keys, `p = softmax(s)`, output `sum_j p_j v_j`. |
| **KV cache** | Stored keys and values of all previous tokens, so decode need not recompute them. |
| **HBM / SRAM** | GPU main memory (large, slow) vs. on-chip shared memory/registers (tiny, fast). Most designs here are about touching HBM less. |
| **Work / span** | Total operations / length of the longest dependency chain (the time with infinite processors). |
| **Arithmetic intensity** | FLOPs per byte moved. Low means memory-bound. |

---

## 1. Online softmax

**1. Serial baseline (safe softmax, 3 passes).** Pass 1: `m = max(x)`. Pass 2: `d = sum exp(x_i - m)`. Pass 3: `y_i = exp(x_i - m)/d`. We subtract `m` because `exp(100)` overflows float32 but `exp(x - m)` is always in (0, 1].

**2. Why it maps poorly.** Three dependent passes means reading the row from HBM 3 times (or holding it in shared memory, which fails for long rows). The max must be known before the sum can start: a sequential dependency across the whole row. And in attention (section 2) the row is not even available all at once.

**3. Design insight.** Keep a running pair `(m, d)` and **fix up the old sum when the max changes**. If the old max was `m_old` and the new element makes it `m_new`, every term in `d` that was `exp(x - m_old)` must become `exp(x - m_new) = exp(x - m_old) * exp(m_old - m_new)`. So:

```
m_new = max(m_old, x)
d_new = d_old * exp(m_old - m_new) + exp(x - m_new)
```

*Derivation of correctness (induction).* Claim: after seeing x_1..x_n, `d_n = sum_{i<=n} exp(x_i - m_n)` where `m_n = max_{i<=n} x_i`. Base n=1: `m_1 = x_1, d_1 = exp(0) = 1`. Step: `d_{n+1} = d_n * exp(m_n - m_{n+1}) + exp(x_{n+1} - m_{n+1}) = sum_{i<=n} exp(x_i - m_n + m_n - m_{n+1}) + exp(x_{n+1} - m_{n+1})`. QED.

**The merge is associative**, which is what lets a GPU do it as a parallel reduction: combining two partial results `(ma, da)` and `(mb, db)`:

```
m = max(ma, mb);   d = da*exp(ma - m) + db*exp(mb - m)
```

**4. Diagram (one block per row, 256 threads).**
```
row:   [ x0 x1 ... x255 | x256 ... x511 | ... ]
thread t streams x[t], x[t+256], ...  keeping its own (m_t, d_t)
        (m0,d0) (m1,d1) (m2,d2) (m3,d3) ...   <- 256 pairs in shared memory
            \     /         \     /
           merge  merge      merge ...        log2(256)=8 tree levels
                 \       /
                  (M, D)  -> pass 2: y_i = exp(x_i - M)/D   (second read of the row)
```

**5. Cost and hand trace.** Work O(n) either way; span O(n/T + log T) with T threads. Row reads from HBM: **3 -> 2** (stats pass, write pass). Trace x = [1, 3, 2]:
- x=1: m=1, d=1.
- x=3: m_new=3, d = 1*e^(1-3) + e^0 = 0.1353 + 1 = 1.1353.
- x=2: m=3, d = 1.1353 + e^(2-3) = 1.1353 + 0.3679 = 1.5032.
- Result: probabilities = [0.1353, 1, 0.3679]/1.5032 = **[0.0900, 0.6652, 0.2447]** (sum 0.9999 from rounding; matches the 3-pass answer).

**6. Code.** `code/online_softmax.cu` (parallel merge), `online_softmax*` in `code/inference_algos.py`.

**7. Pitfalls.** The first element: `exp(-inf - (-inf))` is NaN; guard `m == -inf` (the CUDA code does). `expf` costs a special-function unit op; the rescale adds exps vs. the 3-pass. For short rows (<= a warp) that fit in registers, 3-pass in registers is simpler and as fast. The *real* payoff is inside attention (next).

---

## 2. FlashAttention tiling, step by step

**1. Serial baseline.** For each query row: compute all N scores `S = q K^T`, softmax over the N scores, multiply by V. Naive GPU implementations write the full N x N score matrix S to HBM, read it for softmax, write P, read P for P x V.

**2. Why it does not map.** HBM traffic of the intermediate matrices is **O(N^2)** elements, and attention at long N is limited by that traffic, not by FLOPs. You cannot just keep S in shared memory: for N = 4096 one row is already 16 KiB in fp32 and a block of rows is far beyond the ~100 KiB-scale shared memory. And softmax needs the whole row's max and sum before it produces anything (section 1).

**3. Design insight.** Use online softmax so you never need the whole row: **stream K/V in tiles; keep a running (m, l, o) per query; rescale when the max changes**. The N x N matrix never exists in HBM.

Algorithm for one query q (the real kernel does Br queries at once in a block):
```
m = -inf, l = 0, o = 0 (vector of size d)
for each tile j of Bc keys (K_j, V_j are loaded HBM -> SRAM):
    s      = q . K_j^T                       # Bc scores, live only in SRAM/registers
    m_new  = max(m, max(s))
    p      = exp(s - m_new)
    alpha  = exp(m - m_new)                  # shrink factor for everything accumulated so far
    l      = alpha*l + sum(p)
    o      = alpha*o + p . V_j
    m      = m_new
out = o / l
```
Why `o` is valid: after each tile, `o = sum_{seen i} exp(s_i - m) v_i` (unnormalised) and `l = sum exp(s_i - m)`; same induction as section 1, with v_i carried along.

(Attention normally scales scores by 1/sqrt(d). Folding it into q beforehand is standard; `flash_attention.cu` omits it for clarity, it changes nothing about the algorithm.)

**4. Diagram.**
```
 HBM:   Q [N x d]    K [N x d]    V [N x d]            O [N x d]
          |             |            |                    ^
          | load Br     | for j in tiles of Bc:           | write once
          v rows        v   (K_j,V_j)  --> SRAM            |
       +---------------------------------------------+     |
 SRAM: | Q_i (Br x d)   K_j (Bc x d)   V_j (Bc x d)  |     |
       |   S = Q_i K_j^T  (Br x Bc)  <- never leaves |     |
       |   running m[Br], l[Br], O_i[Br x d]         |-----+
       +---------------------------------------------+
 Thread mapping (this module's teaching kernel): grid = one block per query row,
 block = Bc threads, thread t <-> key (j0+t) for the score, thread c<d <-> output column c.
 Production kernels: block = Br query rows, warps own sub-tiles, Q.K^T and P.V on tensor cores.
```

**5. Cost and hand trace.** FLOPs: still O(N^2 d) (unchanged; it is *exact* attention). Extra: the rescale, O(Br d) per tile. HBM traffic: standard attention moves O(N d + N^2) elements (the N^2 is S and P written and re-read). Tiled: Q, O move once (O(N d)); K and V are re-read once per query-block, i.e. N/Br times, so O(N d * N/Br) = O(N^2 d / Br). Br is limited by SRAM size M (tiles of Br x d must fit), so Br is about M/d and traffic is about O(N^2 d^2 / M) (the paper's accounting). For d = 64-128 and tens of KiB of usable SRAM that is a large reduction in N^2-scale traffic versus standard; the exact ratio depends on tile choices, so measure. Memory footprint: O(N) instead of O(N^2).

Hand trace: one query, 4 keys, d = 1 so scores are plain numbers. Scores s = [1, 3, 2, 0], values v = [10, 20, 30, 40], tile size Bc = 2.
- Init m=-inf, l=0, o=0.
- Tile 1 (s=[1,3]): m_new=3, alpha=0 (old m=-inf), p=[e^-2, 1]=[0.1353, 1]; l=1.1353; o=0.1353*10 + 1*20 = 21.353.
- Tile 2 (s=[2,0]): m_new=max(3,2)=3, alpha=1, p=[e^-1, e^-3]=[0.3679, 0.0498]; l=1.1353+0.4177=1.5530; o=21.353 + 0.3679*30 + 0.0498*40 = 21.353 + 11.036 + 1.991 = 34.380.
- out = 34.380 / 1.5530 = **22.14**.
- Check directly: softmax weights [0.0871, 0.6439, 0.2369, 0.0321] dot [10..40] = 0.871 + 12.878 + 7.107 + 1.284 = 22.14. 

To see alpha != 1, reorder keys so the bigger score arrives second: scores [1,2 | 3,0] gives m going 2 -> 3, alpha = e^-1 = 0.368 shrinks the old l and o. Same final answer (the Python test randomises tile sizes and orders).

**6. Code.** `code/flash_attention.cu` (teaching kernel + CPU check), `flash_attention_one_query` in `code/inference_algos.py`.

**7. Pitfalls / when not.** Tail tiles must mask keys beyond N (p = 0, s = -inf). Initialising m = -inf then computing `exp(m - m_new)` gives `exp(-inf)=0` which is fine, but `-inf - -inf` NaN if a whole tile is masked: guard it. If N is short (a few hundred) the N x N matrix fits in cache anyway and the win shrinks. Decode (a single query) has nothing to tile across queries; there the split is over the KV length ("flash-decoding" style: each block does a KV chunk and returns its (m, l, o), merged using the section 1 associative rule). The teaching kernel's K reads are uncoalesced; do not benchmark it.

---

## 3. PagedAttention block table

**1. Serial baseline.** Each sequence gets one contiguous KV buffer big enough for its *maximum* possible length.

**2. Why it does not map.** Output length is unknown in advance. Reserving the maximum wastes most memory (internal fragmentation); allocating exactly and growing needs a copy (and contiguous free space, external fragmentation). Sharing a prompt between beams/samples would need copying the whole prefix. Memory capacity bounds batch size, and batch size bounds throughput in decode.

**3. Design insight.** Do what an OS does: **virtual memory with fixed-size pages**. Cut the KV cache into fixed-size *blocks* of `bs` tokens (e.g. 16). Each sequence has a **block table**: logical block i -> physical block id. Waste per sequence is at most `bs - 1` slots. Blocks are reference-counted, so sequences can share them; writing to a shared block triggers **copy-on-write**.

**Per-token KV size** (so you can budget): `2 (K and V) x layers x kv_heads x head_dim x bytes`. Example assumption: 32 layers, 8 KV heads, head_dim 128, fp16 (2 B): 2 x 32 x 8 x 128 x 2 = 131,072 B = 128 KiB per token. A block of 16 tokens = 2 MiB (all layers).

**4. Diagram.**
```
 Sequence A (len 10, block size 4)            Physical KV pool (blocks)
 logical:  [0 1 2 3][4 5 6 7][8 9 . .]        +----+----+----+----+----+----+
 table A:    0   ->   1   ->   2              | b0 | b1 | b2 | b3 | b4 | .. |
 pos 9 -> block table[9//4=2] = 2, offset 9%4 = 1
 fork -> B shares b0,b1,b2 (ref counts 2). B writes token 10 into shared b2:
         copy-on-write: B gets new b3 holding a copy of b2's contents; b2 ref -> 1.
 Kernel: for query of sequence s:  for logical block i in 0..nblocks-1:
            phys = table[s][i];  load K,V of block phys  (gather)  -> online softmax (sec. 1)
```

**5. Cost, hand trace.** Lookup is O(1) per token (a divide, a modulo, a table read). The attention kernel pays an indirection per block (one table read per bs tokens), amortised; each block's KV is still contiguous, so loads inside a block stay coalesced. The online-softmax merge (sec. 1) is what lets blocks be processed in any order, in any physical location. Trace (matches Python): bs = 4, allocate 10 tokens -> table = [0,1,2], waste = 2 slots (< bs). Fork + append: parent [0,1,2], child [0,1,3], ref counts b0=2, b1=2, b2=1, b3=1. Without paging, forking copies 10 tokens' KV; with paging it copies at most one block (4 tokens, only on write).

**6. Code.** `BlockAllocator`, `PagedSeq` in `code/inference_algos.py`.

**7. Pitfalls / when not.** Block size is a trade-off: small = less waste and more sharing but more table reads and shorter coalesced runs; large = the opposite. With a single request and a known max length, paging is pure overhead. Kernels must handle the gather; many tensor-core kernels want contiguous tiles, so you may need to gather into shared memory first. Forgetting CoW corrupts the sibling sequence's cache (a nasty silent bug).

---

## 4. Radix-tree prefix cache

**1. Serial baseline.** Treat every request independently: recompute prefill for the whole prompt.

**2. Why it fails.** Many requests share long prefixes (system prompt, few-shot examples, earlier chat turns). Recomputing is wasted FLOPs and latency. A flat hash of "whole prompt" only hits on identical prompts; partial overlap is missed.

**3. Design insight.** Index cached KV by **token sequence in a radix tree** (a trie whose edges hold token *runs*, not single tokens). Looking up a new prompt walks from the root and returns the **longest matching prefix**; those KV blocks (from section 3) are reused by reference count, and only the unmatched suffix is prefilled. Inserting a partially-overlapping sequence **splits an edge**.

**4. Diagram.**
```
 insert [1,2,3,4], [1,2,5], [7]:
 root --[1,2]--+--[3,4]   (leaf: KV blocks for tokens 3,4)
       |       +--[5]
       +--[7]
 match([1,2,3,4,9]) = 4 tokens cached -> prefill only token 9
 match([1,2,8])     = 2 (walks edge [1,2]; 8 not a child) -> prefill from 8
 Each edge points at the physical KV blocks (sec. 3) covering its tokens.
```

**5. Cost, hand trace.** Lookup is O(L) in prompt length (not in number of cached prompts). Saved work = matched_len x per-token prefill cost; prefill FLOPs scale roughly with tokens x parameters, so a 90% hit on a 2,000-token prompt avoids about 90% of that prompt's prefill. The tree above has 4 edges (verified in Python); a naive per-token trie would need 6 nodes (tokens 1,2,3,4,5,7) for the same content, and a flat table would store the shared `[1,2]` KV twice.

**6. Code.** `RadixCache` in `code/inference_algos.py`. (It stores token paths only; in a server each edge also holds block ids and a ref count.)

**7. Pitfalls / when not.** Edges split at token granularity but KV lives in blocks of bs tokens: either split KV at block boundaries or let match lengths round down to a block multiple. Cached blocks in use by a running request must be pinned (ref count > 0) and not evicted. Useless when prompts share nothing (pure overhead), and a privacy concern in multi-tenant settings (cache timing can leak whether someone else sent a given prefix). Matching must include everything that affects KV (model, LoRA adapter, etc.), not just tokens.

---

## 5. Continuous-batching scheduler

**1. Serial baseline: static batching.** Group B requests, run until *all* finish, then take the next group.

**2. Why it does not map.** Output lengths vary wildly. Short requests finish early but their slot sits idle until the longest request ends; new arrivals wait for the whole batch. GPU utilisation drops exactly when you want to fill it.

**3. Design insight.** Schedule at **iteration (token) granularity**: after every decode step, retire finished sequences and admit waiting ones into the free slots. Because decode of different sequences is independent (each attends only to its own KV), the batch composition can change every step.

```
each iteration:
    1. remove finished sequences, free their KV blocks
    2. while there is a free slot AND enough free KV blocks:  admit next waiting request
       (its prefill runs this iteration, possibly chunked)
    3. if KV blocks run out mid-flight: preempt a sequence (evict / swap / recompute later)
    4. run ONE forward pass over all running sequences; sample; append tokens
```

**4. Diagram (B = 2 slots, request lengths R1=2, R2=8, R3=3, R4=1).**
```
 step:          1 2 3 4 5 6 7 8 | 9 10 11
 static   A:    1 1 . . . . . . | 3 3  3     (. = idle slot, waiting for R2)
          B:    2 2 2 2 2 2 2 2 | 4 .  .     -> 11 steps
 continuous A:  1 1 3 3 3 4 . .                (R3 enters the moment R1 ends; R4 after R3)
            B:  2 2 2 2 2 2 2 2                -> 8 steps
```

**5. Cost, hand trace.** Useful token-steps = 2+8+3+1 = 14. Slot-steps consumed: static 11 x 2 = 22 (utilisation 14/22 = 64%), continuous 8 x 2 = 16 (87.5%). Both numbers verified by `continuous_batching` in Python. Lower bound on steps is max(max length, ceil(total/B)) = max(8, 7) = 8, achieved here.

**6. Code.** `static_batching`, `continuous_batching` in `code/inference_algos.py` (a model of the scheduling idea, not a server).

**7. Pitfalls / when not.** Admitting a long prefill into a decode step stalls every running sequence's next token (latency spike): *chunked prefill* splits the prompt over several iterations. Admission must reserve KV memory or you will preempt constantly. Per-step scheduling work is CPU overhead; at small batch it can matter. If all requests have the same length (offline batch jobs), static batching is just as good and simpler.

---

## 6. Speculative decoding and the proof that it preserves the distribution

**1. Serial baseline.** Big (target) model emits one token per forward pass; decode is memory-bound, so each pass costs about the same whether it processes 1 token or several.

**2. Why it does not map.** Token t+1 depends on token t: a true sequential dependency; you cannot just compute many future tokens in parallel.

**3. Design insight.** Let a cheap **draft** model guess `gamma` tokens, then have the target model **verify all gamma in one pass** (that pass handles gamma+1 positions at nearly the cost of 1, because decode is bandwidth-bound). Accept/reject so that the output has *exactly* the target distribution.

Per drafted token x ~ q (draft prob), with target prob p at that position:
```
accept with prob  min(1, p(x)/q(x))
if rejected: sample from the residual  r(y) = max(0, p(y) - q(y)) / Z,   Z = sum_y max(0, p(y) - q(y))
             and stop (discard later drafts)
if all gamma accepted: sample one bonus token from the target's next distribution.
```

**Proof (single position).** Let the output be Y. Two ways to produce Y = y:
- Draft proposes y and it is accepted: `q(y) * min(1, p(y)/q(y)) = min(q(y), p(y))`.
- Draft proposes anything and it is rejected, then residual yields y. Total rejection probability: `sum_x q(x) (1 - min(1, p(x)/q(x))) = sum_x (q(x) - min(q(x), p(x))) = 1 - sum_x min(p(x), q(x))`.
  Now `Z = sum_y max(0, p(y) - q(y)) = sum_y (p(y) - min(p(y), q(y))) = 1 - sum min(p, q)`. So **rejection probability = Z** exactly. Then the rejected path gives y with probability `Z * max(0, p(y)-q(y))/Z = max(0, p(y) - q(y))`.
- Sum: `min(q,p) + max(0, p-q) = p(y)` for every y (check both cases: p<=q gives p + 0; p>q gives q + p - q). So `P(Y=y) = p(y)`. QED. Later positions: induct, since the target distribution at position t+1 is conditioned on the accepted prefix, which already has the right distribution; the verification pass computes all those conditionals from the same prefix.

**4. Diagram.**
```
 draft (small, fast, sequential):  t1 -> t2 -> t3 -> t4          (gamma = 4)
 target (one batched pass over positions): [ctx | t1 t2 t3 t4] -> p1 p2 p3 p4 p5
 verify left to right: accept t1? accept t2? accept t3? REJECT -> resample from residual(p3,q3), stop.
 Emitted this round: t1, t2, then 1 resampled token = 3 tokens for ONE target pass.
```

**5. Cost, hand trace.** Numeric check: vocab {0,1}, q = [0.8, 0.2], p = [0.5, 0.5]. Accept prob for token 0: 0.5/0.8 = 0.625; for token 1: min(1, 2.5) = 1. Residual: max(0,[-0.3, +0.3]) = [0, 0.3], Z = 0.3 -> [0, 1].
- P(out=0) = 0.8 x 0.625 = 0.5. P(out=1) = 0.2 x 1 + (rejection prob 0.8 x 0.375 = 0.3) x 1 = 0.5. Equals p. (Python also confirms by sampling 40,000 times and with 200 random distributions in closed form.)
- Acceptance rate per token alpha = sum_y min(p,q) = 0.5 + 0.2 = 0.7 here.
- If acceptances were independent with rate alpha, expected tokens emitted per target pass = `(1 - alpha^(gamma+1)) / (1 - alpha)`; alpha = 0.7, gamma = 4: (1 - 0.16807)/0.3 = **2.77** (an idealised formula; real acceptance varies by position and text).

**6. Code.** `spec_step`, `spec_exact` in `code/inference_algos.py`.

**7. Pitfalls / when not.** Wrong or unnormalised p or q (e.g. after temperature/top-p, both models must be processed the *same* way before the test) silently breaks exactness. Large batches: decode is already compute-dense, so verification of extra tokens is no longer free and speculation can lose. A draft that disagrees with the target (low alpha) wastes time. The gamma+1 tokens' KV from rejected positions must be rolled back (cheap with paged blocks: just shrink the length).

---

## 7. Sampling: temperature, top-k, top-p

**1. Serial baseline.** Sort the whole vocabulary (V ~ 32k-256k) by logit, take the prefix you want, softmax, draw a random number.

**2. Why it does not map.** A full sort per sequence per step is far more work than needed and has poor memory behaviour; softmax over V needs a global reduction; and you do it for every sequence in the batch, every token, so it is on the critical path.

**3. Design insight.** You only need the *top few* candidates plus the *normaliser*. Divide logits by temperature T (T<1 sharpens, T>1 flattens; T -> 0 is argmax). Get top-K by K rounds of block argmax (or a two-stage top-k for large K). The full-vocab denominator `Z = sum exp(l - lmax)` is one block reduction (sec. 1 style). Then top-p is a short serial walk over K candidates: keep the smallest prefix whose cumulative probability >= p, renormalise, invert the CDF with a uniform random number.

**4. Diagram.**
```
 logits row [V] -> /T -> K rounds of block argmax -> cand[0..K) descending
              \-> block reduce Z (denominator over the whole vocab)
 thread 0: cum=0; for r in cand: cum+=prob[r]; keep r; stop when cum>=top_p
           pick = first r with u*cum < running_sum   (u = uniform in [0,1))
 grid: one block per sequence in the batch.
```

**5. Hand trace.** probs = [0.5, 0.3, 0.15, 0.05], top_p = 0.9: cumulative 0.5, 0.8, 0.95 -> stop after the third (0.95 >= 0.9). Kept probabilities renormalised by 0.95: [0.526, 0.316, 0.158]. With u = 0.60: target = 0.60 x 0.95 = 0.57; running sums 0.5, 0.8 -> 0.57 < 0.8 -> pick token 1. With top_k = 2 first: keep [0.5, 0.3] -> renormalised [0.625, 0.375].
Cost: K block-argmax rounds, each O(V/T + log T) per block (the kernel's eligibility test against the previous pick is O(1)) -> O(K V / T); versus sort O(V log V). K must be <= KMAX (32) and <= V in the teaching kernel. Good for K << V.

**6. Code.** `code/sampling.cu` (+CPU reference using the same candidate set and the same uniform).

**7. Pitfalls.** Applying top-p *inside* the top-K set (as the code does) differs slightly from pure top-p when the top K carry less than p of the mass: then the walk just takes all K. Apply temperature **before** softmax, and the same warping in speculative decoding for both models. Random numbers: use one `u` per sequence per step, deterministic seed handling matters for reproducibility. Ties: define tie-breaking, or GPU and CPU disagree. Greedy (T=0) must be special-cased (divide by zero).

---

## 8. Beam search

**1. Serial baseline.** Greedy decoding picks the best token each step; it can miss a higher-probability *sequence* whose first token was slightly worse.

**2. Why it maps awkwardly.** Beam search keeps the `W` best partial sequences; each step expands every beam over the whole vocabulary (W x V candidates) and picks the best W *globally*, which is a top-k over a W x V array, and every surviving beam needs its parent's KV cache.

**3. Design insight.** Treat beams as extra batch rows. Score = sum of log-probs. Selection: per-beam top-W then merge W x W candidates (two-stage top-k, fewer elements to sort). KV: after selection, new beam i continues from parent beam `parent[i]`: with paged KV (sec. 3) that is a **fork** (ref count bump + copy-on-write), not a copy. Finished beams (EOS) move to a completed list, usually ranked with length normalisation `score / length^a`.

**4. Diagram.**
```
 step t:  beams b0 b1 (W=2) --expand--> 2 x V candidates (score = beam_score + logp)
          --global top-W--> picks (parent, token) pairs, e.g. (b0,'a') (b0,'c')
          KV: new beam0 forks b0, new beam1 forks b0 (shared blocks, CoW on first write)
```

**5. Hand trace.** Vocab {0,1}, start token 0. P(next | [0]) = [0.6, 0.4]; P(next | [0,0]) = [0.5, 0.5]; P(next | [0,1]) = [0.9, 0.1]; 2 steps.
- Greedy: 0 (0.6) then 0 or 1 (tie at 0.5; takes 0) -> [0,0,0], probability 0.3.
- Beam W=2: after step 1 keep both [0,0] (0.6) and [0,1] (0.4). Step 2 candidates: [0,0,0]=0.30, [0,0,1]=0.30, [0,1,0]=0.36, [0,1,1]=0.04. Best: [0,1,0] = **0.36 > 0.30**. Beam search found a better sequence than greedy. (Verified in Python.)
Cost per step: W x V logit rows to process; top-k over W x V elements.

**6. Code.** `beam_search` in `code/inference_algos.py`.

**7. Pitfalls / when not.** Beam search is *not* sampling and tends to produce generic, repetitive text in open-ended generation; it shines in translation/summarisation-style tasks. Without length normalisation it favours short outputs (log-probs are negative so more tokens = lower score). It multiplies decode compute and KV by about W. Not compatible with the speculative-decoding exactness argument as written (that was for sampling).

---

## 9. KV-cache eviction policies

**1. Baseline.** Keep everything for every sequence.

**2. Problem.** KV grows linearly with context (128 KiB/token in the example above: a 100k-token context is ~12.2 GiB for ONE sequence by that arithmetic). Capacity runs out; something must go.

**3. Two different questions.**
- **(a) Which cached *blocks* (from finished requests, e.g. prefix cache) to drop?** Policy: LRU over blocks with ref count 0; in a radix tree evict **leaves first** (an interior node's KV is needed by its children).
- **(b) Which *tokens* of a live sequence to drop (approximation!)?** Options: sliding window (keep the most recent W tokens); **window + attention sinks** (also keep the first few tokens, because models dump attention mass on them; dropping them hurts quality badly); score-based "heavy hitter" policies (keep tokens with large accumulated attention). These change the model's output; they are lossy.

**4. Diagram.**
```
 tokens:   0 1 | 2 3 4 5 6 7 | 8 9 10 11        sinks=2, window=4, n=12
 kept:     X X |  (evicted)  | X X  X  X         keep = [0,1,8,9,10,11]
 LRU of prefix blocks:  [oldest] B C A D E [newest]; capacity 3 -> evict from the old end
```

**5. Hand trace.** LRU capacity 3, accesses A B C A D E: A,B,C fill; A touched -> order B C A; D arrives, evict B -> C A D; E arrives, evict C -> A D E. Final **[A, D, E]** (verified). Sinks example above verified. Cost: LRU with a hash map + doubly linked list = O(1) per access (Python `OrderedDict` models it).

**6. Code.** `LRUKV`, `window_with_sinks` in `code/inference_algos.py`.

**7. Pitfalls.** Evicting a block someone still references = crash or wrong output: always check ref counts. Lossy token eviction can silently degrade long-range recall (needle-in-haystack tasks); evaluate on your task. Recompute-on-evict (drop and re-prefill later) is exact but costs FLOPs; swap-to-CPU costs PCIe bandwidth. Choose by which is cheaper for your hardware.

---

## 10. MoE routing: top-k gating and load balancing

**1. Serial baseline.** Dense feed-forward layer: every token goes through the same big FFN.

**2. Why MoE does not map directly.** A Mixture-of-Experts layer has E separate FFNs ("experts"); a **router** picks k per token. Tokens are scattered to experts irregularly: expert loads are uneven (some experts get far more tokens), per-expert matmuls have different sizes, and across GPUs this becomes an all-to-all exchange. The slowest (most loaded) expert determines step time.

**3. Design insight.** Router: `p = softmax(x W_r)` over E experts; take top-k indices; **renormalise** the k weights to sum to 1; output = sum of weight x expert_i(x). Fix imbalance with (i) a **capacity** per expert (cap = capacity_factor x T k / E; tokens beyond it are dropped or rerouted), and (ii) an **auxiliary load-balancing loss** during training: `L_aux = E * sum_e f_e P_e` where `f_e` = fraction of routed assignments going to expert e, `P_e` = mean router probability for e. It equals 1 when both are uniform (the balanced reference point; the gradient flows through P_e and pushes toward it) and approaches E when everything collapses onto one expert.

**4. Diagram.**
```
 tokens [T x H] --router--> probs [T x E] --top-k--> (expert id, weight) x k per token
 count per expert (atomicAdd)  -> offsets (prefix sum) -> permute tokens so each expert's
 tokens are contiguous -> grouped GEMM per expert -> un-permute, weighted sum.
 Thread mapping (code): one thread per token; E=8 is tiny so serial in-thread softmax/top-k is fine.
```

**5. Hand trace.** Token logits [2, 1, 0, -1]: exp = [7.389, 2.718, 1, 0.368], sum 11.475 -> p = [0.644, 0.237, 0.087, 0.032]. Top-2 = experts 0 and 1; renormalised: 0.644/0.881 = **0.731**, 0.237/0.881 = **0.269** (matches Python). Aux loss, E=4, top-1, 8 tokens: if tokens go to experts 0,1,2,3,0,1,2,3 (confident router, logit gap 5), then f_e = 0.25 for all e and by symmetry P_e = 0.25, so L = 4 x (4 x 0.25 x 0.25) = **1.0** (Python prints 1.000). If all 8 tokens go to expert 0 with p_0 = 0.98 (logit gap 5): f_0 = 1, P_0 = 0.98 -> L = 4 x 0.98 = **3.92**. Capacity: 8 tokens all to one expert with cap 2 -> 6 dropped; spread evenly -> 0 dropped.
Cost: router GEMM T x H x E (cheap); top-k O(E k) per token; experts' FLOPs scale with k, not E (that is the point: parameters grow with E, compute with k).

**6. Code.** `code/moe_gating.cu`, and `moe_route`, `load_balance_loss`, `capacity_drop` in `code/inference_algos.py`.

**7. Pitfalls / when not.** Dropping tokens by capacity changes outputs and is order-dependent (atomics make *which* tokens drop non-deterministic). Many tiny experts with small batches underutilise the GPU (small grouped GEMMs). Without a balancing mechanism the router collapses to a few favourite experts. MoE adds memory (all experts must be resident) and communication (all-to-all); for small models or small clusters a dense model may be simply better.

---

## How the pieces fit together

```
 request --> radix cache lookup (4) --> scheduler (5) admits it --> paged KV (3)
   decode step: attention kernel reads KV via block table, online softmax inside (1,2)
                MoE layers route tokens (10)
                sampling kernel picks token (7)  [or beam search (8)] [or draft+verify (6)]
   memory pressure: eviction (9) frees blocks; preempt/recompute if needed
```

## Reading order and what to do

1. Run `python3 code/inference_algos.py`; read each `demo_*` next to its README section.
2. Compile and run the four `.cu` files; fix compile slips; confirm PASS.
3. Do `exercises.md`; use `cheatsheet.md` for review.

## Papers (exact titles; look them up yourself)

- "Online normalizer calculation for softmax"
- "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness"
- "Efficient Memory Management for Large Language Model Serving with PagedAttention"
- "SGLang: Efficient Execution of Structured Language Model Programs" (RadixAttention)
- "Orca: A Distributed Serving System for Transformer-Based Generative Models" (iteration-level scheduling)
- "Fast Inference from Transformers via Speculative Decoding"
- "Accelerating Large Language Model Decoding with Speculative Sampling"
- "The Curious Case of Neural Text Degeneration" (top-p); "Hierarchical Neural Story Generation" (top-k)
- "Efficient Streaming Language Models with Attention Sinks"
- "H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models"
- "Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer"
- "Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity"
