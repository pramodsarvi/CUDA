# Exercises -- Module 33

Code is untested in the authoring environment; if something fails to compile, check the CUDA/NCCL docs.

## Warm-up

**E1. Weight and KV arithmetic (paper).** A model has 34B parameters, 48 layers, 8 KV heads, head_dim 128.
(a) bf16 weight size? (b) KV bytes per token? (c) KV for 16 sequences x 4096 tokens? (d) Minimum TP on
80 GB GPUs if you want <= 60% of memory for weights?
*Expected:* (a) 68 GB; (b) 2*48*8*128*2 = 196,608 B = 192 KiB; (c) 65,536 tokens * 192 KiB = 12 GiB;
(d) 68/TP <= 48 -> TP >= 2 (use 2; 4 if you want KV headroom).
*Hint:* bytes = params * 2 for bf16.

**E2. Read your topology.** Run `nvidia-smi topo -m` (or reason about the legend in lesson 2 for a
sample you find in docs). Draw the box as an ASCII diagram and mark which GPU groups are safe for TP.
*Expected:* groups connected by `NV#` form the TP candidates; `SYS` pairs should not share a TP group.

**E3. Run the cost model.** Run `python3 code/allreduce_cost.py`. Change `N` to 2, 4, 8 and plot (or
tabulate) decode batch-1 per-forward comm time.
*Expected:* steps grow with N (`2(N-1) * alpha`), bytes term barely changes; time rises roughly linearly in N for this latency-bound case.
*Hint:* the ring byte term `2(N-1)/N` saturates near 2.

## Core

**E4. Peer bandwidth map.** Build and run `p2p_bandwidth.cu` on a multi-GPU machine. Compare the matrix with
`nvidia-smi topo -m`. Explain any GPU pair that is notably slower.
*Expected:* NV# pairs fast, PCIe pairs slower, cross-socket slowest; pairs with peer-matrix 0 slowest.
*Hint:* make sure the buffer is large; try 64 MiB vs 512 MiB and observe the small-size effect.

**E5. Fit the alpha-beta model to NCCL.** Run `nccl_allreduce.cu`. From the smallest message estimate
`2(N-1)*alpha` (time at tiny size); from the largest, estimate `B_eff` using `busbw`. Plug into `ring_allreduce` and
compare with the middle sizes.
*Expected:* model within tens of percent at extremes; mid-size deviates because NCCL switches algorithms/protocols.
*Hint:* use `bytes/time` at largest size; subtract the latency term first.

**E6. Prove TP exactness, then break it.** Run `tp_mlp_sim.py`. Modify it to split W1 by rows without a pre-GELU sum and
measure the error; then add a bias `b1` (size F) and decide how it must be split.
*Expected:* error is O(1); `b1` must be split by columns like W1's outputs. A bias `b2` added after the all-reduce must be added once, not N times.
*Hint:* adding it on every rank before the sum multiplies it by N.

**E7. Skewed MoE.** In `moe_router.py` change the bias to the router (the `Wg[:,0] +=` line), EP=2/4/8, and K=1/2/4.
Report imbalance and cross-GPU fraction.
*Expected:* larger skew -> higher max/mean; larger EP -> cross fraction approaches (EP-1)/EP; larger K -> more bytes dispatched in proportion.
*Hint:* print `send` for each setting.

## Stretch

**E8. Layout design.** 70B-class model (80 layers, hidden 8192, 8 KV heads), 16 GPUs as 2 nodes x 8 NVLink GPUs.
Propose TP/PP/DP for (a) lowest single-stream latency, (b) max throughput at relaxed latency. Justify with allreduce_cost.py
numbers (edit constants for a cross-node link of 25 GB/s, alpha 20 us).
*Expected:* (a) TP=8 within a node, second node as DP replica or idle; TP=16 across nodes pays slow-link latency 160 times per token. (b) TP=4 or 8 x DP, PP only if memory forces it.
*Hint:* compute `160 * ring_allreduce(16 KiB, N, B, alpha)` per option.

**E9. Disaggregation break-even.** Using `kv_transfer_cost.py`, find the prompt length where KV transfer
(50 GB/s) equals 10% of modelled prefill compute for a 70B model. Then explain what changes with fp8 KV and with a model using MHA.
*Expected:* transfer and prefill both scale linearly in prompt length, so the ratio is constant under these formulas (~2% here); the break-even depends on link/compute rates, not prompt length. Lengths matter via fixed overheads, queueing and attention's quadratic term.
*Hint:* write both as `c * prompt`.

**E10. All-to-all kernel plan (design).** Sketch how you would implement MoE dispatch: sort tokens by expert, compute per-destination counts,
exchange counts, then exchange payloads. List the data structures and which NCCL/CUDA calls you would use.
*Expected:* a count exchange (small all-to-all), prefix sums for offsets, a permutation kernel, an all-to-all of variable sizes (grouped send/recv), and an inverse permutation on combine.
*Hint:* variable-size all-to-all needs counts first because receivers must size their buffers.

## Self-check quiz

1. How many bytes does each GPU send in ring all-reduce of S bytes over N GPUs?
2. Which parallelism has no collectives in the forward pass?
3. Why is the first MLP matrix split by columns and the second by rows?
4. Why does decode batch size barely change all-reduce time?
5. Which `nvidia-smi topo -m` entry is slowest, PIX or SYS?
6. What does GQA do to KV transfer size?
7. Why can MoE run slowly although few experts compute per token?
8. Name two reasons to disaggregate prefill and decode.
9. How many all-reduces per transformer layer in standard TP?
10. all-reduce equals which two collectives?

### Answers

1. `2(N-1)/N * S` (approaches 2S).
2. Data parallelism (replicas).
3. Column split lets elementwise GELU run locally; row split of W2 yields partial sums combined by one all-reduce.
4. Message is small, so the latency (steps*alpha) term dominates.
5. SYS (crosses the inter-socket link).
6. Shrinks it proportionally to the fewer KV heads (e.g. 8x for 64 -> 8).
7. Load imbalance and all-to-all communication; the slowest GPU sets step time, and weights of many experts must still be read.
8. Remove prefill/decode interference; allow different parallelism per phase (also independent scaling and meeting TTFT and TPOT SLOs).
9. Two (after attention, after MLP).
10. Reduce-scatter followed by all-gather.
