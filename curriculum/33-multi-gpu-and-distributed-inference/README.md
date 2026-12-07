# Module 33 -- Multi-GPU and Distributed Inference

> **Honesty notice.** Nothing in this module was compiled or run when it was written (no GPU, no
> compiler, and no numpy were available). The two `.cu` files are untested; the `.py` files
> `allreduce_cost.py` and `kv_transfer_cost.py` were executed (and the quoted numbers re-checked during review) and their output is quoted below as
> *model output from assumed constants*, not as measurements. `tp_mlp_sim.py` and `moe_router.py`
> need numpy and were not run. Every hardware number (GB/s, microseconds) is an **illustrative
> assumption** you should replace with your own measurements (lesson 3 shows how). API names used
> are the standard CUDA runtime and NCCL ones; if a signature fails to compile on your toolkit,
> trust the official CUDA Runtime API and NCCL documentation over this text.

## Goal

By the end you can (1) read a GPU interconnect topology and predict which links will bottleneck a
job, (2) compute the communication cost of tensor, pipeline, data and expert parallelism from the
model shape, (3) choose a parallelism layout for a given model, GPU count and latency target,
(4) explain MoE routing and why expert-parallel needs all-to-all, and (5) explain disaggregated
prefill/decode and size the KV-cache transfer it needs.

## Prerequisites

| Need | Where |
|---|---|
| Launching kernels, memory copies, events/timing | repo examples 001 (vector add), 006 (timing with events), 011 (unified memory) |
| Matrix multiply basics (what a GEMM is) | repo example 005 (tiled matrix multiply) |
| Reductions (a sum across threads) | repo example 004 (reduction sum); all-reduce is the same idea across GPUs |
| Streams and async copies | repo example 007 (streams) |
| Transformer anatomy (attention + MLP, KV cache) | earlier curriculum modules on LLM inference basics; quick recap in lesson 1 |

Hardware: lessons 1-2 and the Python scripts need only a laptop. Lessons 3-4 code needs >= 2 NVIDIA
GPUs (and NCCL for `nccl_allreduce.cu`).

**Time estimate:** 12-16 hours: reading 5 h, Python cost models 2 h, GPU labs 3-4 h (if you have
hardware), exercises 3-4 h.

## Lesson list

1. Why one GPU is not enough: memory and bandwidth arithmetic
2. Interconnect topology: PCIe, NVLink, NVSwitch, InfiniBand/Ethernet
3. Measuring links: P2P copies and `nvidia-smi topo -m` (code: `p2p_bandwidth.cu`)
4. Collectives and NCCL: all-reduce, all-gather, reduce-scatter, all-to-all (code: `nccl_allreduce.cu`)
5. All-reduce cost math: ring, tree, alpha-beta model (code: `allreduce_cost.py`)
6. Tensor parallelism for inference (code: `tp_mlp_sim.py`)
7. Pipeline parallelism and data parallelism
8. Mixture-of-Experts and expert parallelism (code: `moe_router.py`)
9. Disaggregated prefill/decode and KV-cache transfer (code: `kv_transfer_cost.py`)
10. Choosing a layout: a decision procedure and common failure modes

---

## Lesson 1 -- Why one GPU is not enough

**Intuition.** A GPU has two scarce things: memory capacity (to hold weights and KV cache) and
memory bandwidth (to stream them every token). Decoding one token requires reading *all active
weights* once. If a model does not fit, or reading it is too slow for your latency target, you
split it across GPUs. Splitting adds a new cost: GPUs must talk.

```
 One GPU                         Eight GPUs (tensor parallel)
 +---------------------+         +----+----+----+----+----+----+----+----+
 | weights 140 GB  XXX |  does   |17GB|17GB|17GB|17GB|17GB|17GB|17GB|17GB|
 | KV cache            |  not    +----+----+----+----+----+----+----+----+
 | (80 GB total VRAM)  |  fit        each GPU streams only 1/8 of weights
 +---------------------+             but must exchange activations 2x/layer
```

**Cost model with worked numbers.** Weights in bf16 take 2 bytes per parameter.

| Model | Params | bf16 weight bytes | Fits in one 80 GB GPU? |
|---|---|---|---|
| 8B-class | 8e9 | 16 GB | yes, with room for KV |
| 70B-class | 70e9 | 140 GB | no -> need >= 2 GPUs, realistically 4-8 |

Decode is memory-bound: lower bound per token ~ `weight_bytes / memory_bandwidth`. If a GPU's
HBM bandwidth were (assumed) 3 TB/s, reading 140 GB takes ~47 ms on one hypothetical big GPU, but
split across 8 GPUs each reads 17.5 GB -> ~5.8 ms of weight streaming. That is the *benefit* of
parallelism (more total bandwidth); the *cost* is the communication in lessons 5-7.

KV cache size per token = `2 * layers * kv_heads * head_dim * bytes`. For a 70B-class GQA shape
(80 layers, 8 KV heads, head_dim 128, bf16): `2*80*8*128*2 = 327,680 B = 320 KiB` per token.
A 8192-token context is 2.5 GiB per sequence (script output of `kv_transfer_cost.py`).

> **What the hardware does:** each GPU has its own HBM (high-bandwidth memory). A GPU cannot
> load from another GPU's HBM like local memory by default; data moves only by explicit copies,
> collectives, or (with peer access) direct loads/stores over the interconnect.

## Lesson 2 -- Interconnect topology

**Intuition.** "8 GPUs in a box" is not a flat network. The path between two GPUs decides your
bandwidth. Think of it as roads: NVLink is a multi-lane highway between GPUs; PCIe is a smaller
road shared with CPUs, disks and NICs; the network between servers is a country road.

```
 PCIe-only server                          NVSwitch server (e.g. 8-GPU HGX-style)
   CPU0 ---QPI/UPI--- CPU1                   GPU0 GPU1 GPU2 GPU3 GPU4 GPU5 GPU6 GPU7
    |                  |                       \   |   |   |   |   |   |   /
  PCIe sw           PCIe sw                   +------ NVSwitch fabric ------+
  /  \              /  \                      every GPU <-> every GPU at full
 G0  G1            G2  G3                     NVLink speed (non-blocking)
 G0<->G1: one PCIe switch hop
 G0<->G2: crosses CPU interconnect (slowest)
```

| Link | Role | Rough scale (illustrative; check your hardware's datasheet) |
|---|---|---|
| PCIe | GPU-CPU, GPU-NIC, GPU-GPU without NVLink | tens of GB/s per direction (generation dependent) |
| NVLink (direct) | GPU-GPU, a few GPUs wired point-to-point | hundreds of GB/s aggregate per GPU on recent generations |
| NVSwitch | switch chips making NVLink all-to-all | all GPUs in the node see full NVLink bandwidth to each other |
| InfiniBand / RoCE Ethernet | node-to-node | tens of GB/s per NIC (e.g. a 400 Gb/s NIC = 50 GB/s) |

Rule of thumb (an order-of-magnitude statement, not a spec): intra-node NVLink is roughly an order
of magnitude faster than inter-node networking, and PCIe sits in between or below. Hence:
**put chatty parallelism (tensor, expert) inside an NVLink domain; put less chatty parallelism
(pipeline, data) across nodes.**

`nvidia-smi topo -m` prints a matrix. Legend (exact names as printed by the tool; confirm with
`nvidia-smi topo -h` on your machine):

| Cell | Meaning |
|---|---|
| `X` | same GPU |
| `NV#` | connected by # NVLinks |
| `PIX` | path crosses at most a single PCIe bridge |
| `PXB` | path crosses multiple PCIe bridges, not the host bridge |
| `PHB` | path crosses a PCIe host bridge (usually the CPU) |
| `NODE` | crosses PCIe host bridges within a NUMA node |
| `SYS` | crosses the inter-socket interconnect (slowest) |

Newer rack-scale systems extend the NVLink domain beyond one box; the same principle holds:
find where the fast domain ends and keep tensor/expert parallel groups inside it.

## Lesson 3 -- Measuring links (code: `code/p2p_bandwidth.cu`)

**Intuition.** Never trust a spec sheet for your cluster; measure. **Peer-to-peer (P2P)** means
GPU A reads/writes GPU B's memory directly instead of going via host RAM.

```
 without P2P:  GPU0 --PCIe--> host RAM --PCIe--> GPU1     (2 hops, CPU involved)
 with P2P:     GPU0 ======NVLink or PCIe P2P======> GPU1   (1 hop)
```

APIs used (real CUDA runtime): `cudaDeviceCanAccessPeer(&can, dev, peer)`,
`cudaDeviceEnablePeerAccess(peer, 0)` (called while the current device is the accessor),
`cudaMemcpyPeerAsync(dst, dstDev, src, srcDev, bytes, stream)`.

**Cost model.** Measured copy time `t` for `B` bytes gives `bandwidth = B / t`. Use big buffers
(the code uses 256 MiB) so fixed launch latency (microseconds) is negligible: for 256 MiB at an
assumed 200 GB/s, `t = 1.3 ms`, versus ~10 us overhead = 0.8% error.

**Expected behaviour (reasoning).** NVLink-connected pairs print a markedly larger number than
PCIe-only pairs; pairs that cross sockets are lowest; the diagonal prints `-`. If the peer matrix
shows 0 for some pair, copies are staged through the host. Compare with `nvidia-smi topo -m`: the
`NV#` cells should match the fast cells.

## Lesson 4 -- Collectives and NCCL (code: `code/nccl_allreduce.cu`)

**Intuition.** A **collective** is an operation all GPUs in a group take part in together.
**NCCL** (NVIDIA Collective Communications Library, pronounced "nickel") implements them, choosing
algorithms and routes (NVLink, PCIe, network) for you.

```
 Start: each GPU holds a different vector             (4 GPUs, 4 chunks each)
 GPU0: [a0 a1 a2 a3]  GPU1: [b0 b1 b2 b3]  GPU2: [c0 ..]  GPU3: [d0 ..]

 all-reduce(sum)   every GPU ends with [a0+b0+c0+d0, a1+..., a2+..., a3+...]   (everyone: full sum)
 reduce-scatter    GPU i ends with only chunk i of the sum                      (sum, sharded)
 all-gather        every GPU ends with all chunks concatenated (no summing)
 broadcast         one GPU's data copied to all
 all-to-all        GPU i sends its chunk j to GPU j; GPU j receives chunk j from all  (a transpose)
 send/recv         point-to-point (used by pipeline parallelism)

 Identity:  all-reduce = reduce-scatter + all-gather
```

| Collective | NCCL function | Used for |
|---|---|---|
| all-reduce | `ncclAllReduce` | tensor-parallel partial sums |
| all-gather | `ncclAllGather` | gathering sharded activations/logits |
| reduce-scatter | `ncclReduceScatter` | sequence-parallel / sharded sums |
| broadcast | `ncclBroadcast` | share inputs/weights |
| send / recv | `ncclSend`, `ncclRecv` | pipeline stages, KV transfer |
| all-to-all | built from grouped `ncclSend`/`ncclRecv` (in recent NCCL also `ncclAlltoAll`; check your version) | expert-parallel dispatch/combine |

Call pattern in the code: `ncclCommInitAll(comms, N, devs)` creates N communicators in one process;
wrap the per-GPU `ncclAllReduce(send, recv, count, ncclFloat, ncclSum, comm, stream)` calls in
`ncclGroupStart()` / `ncclGroupEnd()` so one thread can drive all GPUs without deadlock. Multi-process
jobs (the norm in production) instead share a `ncclUniqueId` (via `ncclGetUniqueId`) and each process
calls `ncclCommInitRank`; frameworks such as PyTorch do this for you.

> **What the hardware does:** NCCL launches *kernels* on each GPU that read/write peer memory or
> network buffers. Collectives are asynchronous on the stream you pass, so they can overlap
> with compute kernels on other streams.

The code prints `algbw` (bytes/time) and `busbw = algbw * 2(N-1)/N` (the all-reduce convention
used by the nccl-tests tool, which makes the number comparable to link speed regardless of N).
Expect: tiny messages -> microseconds dominated by latency, busbw near zero; huge messages ->
busbw plateau set by the slowest link on the path.

## Lesson 5 -- All-reduce cost math (code: `code/allreduce_cost.py`)

**Intuition.** Ring all-reduce arranges GPUs in a circle. Chop the data into N chunks. Pass chunks
around the circle N-1 times while adding (reduce-scatter), then N-1 more times to distribute the
finished chunks (all-gather).

```
 4 GPUs in a ring:   G0 -> G1 -> G2 -> G3 -> G0
 phase 1 (reduce-scatter, 3 steps): each step every GPU sends one chunk (S/4) to its neighbour,
         neighbour adds it to its own copy.     After: GPU i owns the complete sum of chunk i.
 phase 2 (all-gather, 3 steps):     each step every GPU forwards a finished chunk.
 Per-GPU bytes sent = 2 * (N-1)/N * S     -> approaches 2S as N grows (nearly independent of N!)
```

**Alpha-beta model.** `T = steps * alpha + bytes_moved / B`

- ring all-reduce: `steps = 2(N-1)`, `bytes_moved = 2(N-1)/N * S`
- all-gather / reduce-scatter (ring): `steps = N-1`, `bytes = (N-1)/N * S_total`
- tree: fewer latency steps (~`2 log2 N`) but more bytes per link in the simple version; NCCL picks
  ring vs tree (and other algorithms) by message size and topology.

`alpha` = latency per step, `B` = bandwidth per link per direction, `S` = message bytes.

**Worked numbers (model output of `allreduce_cost.py`; assumes B = 450 GB/s NVLink-class,
25 GB/s PCIe-class, alpha = 5 / 10 us, N = 8, hidden 8192, 80 layers, bf16, 2 all-reduces per
layer = 160 per forward).** These are *assumed constants*, not measurements.

| Phase | Message per all-reduce | NVLink-class: per op / per forward | PCIe-class: per op / per forward |
|---|---|---|---|
| decode, batch 1 | 16 KiB | 70 us / 11.2 ms | 141 us / 22.6 ms |
| decode, batch 64 | 1 MiB | 74 us / 11.9 ms | 213 us / 34.1 ms |
| prefill, 4096 tokens | 64 MiB | 331 us / 53 ms | 4.8 ms / 774 ms |

Reading the table:
- **Decode is latency-bound.** Going from batch 1 to 64 barely changes time because the `alpha`
  term dominates (the script reports ~94-100% latency share on NVLink-class). Reducing steps
  (fewer GPUs in the TP group, better algorithm, fusing all-reduce with neighbouring ops) beats adding bandwidth.
- **Prefill is bandwidth-bound.** Slow links (PCIe-class) cost >10x more. This is why tensor
  parallel across PCIe-only GPUs hurts prefill throughput badly.
- Hand check, prefill NVLink: `2*7/8*64 MiB = 112 MiB = 1.174e8 B`; `/450e9 = 261 us`; plus 14 steps *
  5 us = 70 us -> 331 us. Matches.

Compare with the compute: a decode step's weight streaming might be ~6 ms for the same 8-GPU
setup (lesson 1, assumed HBM speed), so ~11 ms of modelled communication would *dominate*. Real
systems shrink it with fused/custom all-reduce kernels and by overlapping; treat the model as an
upper-level sanity check, then measure.

## Lesson 6 -- Tensor parallelism (code: `code/tp_mlp_sim.py`)

**Intuition.** Tensor parallelism (TP) splits each weight matrix across GPUs so every layer's math is
shared. Do it so that only **one all-reduce per block** is needed (the Megatron-LM pattern).

```
 MLP:  Y = GELU(X W1) W2          (X: tokens x H, W1: H x F, W2: F x H)

            W1 split by COLUMNS          W2 split by ROWS
 X ──┬──> [X W1_0] GELU ──> [h0] ──> h0 W2_0 ──> P0 ─┐
     ├──> [X W1_1] GELU ──> [h1] ──> h1 W2_1 ──> P1 ─┼─ all-reduce(sum) ─> Y (on every GPU)
     └──> ... (X replicated)                 ... Pn ─┘
 no communication until the single all-reduce at the end
```

Why column-then-row? GELU is elementwise, so each GPU can apply it to its slice of `h` with no
exchange. Splitting W1 by rows would need a sum *before* GELU, because `GELU(a)+GELU(b) != GELU(a+b)`;
`tp_mlp_sim.py` demonstrates both facts numerically.

**Attention:** split heads across GPUs (each GPU computes its heads' Q, K, V and attention), then
the output projection is row-split -> one all-reduce. **KV cache is sharded by head**, so per-GPU
KV memory shrinks by TP, *until TP exceeds the number of KV heads*; beyond that KV heads must be
replicated (for 8 KV heads and TP=16, each KV head lives on 2 GPUs) and extra GPUs stop saving KV memory.

**Cost.** Per layer: 2 all-reduces of `tokens * hidden * bytes`. Per forward: `2 * layers`
(160 for the 80-layer example). Compute per GPU and weight reads fall by ~1/TP; communication
does not. Speedup flattens when comm >= compute (lesson 5 numbers).

| TP degree | Weight bytes/GPU (70B bf16) | All-reduce steps (ring) per op | Comment |
|---|---|---|---|
| 1 | 140 GB | 0 | does not fit one 80 GB GPU |
| 2 | 70 GB | 2 | tight on 80 GB, little KV room |
| 4 | 35 GB | 6 | common minimum |
| 8 | 17.5 GB | 14 | NVLink node; more KV room, more latency |

**Practical checks:** head counts and FFN dims must divide by TP; vocabulary/embedding and the
LM head are also sharded (logits need an all-gather or a distributed argmax/sampling).

## Lesson 7 -- Pipeline and data parallelism

**Pipeline parallelism (PP).** Assign consecutive layers to different GPUs; activations flow stage to stage
with point-to-point `send/recv`.

```
 GPU0: layers 0-19 ──act──> GPU1: layers 20-39 ──act──> GPU2: 40-59 ──act──> GPU3: 60-79
 Communication: one activation tensor (tokens*hidden*bytes) per stage boundary -- small, one-directional.
 Problem: with ONE request in flight only one stage works at a time ("bubble").
   time:  t0   t1   t2   t3   t4   t5
   GPU0:  A    B    C    D
   GPU1:       A    B    C    D        <- micro-batching keeps stages busy
   GPU2:            A    B    C    D
```

Pros: tiny communication, works over slower links and across nodes. Cons: no latency reduction for
a single request (a token still passes through every layer sequentially, plus hop latency), needs
many concurrent micro-batches to fill, and each decode step's hop adds `alpha` per boundary.
Good for **throughput**, poor for **single-stream latency**.

**Data parallelism (DP).** Run complete copies of the model (each itself maybe TP/PP) and route different requests to
different replicas. No collectives in the forward path at all; throughput scales ~linearly with replicas;
costs memory (weights duplicated). Load balancing and KV-cache-aware routing (send a request to the replica
that already holds its prefix) matter.

| Strategy | Comm per layer | Latency effect | Memory effect | Best placement |
|---|---|---|---|---|
| Tensor (TP) | 2 all-reduce of activations | lowers (until comm-bound) | weights/KV shrink by TP | inside NVLink domain |
| Pipeline (PP) | 1 p2p per stage boundary | no gain, small cost | weights shrink by PP | across nodes/slow links |
| Data (DP) | none | none | duplicates weights | anywhere |
| Expert (EP) | 2 all-to-all per MoE layer | depends on balance | experts shrink by EP | NVLink domain preferred |

Combining: e.g. TP=8 inside a node x PP=2 across two nodes x DP over remaining replicas.
`world_size = TP * PP * DP` (for MoE, EP is typically carved out of the same GPUs; check how your
engine composes them).

## Lesson 8 -- MoE and expert parallelism (code: `code/moe_router.py`)

**Intuition.** A Mixture-of-Experts (MoE) layer replaces one big MLP with E smaller MLPs ("experts") and
a small **router** (gate) that picks the top-k experts per token. Parameters are large (all experts
exist) but compute per token is small (only k run). Decode still must *read* the weights of whichever
experts the batch touches, so memory/bandwidth stays significant.

```
 token x ──> router: logits = x Wg  (E numbers) ──> top-k (e.g. k=2) ──> weights w1,w2 (softmax over the k)
                                │
              ┌─────────────────┴──────────────┐
              ▼                                ▼
          expert 3: MLP_3(x)              expert 11: MLP_11(x)
              └────────  y = w1*MLP_3(x) + w2*MLP_11(x)  ────────┘
```

**Expert parallelism (EP).** Place different experts on different GPUs. Each token must travel to the GPU(s)
holding its chosen experts and the results travel back:

```
 1. route (local)         2. dispatch all-to-all      3. grouped GEMM per local expert     4. combine all-to-all
 tokens on GPU i   ─────> tokens regrouped by expert  ─────> expert MLPs run on their ─────> outputs return, are
 pick experts             (each GPU sends to every           own GPU on batches of           weighted-summed at
                          other GPU)                         tokens                          the owner GPU
```

**Cost (from `allreduce_cost.py`, assumed NVLink-class constants, hidden 4096, top-2, bf16, N=8):**
bytes per token per layer = `4096*2 bytes * 2 experts = 16 KiB` dispatched plus the same combined.
Of that, a fraction `(N-1)/N` crosses GPUs under uniform routing. At 4096 tokens/GPU the script gives ~331 us
for dispatch+combine in this model; at 1 token/GPU ~70 us (latency-bound, like decode all-reduce).

**The real enemy: imbalance.** The step finishes when the slowest GPU finishes. If one expert is "hot",
its GPU gets more tokens. `moe_router.py` builds a deliberately skewed router and prints max/mean
load, the all-to-all send matrix, and capacity-factor token drops. Training uses auxiliary
load-balancing losses; inference engines often replicate hot experts, rebalance placement, or use
dropless grouped GEMM.

**Grouped GEMM.** Each local expert receives a different number of tokens; running one
GEMM per expert wastes launches, so engines batch them into one "grouped GEMM" kernel (CUTLASS
supports grouped problems; see the CUTLASS documentation and its grouped GEMM examples). Tokens are first sorted/permuted
by expert so each expert's tokens are contiguous.

**EP vs TP for experts:** TP splits each expert's matrices (all-reduce per MoE layer); EP keeps
experts whole (all-to-all per layer). With many small experts EP keeps GEMMs larger and avoids
all-reduce, but is sensitive to imbalance and needs good all-to-all (NVLink or a fast
network with GPU-initiated communication libraries; consult the docs of your engine/library).

## Lesson 9 -- Disaggregated prefill/decode and KV transfer (code: `code/kv_transfer_cost.py`)

**Intuition.** Serving has two phases with opposite personalities.

| | Prefill | Decode |
|---|---|---|
| Work | process the whole prompt at once | one new token per step per sequence |
| Bound by | compute (big GEMMs) | memory bandwidth (stream weights + KV) |
| Metric hurt | TTFT (time to first token) | TPOT/ITL (time per output token) |
| Likes | big batches of tokens, high TP for speed | large batches of sequences, memory capacity |

Running both on the same GPUs means a long prefill stalls everyone's decode (interference) and
one parallelism config must serve both. **Disaggregation** uses separate GPU pools:

```
 request ─> [ PREFILL pool ] ──KV cache transfer──> [ DECODE pool ] ─> tokens streamed to user
            compute-optimised                       bandwidth/capacity-optimised
            own TP degree, no decode interference   own TP/DP, large steady batches
```

**Transfer cost.** KV bytes per token (70B-class GQA) = 320 KiB. Model output of `kv_transfer_cost.py`
(assumed link speeds):

| Prompt tokens | KV size | 25 GB/s | 50 GB/s | 450 GB/s |
|---|---|---|---|---|
| 1,024 | 0.31 GiB | 13 ms | 7 ms | 0.7 ms |
| 8,192 | 2.5 GiB | 107 ms | 54 ms | 6 ms |
| 32,768 | 10 GiB | 430 ms | 215 ms | 24 ms |
| 8,192 if MHA (64 KV heads) | 20 GiB | 859 ms | 430 ms | 48 ms |

GQA/MQA (fewer KV heads) shrink the transfer 8x here, quantised KV (e.g. fp8) halves it again.
The prefill compute time for the same prompt is typically hundreds of ms to seconds
(the script's illustrative estimate is ~2.9 s for 8192 tokens at an assumed 400 TFLOP/s effective,
whole-model), so the transfer can be **overlapped**: send layer L's KV while computing layer L+1.

**Mechanics.** Prefill GPU writes KV in blocks (paged KV cache); a transfer engine moves blocks via NVLink, or
RDMA over InfiniBand/RoCE (GPUDirect RDMA lets the NIC read GPU memory without bouncing via host);
the decode side receives into its own paged cache and starts decoding. NCCL `send/recv` or dedicated transfer
libraries can do this; check your serving engine's documentation for what it supports.

**When it wins:** long prompts, strict TTFT *and* TPOT SLOs, enough traffic to keep both pools busy,
fast interconnect. **When it loses:** short prompts, low load (pools idle), slow network (transfer > saved
interference), prefix-cache-heavy workloads where most prefill is skipped anyway.

## Lesson 10 -- Choosing a layout

Procedure (write the numbers down):

1. **Fit.** `weights/(TP*PP)` + KV budget + activations < usable HBM per GPU.
   KV budget = `kv_bytes_per_token * max concurrent tokens / (TP up to #KV heads)`.
2. **Latency goal (TPOT).** Estimate decode step = weight-streaming/TP + comm (`160 * T_allreduce` for
   80 layers) + overheads. Increase TP only while the sum falls.
3. **Throughput goal.** After fixing TP/PP to fit and meet latency, replicate with DP.
4. **Topology.** TP and EP groups within an NVLink domain; PP and DP across nodes.
5. **MoE?** Add EP; check expert count divisible by EP; plan for imbalance.
6. **Mixed long prompts + strict decode SLO?** Evaluate disaggregation.
7. **Measure.** `nccl-tests`-style runs and a profiler (Nsight Systems) timeline show whether
   NCCL kernels overlap compute or sit exposed.

Common failure modes:

| Symptom | Likely cause |
|---|---|
| Adding GPUs makes decode slower | TP across PCIe/cross-socket or comm-bound latency (lesson 5) |
| Hang at startup | rank mismatch, mismatched collective order, firewall/NIC selection |
| One GPU much slower in MoE | hot expert / imbalance |
| Decode stutters during long prompts | prefill/decode interference -> chunked prefill or disaggregation |
| OOM at higher TP | per-GPU communication buffers/graphs, KV replication when TP > KV heads |

## Where to read next (titles only; look them up)

- NCCL User Guide and the `nccl-tests` repository (all-reduce benchmarks, busbw definition)
- CUDA C++ Programming Guide, sections on peer-to-peer memory access
- "Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism"
- "Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer"
- "DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving"
- "Splitwise: Efficient generative LLM inference using phase splitting"
- "Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving"
- "DeepSeek-V3 Technical Report" (large-scale MoE and expert-parallel deployment discussion)
- Serving-engine docs: vLLM, SGLang, TensorRT-LLM (parallelism and disaggregation options)

## Files

| File | Needs | Purpose |
|---|---|---|
| `code/p2p_bandwidth.cu` | >=2 GPUs | peer matrix + copy bandwidth |
| `code/nccl_allreduce.cu` | >=2 GPUs, NCCL | all-reduce correctness + busbw |
| `code/allreduce_cost.py` | Python | alpha-beta cost tables |
| `code/tp_mlp_sim.py` | numpy | TP exactness proof |
| `code/moe_router.py` | numpy | routing, all-to-all matrix, imbalance |
| `code/kv_transfer_cost.py` | Python | KV size and transfer times |

Then do `exercises.md`; keep `cheatsheet.md` open while you work.
