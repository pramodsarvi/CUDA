# Cheatsheet -- Multi-GPU and Distributed Inference

(Constants are assumptions; measure your own.)

**Sizes**
- weights bytes = params * bytes/param (bf16 = 2, fp8 = 1)
- KV bytes/token = 2 * layers * kv_heads * head_dim * bytes (70B GQA bf16 = 320 KiB)
- TP all-reduce message = tokens * hidden * bytes; 2 per layer

**Collectives:** all-reduce = reduce-scatter + all-gather; all-to-all = transpose; send/recv = p2p.

**Ring all-reduce:** T = 2(N-1)*alpha + 2(N-1)/N * S/B. Per-GPU bytes ~ 2S. busbw = algbw * 2(N-1)/N.
Small S -> latency-bound (decode). Large S -> bandwidth-bound (prefill).

**Parallelism**
| | comm | use for | place |
|---|---|---|---|
| TP | 2 all-reduce/layer | latency, fit | inside NVLink |
| PP | p2p per stage | fit, throughput | across nodes |
| DP | none | throughput | anywhere |
| EP | 2 all-to-all/MoE layer | MoE fit | NVLink |
world = TP * PP * DP.

**TP rules:** W1 columns, W2 rows (one all-reduce); attention heads split; TP > KV heads replicates KV.

**MoE:** router top-k -> dispatch all-to-all -> grouped GEMM -> combine all-to-all. Step time = busiest GPU.

**Disaggregation:** prefill (compute-bound, TTFT) vs decode (bandwidth-bound, TPOT). Overlap KV transfer layer by layer. GQA/fp8 KV shrink transfer.

**Tools:** `nvidia-smi topo -m` (X, NV#, PIX, PXB, PHB, NODE, SYS), nccl-tests, Nsight Systems.
**APIs:** cudaDeviceCanAccessPeer, cudaDeviceEnablePeerAccess, cudaMemcpyPeerAsync, ncclCommInitAll, ncclCommInitRank, ncclGetUniqueId, ncclAllReduce, ncclSend/ncclRecv, ncclGroupStart/End.

**Debug:** slower with more GPUs -> check topology & latency; hang -> mismatched collective order; MoE slow -> imbalance.
