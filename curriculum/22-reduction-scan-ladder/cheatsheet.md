# Cheatsheet -- Reduction / Scan / Softmax ladder

(Untested-code module; numbers below are formulas, not measurements.)

**Floor time** = bytes / peak_BW. 2^24 floats = 67,108,864 B -> 74.6 us @ 900 GB/s.
Reduce AI = 0.25 FLOP/B -> memory-bound.

| Rung | Change | Fixes |
|---|---|---|
| v0 | interleaved, `tid%(2s)` | baseline: divergence + modulo |
| v1 | strided idx `2*s*tid` | divergence; adds bank conflicts (2..32-way for full warps; <=8-way in a 256-thread block) |
| v2 | sequential addr, stride halves | conflicts; whole warps retire |
| v3 | 2 loads/thread, add on load | idle first level; more loads in flight |
| v4 | shuffle for last 32 | last 5 syncs + smem |
| v5 | grid-stride, fixed grid | tree cost amortised (Brent) |
| v6 | float4 loads + shuffle block reduce | fewer load instr, 1 sync |
| v7 | atomicAdd partials | 2nd launch; costs determinism |

**Warp-steps (256 thr):** v0 = 47, v2 = 12.
**Shuffles:** `__shfl_down_sync(0xffffffff,v,o)` lane i <- lane i+o; `__shfl_up_sync` i <- i-o; `__shfl_xor_sync` butterfly (all lanes get result). Mask = participating lanes; all must execute.
**Banks:** 32 banks x 4 B; word w -> bank w%32; same-word reads broadcast; different words same bank serialise.
**Scan:** inclusive includes self; Hillis-Steele O(n log n), Blelloch O(n). Multi-block: 3 phases (~4N traffic) vs decoupled look-back (~2N, what CUB does).
**Softmax:** safe = subtract max. Online: `m'=max(m,x); d'=d*e^(m-m')+e^(x-m')`; merge `d=d1*e^(m1-m)+d2*e^(m2-m)`. Traffic 3-pass 4C, online 3C, register-cached 2C. Online recurrence = heart of FlashAttention.
**CUB:** `WarpReduce`, `BlockReduce<T,N>` (result in thread 0), `BlockScan`, `DeviceReduce::Sum/Max`, `DeviceScan::InclusiveSum`, `DeviceSegmentedReduce::Sum`. Device calls: query temp bytes (nullptr) then run.
**Measure:** warm up, many reps, verify vs double CPU, report GB/s, input > L2, compare to copy ceiling, profile.
**Rule:** custom kernel only when fused or custom op; else CUB / Triton.
