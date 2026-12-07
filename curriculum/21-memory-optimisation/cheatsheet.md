# Memory Optimisation Cheatsheet (Module 21)

Untested-code caveat applies; numbers marked ~ are typical/illustrative, verify on your GPU.

| Fact | Value |
|---|---|
| Warp | 32 threads |
| DRAM sector / cache line | 32 B / 128 B (4 sectors) |
| Coalesced warp float load | 128 B = 4 sectors = 100% efficient |
| Efficiency | useful bytes / (sectors x 32) |
| Shared-memory banks | 32, each 4 B; bank = word_index % 32 |
| n-way conflict | n serialised passes; same-word reads broadcast free |
| Padding fix | `tile[32][33]`; or swizzle `col ^ row` |
| Register file/SM | ~65,536 x 32-bit; max 255 regs/thread |
| blocks by regs | floor(65536 / (regs x threads)) |
| `__constant__` | 64 KB; fast only if warp reads one address |
| float4 | 16 B/thread; needs 16 B alignment, N % 4 |
| cp.async | sm_80+, global->shared, sizes 4/8/16 B; commit/wait_prior/__syncthreads |
| TMA | sm_90, one thread issues tile copy, mbarrier completion, hardware swizzle |
| Copy ceiling | ~80-92% of spec peak: measure it |
| Time floor | bytes_needed / copy_ceiling |
| Decode tokens/s bound | bandwidth / model bytes (batch 1) |

## Rules of thumb
1. threadIdx.x -> fastest-varying (contiguous) index.
2. SoA beats AoS for per-field warp access.
3. Vectorise loads for bandwidth kernels; tail-handle leftovers.
4. Tile through shared memory when data is reused or needs transposition; pad or swizzle.
5. Overlap load and compute (double buffering, cp.async, TMA) when both costs are comparable.
6. Check `-Xptxas -v` every time: registers, spills, smem.
7. Occupancy is a means, not a goal; bytes in flight is the goal.
8. Fuse kernels to delete memory round trips (the biggest win in inference).
9. Profile: ncu SOL -> memory workload -> stall reasons.

## Commands
- `nvcc -O3 -arch=sm_80 -Xptxas -v file.cu` - resource usage
- `cuobjdump -sass a.out | grep LDG` - check `.128` vector loads
- `ncu --set full -k name ./a.out` ; `nsys profile ./a.out`
- `nvidia-smi --query-gpu=compute_cap --format=csv`

## API names (confident; check docs for details)
`cudaMemcpyToSymbol`, `__ldg`, `__launch_bounds__`, `cudaFuncGetAttributes`, `cudaOccupancyMaxActiveBlocksPerMultiprocessor`, `__pipeline_memcpy_async`, `__pipeline_commit`, `__pipeline_wait_prior`, `__shfl_down_sync`, `cudaAccessPolicyWindow`, `cuTensorMapEncodeTiled`.
