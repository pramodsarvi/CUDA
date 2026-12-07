# Cheatsheet - CUTLASS and CuTe

- GEMM FLOPs = 2*M*N*K. Intensity (FP16) ~ 2MNK / (2(MK+KN+MN)). Small M => memory-bound.
- Hierarchy: CTA tile (smem) -> warp tile (regs) -> MMA instruction (e.g. 16x8x16). Mainloop over K with multi-stage pipeline.
- Registers/thread for C = warp_tile_M*warp_tile_N / 32 (FP32).
- Layout = Shape:Stride. offset = sum(coord_i * stride_i). Column-major (M,N):(1,M); row-major (M,N):(N,1).
- size = prod(shape); cosize = max offset + 1. Integer coords unroll colexicographically (leftmost fastest).
- `_4` / `Int<4>{}` = compile-time int. Prefer static shapes.
- Ops: coalesce, composition, complement, logical_divide. Practical: local_tile, local_partition, partition_fragment_*.
- Names: tAgA = thread partition of A in gmem; sA smem; rC registers. `_` keep mode; `X` ignore mode in Step.
- CuTe: Tensor = pointer + Layout. make_gmem_ptr / make_smem_ptr. copy(), gemm(), axpby(), clear().
- 2.x: device::Gemm<TA,LA,TB,LB,TC,LC,Acc,OpClass,Arch,TBShape,WarpShape,InstrShape,...>.
- 3.x: CollectiveBuilder (mainloop+epilogue) -> kernel::GemmUniversal -> device::GemmUniversalAdapter.
- Hopper: TMA, WGMMA, clusters/multicast, warp specialisation, persistent kernels; compile with sm_90a.
- Epilogue fusion: 2.x LinearCombination* ops; 3.x Epilogue Visitor Tree (Sm90EVT...). Fuse to avoid C round trip.
- Profiler: cmake -DCUTLASS_NVCC_ARCHS=<arch>; cutlass_profiler --operation=Gemm --m --n --k --A=f16:column ...
- Wave quantisation: efficiency = tiles/(waves*concurrent CTAs).
- Always: align to 16 B, accumulate in FP32, warm up, time with events, compare with cuBLAS.
- Verify every API name against your CUTLASS version; the 3.x/DSL APIs change between releases.
