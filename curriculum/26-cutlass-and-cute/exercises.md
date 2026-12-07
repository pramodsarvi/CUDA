# Exercises - Module 26 (CUTLASS and CuTe)

Code is untested in this environment; if something does not compile, consult your CUTLASS version's examples
and treat that as part of the exercise.

## Warm-up

**E1. Hand-evaluate layouts.** For `(4,6):(1,4)`, `(4,6):(6,1)`, `(4,6):(1,5)` compute offsets of (3,5) and
(0,2) and the cosize. *Expected:* col-major 23 and 8, cosize 24; row-major 23 and 2, cosize 24; padded 28 and 10, cosize 29.
Verify with `python3 code/01_layout_sim.py` modifications. *Hint:* offset = r*s0 + c*s1.

**E2. Tile hierarchy arithmetic.** CTA tile 128x256x32 FP16, warp tile 64x64x32. (a) warps per CTA? (b) FP32
accumulator registers per thread for C? (c) smem per stage for A and B? (d) smem for 4 stages?
*Expected:* (a) 2*4=8; (b) 64*64/32=128; (c) (128*32+32*256)*2 B = 24 KiB; (d) 96 KiB. *Hint:* K-tile is 32.

**E3. Extend the simulator.** Add `logical_divide_1d(layout, tile_size)` to `01_layout_sim.py` for a 1-D
contiguous layout `n:1` returning `(tile, n/tile):(1, tile)`. *Expected:* `12:1` by 4 -> `(4,3):(1,4)`.

## Core

**E4. CuTe host layouts.** Build and run `02_cute_layouts.cu`. Add a layout for a 8x8 tile with row-major 4x4
sub-blocks stored contiguously (hierarchical). Print it with `print_layout`. *Expected:* offsets within each
4x4 block are consecutive 0..15. *Hint:* shape `((4,2),(4,2))`; work out strides block-by-block, with the in-block row stride 4, col stride 1.

**E5. Benchmark CuTe sgemm.** Add `cudaEvent` timing to `03_cute_sgemm.cu`, report GFLOP/s for M=N=2048, K=2048
(note K must be a multiple of 8). Compare with `cublasSgemm` on same data. *Expected:* cuBLAS faster, often by
a factor of a few at FP32 SIMT; report your ratio honestly. *Hint:* cuBLAS is column-major, matching our layouts for C = A * B^T via op flags.

**E6. Tune the tile.** Change tile to 64x64x8 (and a 8x8 thread grid... adjust `tA`, `tB`, `tC`). Predict, then measure
whether it gets faster or slower. *Expected:* depends on GPU; write a one-paragraph explanation using reuse and occupancy.

**E7. 2.x tensor-core GEMM.** Build `04_cutlass2x_gemm.cu`. Time GemmSimt (FP32) vs GemmTC on 4096^3. *Expected:*
tensor-core version several times faster (qualitative). Then change WarpShape to 32x32x32 and explain the change
in registers/thread and in speed.

## Stretch

**E8. Profiler sweep.** Build the profiler for your arch, sweep M=N=K in {1024, 2048, 4096, 8192}, record the best kernel name
and GFLOP/s for each, plot efficiency vs. size. Explain with wave quantisation (Lesson 11). Also try M=8, N=K=4096.

**E9. 3.x / fusion.** On Hopper (or read-only otherwise): take `05_cutlass3x_gemm_sm90.cu` and add a fused bias+ReLU epilogue
using the pre-built fusion operations in the epilogue builder (find the example named like "epilogue visitor tree"
in `examples/`). *Expected:* output equals `relu(AB + bias)`; fused kernel faster than GEMM followed by a separate elementwise kernel for small K.

**E10. DSL port.** Implement a tiled copy or transpose in the CuTe DSL (`06_...py`) using local_tile; compare with example 014.

## Self-check quiz

1. What does `(4,6):(6,1)` mean, and is it row- or column-major?
2. Define size vs cosize.
3. Name the three tile levels in CUTLASS 2.x.
4. What is a fragment?
5. Why fuse the epilogue?
6. What does `local_partition` do?
7. Three Hopper features CUTLASS 3.x exploits.
8. Why is decode (M small) GEMM memory-bound?
9. What is wave quantisation?
10. When should you prefer cuBLAS over CUTLASS?

### Answers

1. Shape 4x6, strides (6,1): offset = 6*r + c, row-major.
2. size = number of logical elements (product of shape); cosize = (max offset + 1), the memory span.
3. Threadblock tile, warp tile, instruction (MMA) tile.
4. The slice of an MMA operand/accumulator held in one thread's registers.
5. Avoids writing and rereading C from global memory for bias/activation/scale.
6. Gives each thread its slice of a tensor according to a thread layout.
7. Any three of: TMA, WGMMA, clusters/multicast, warp specialisation, persistent kernels, FP8.
8. Few FLOPs per weight byte loaded, so time ~ weight bytes / memory bandwidth.
9. Tiles not a multiple of concurrent CTA capacity leave the last wave partly idle.
10. When standard GEMM suffices; it is already tuned and needs no maintenance.
