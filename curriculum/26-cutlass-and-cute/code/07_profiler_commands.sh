#!/usr/bin/env bash
# 07_profiler_commands.sh - how to build and drive the CUTLASS profiler. reference commands, not executed by tools/run_all.sh.
# Flag names are from memory: run  ./tools/profiler/cutlass_profiler --help  and trust that over this file.
# Run line by line, not as a script (paths are placeholders).
set -e
export CUTLASS=$HOME/cutlass            # your checkout of the NVIDIA CUTLASS repository
mkdir -p $CUTLASS/build && cd $CUTLASS/build

# 1. Configure for ONE architecture (compiling all kernels for all archs takes hours). 80 = A100, 90a = H100.
cmake .. -DCUTLASS_NVCC_ARCHS=80
# 2. Restrict which kernels get built with a name filter (wildcards allowed) to keep builds short:
#    cmake .. -DCUTLASS_NVCC_ARCHS=80 -DCUTLASS_LIBRARY_KERNELS=cutlass_tensorop_s16816gemm_f16_128x128_32x3_*
make cutlass_profiler -j8

# 3. Profile a GEMM: FP16 inputs, FP32 accumulate, sweeping all matching kernels.
./tools/profiler/cutlass_profiler --operation=Gemm \
    --m=4096 --n=4096 --k=4096 \
    --A=f16:column --B=f16:column --C=f16:column --accumulator-type=f32 \
    --warmup-iterations=10 --profiling-iterations=50 \
    --output=gemm_report.csv

# 4. Read the report: columns include Runtime (ms), GB/s, GFLOPs, and the kernel name (Operation); check the header of your CSV.
#    Kernel names encode the config, e.g.  ..._128x128_32x3_...  = tile 128x128, K-tile 32, 3 pipeline stages.
# 5. Compare to cuBLAS: the profiler can also verify results against a reference (see --verification-providers).
