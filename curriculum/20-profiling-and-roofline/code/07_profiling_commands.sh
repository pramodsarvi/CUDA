#!/usr/bin/env bash
# 07_profiling_commands.sh -- the Nsight Systems -> Nsight Compute -> sanitizer workflow.
# (reference commands, not executed by tools/run_all.sh. Flags below are ones I am confident exist; confirm with `nsys profile --help`,
#  `ncu --help`, `compute-sanitizer --help` for your installed version.)
#
# Usage: bash 07_profiling_commands.sh ./your_binary [args...]
set -euo pipefail
BIN=${1:?usage: $0 ./binary [args]}; shift || true

# ---- Step 0: correctness first. Slow-but-right beats fast-but-wrong. ----
compute-sanitizer --tool memcheck "$BIN" "$@"

# ---- Step 1: Nsight Systems = the timeline. WHERE is time going? ----
# Looks at: GPU idle gaps, launch overhead, memcpy vs kernel, stream overlap, CPU stalls.
nsys profile -o trace --force-overwrite=true --trace=cuda,nvtx,osrt "$BIN" "$@"
nsys stats trace.nsys-rep            # text summaries: kernel time table, memcpy table, API table

# ---- Step 2: Nsight Compute = the microscope. WHY is ONE kernel slow? ----
# First pass: default section set, only the kernels you care about (-k regex), few launches.
ncu -o kernel_report --force-overwrite -k regex:. --launch-count 3 "$BIN" "$@"
# Full metric set (slower; replays the kernel many times):
#   ncu --set full -o kernel_full -k regex:. --launch-count 1 "$BIN" "$@"
# Open the .ncu-rep in the Nsight Compute GUI (ncu-ui) or print a text report:
ncu --import kernel_report.ncu-rep --page details | head -100

# Reminder: ncu serializes kernels and (by default) locks clocks to base, so absolute times
# differ from your real run. Use it for ratios and bottleneck diagnosis, not for headline numbers.
