#!/usr/bin/env bash
# One-time setup on a Linux box with an NVIDIA driver + CUDA toolkit installed.
set -e
# system: sudo apt-get install -y cuda-toolkit-13-0 libnccl2 libnccl-dev python3-dev  (toolkit must match `nvidia-smi` CUDA version)
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python numpy matplotlib pandas torch triton cupy-cuda13x "numba>=0.62" "numba-cuda>=0.20" nvidia-cutlass-dsl
uv pip install --python .venv/bin/python --extra-index-url=https://pypi.nvidia.com cudf-cu13   # RAPIDS cuDF (module 27)
[ -d "$HOME/cutlass" ] || git clone --depth 1 https://github.com/NVIDIA/cutlass "$HOME/cutlass"
