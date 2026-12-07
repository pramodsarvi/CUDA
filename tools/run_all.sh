#!/usr/bin/env bash
# Build and run every CUDA (.cu with main) and Python program in the repo.
# Usage: tools/run_all.sh [filter-substring]   -> writes results/results.tsv + logs
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
NVCC="${NVCC:-$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)}"
ARCH="${ARCH:-native}"
PY="${PY:-$ROOT/.venv/bin/python}"; [ -x "$PY" ] || PY=python3
CUTLASS="${CUTLASS_DIR:-$HOME/cutlass}"
TMO="${TMO:-120}"
OUT="$ROOT/results"; mkdir -p "$OUT/logs" "$OUT/bin"
TSV="$OUT/results.tsv"; echo -e "status\tkind\tfile\tseconds" > "$TSV"
LIBS="-lcublas -lcublasLt -lcurand -lcusparse -lcufft -lcusolver -lnppc -lnppial -lnppisu -lnppig -lnppicc -lnppidei -lnppif -lnppim -lnppist -lnppitc -lnpps -lnccl"
filter="${1:-}"
pass=0; fail=0
record(){ echo -e "$1\t$2\t$3\t$4" >> "$TSV"; [[ "$1" = PASS || "$1" = SKIP ]] && pass=$((pass+1)) || fail=$((fail+1)); printf '%-5s %-4s %s (%ss)\n' "$1" "$2" "$3" "$4"; }
mapfile -t CU < <(grep -lE '^\s*int\s+main\s*\(' $(find . -name '*.cu' -not -path './.venv/*' -not -path './NVIDIA-*' | sort) 2>/dev/null)
for f in "${CU[@]}"; do
  [[ -n "$filter" && "$f" != *"$filter"* ]] && continue
  id=$(echo "${f#./}" | tr '/' '_'); log="$OUT/logs/$id.log"; bin="$OUT/bin/${id%.cu}"
  t0=$(date +%s)
  if ! "$NVCC" -O2 -std=c++17 -arch=$ARCH -I"$(dirname "$f")" -I"$CUTLASS/include" -I"$CUTLASS/tools/util/include" \
        --expt-relaxed-constexpr -o "$bin" "$f" $LIBS > "$log" 2>&1; then
    record BUILD cu "$f" $(( $(date +%s)-t0 )); continue; fi
  ( cd "$(dirname "$f")" && timeout "$TMO" "$bin" ) >> "$log" 2>&1; rc=$?
  st=PASS; [ $rc -ne 0 ] && st=FAIL; grep -iE "\bFAIL(ED)?\b|mismatch|error" "$log" | grep -qvE "\b0 mismatch|no error|error *[=:] *0(\.0+)?([^.0-9]|$)" && ! grep -qE "PASS|EXACT MATCH|correct" "$log" && [ $rc -eq 0 ] && st=CHECK
  grep -q "^SKIP:" "$log" && st=SKIP
  record $st cu "$f" $(( $(date +%s)-t0 ))
done
for f in $(find . -name '*.py' -not -path './.venv/*' -not -path './tools/*' -not -path './NVIDIA-*' | sort); do
  [[ -n "$filter" && "$f" != *"$filter"* ]] && continue
  id=$(echo "${f#./}" | tr '/' '_'); log="$OUT/logs/$id.log"; t0=$(date +%s)
  # per-file directives in the first lines:  # RUN_SKIP: why | # RUN_ARGS: args | # RUN_SH: shell command ($PY, $BIN set)
  skip=$(head -5 "$f" | sed -n 's/^# RUN_SKIP: *//p'); args=$(head -5 "$f" | sed -n 's/^# RUN_ARGS: *//p'); sh=$(head -5 "$f" | sed -n 's/^# RUN_SH: *//p')
  if [ -n "$skip" ]; then echo "SKIP: $skip" > "$log"; record SKIP py "$f" 0; continue; fi
  if [ -n "$sh" ]; then ( cd "$(dirname "$f")" && PY="$PY" BIN="$OUT/bin" timeout "$TMO" bash -c "$sh" ) > "$log" 2>&1; rc=$?
  else ( cd "$(dirname "$f")" && eval timeout "$TMO" '"$PY"' '"$(basename "$f")"' $args ) > "$log" 2>&1; rc=$?; fi
  st=PASS; [ $rc -ne 0 ] && st=FAIL; [ $rc -eq 124 ] && st=TIMEOUT
  record $st py "$f" $(( $(date +%s)-t0 ))
done
echo "== $pass passed, $fail not passing. Table: $TSV"
