#!/usr/bin/env bash
# Основная сетка LaneLoop. Последовательно, потому что один P40.
# Использование: bash run_grid.sh [TASK] [STEPS] [SEEDS...]
set -u
cd "$(dirname "$0")"
TASK=${1:-fk}
STEPS=${2:-3000}
shift 2 2>/dev/null || true
SEEDS=${*:-"0 1 2"}
VARIANTS=${VARIANTS:-"B0 B1 B2 B3 L1 L2 L3"}

if [ "$TASK" = "text8" ]; then BATCH=32; else BATCH=128; fi

for v in $VARIANTS; do
  for s in $SEEDS; do
    out="results/${TASK}_${v}_grid_s${s}.json"
    if [ -f "$out" ]; then echo "skip $out"; continue; fi
    echo "=== $TASK $v seed $s"
    OMP_NUM_THREADS=2 python -u train.py --task "$TASK" --variant "$v" \
      --seed "$s" --steps "$STEPS" --batch "$BATCH" \
      --report-every 250 --tag grid --diag > "results/grid_${TASK}_${v}_s${s}.log" 2>&1
  done
done
echo "=== grid done ==="
