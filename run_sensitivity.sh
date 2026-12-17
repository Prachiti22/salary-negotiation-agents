#!/bin/bash
# Sensitivity runs (proposal Step 5): same first 25 scenarios with 4 and with 12 offers.
# Restarts automatically if a run stops early. Usage: ./run_sensitivity.sh
cd "$(dirname "$0")"
source .venv/bin/activate
N=25
TARGET=$((N * 4))
for ROUNDS in 4 12; do
  OUT="results_rounds${ROUNDS}"
  for attempt in $(seq 1 30); do
    DONE=$( [ -f "$OUT/runs.csv" ] && echo $(( $(wc -l < "$OUT/runs.csv") - 1 )) || echo 0 )
    [ "$DONE" -ge "$TARGET" ] && break
    echo "=== $(date): $OUT attempt $attempt, $DONE/$TARGET done ==="
    python -u -m scripts.run_experiments --n $N --rounds $ROUNDS --out "$OUT"
    sleep 20
  done
done
python -m scripts.sensitivity
echo "FINISHED at $(date)"
