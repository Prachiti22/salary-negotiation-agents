#!/bin/bash
# Runs the main experiment and restarts it automatically if it stops early.
# Usage: ./run_overnight.sh        (wrap in `caffeinate -dims` on a Mac to stay awake)
cd "$(dirname "$0")"
source .venv/bin/activate
N=100
TARGET=$((N * 4))
for attempt in $(seq 1 30); do
  DONE=$( [ -f results/runs.csv ] && echo $(( $(wc -l < results/runs.csv) - 1 )) || echo 0 )
  if [ "$DONE" -ge "$TARGET" ]; then
    echo "All $TARGET negotiations done. Running the analysis..."
    python -m scripts.analyze
    echo "FINISHED at $(date)"
    exit 0
  fi
  echo "=== $(date): attempt $attempt, $DONE/$TARGET done ==="
  python -u -m scripts.run_experiments --n $N
  sleep 20      # give Ollama a moment if it crashed
done
echo "Stopped after 30 attempts; check the log."
