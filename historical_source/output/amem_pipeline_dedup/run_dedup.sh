#!/bin/sh
set -eu
TASK_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
exec python "$TASK_DIR/run_experiments.py" \
  --prepared-dir "$TASK_DIR/prepared" \
  --output-dir "$TASK_DIR/results" \
  --max-calls-per-variant 250 "$@"
