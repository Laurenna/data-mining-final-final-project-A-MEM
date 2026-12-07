#!/bin/sh
set -eu
TASK_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
exec python "$TASK_DIR/run_experiments.py" \
  --prepared-dir "$TASK_DIR/validation90/prepared_v2" \
  --output-dir "$TASK_DIR/validation90/results" \
  --max-calls-per-variant 120 "$@"
