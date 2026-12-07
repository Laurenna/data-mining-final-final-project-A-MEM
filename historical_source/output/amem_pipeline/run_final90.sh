#!/bin/sh
set -eu
TASK_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
exec python "$TASK_DIR/run_pipeline.py" \
  --dataset "/Users/linwanqing/Desktop/data mining/final project/locomo10.json" \
  --amem-dir "$TASK_DIR/../deepseek_setup/outputs/sampled20_seed20261110" "$@"
