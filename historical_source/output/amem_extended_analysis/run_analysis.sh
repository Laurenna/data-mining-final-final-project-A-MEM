#!/bin/sh
set -eu
TASK_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
exec python "$TASK_DIR/analyze_existing.py" --dataset "/Users/linwanqing/Desktop/data mining/final project/locomo10.json" --amem-dir "$TASK_DIR/../deepseek_setup/outputs/sampled20_seed20261110" --flash-results "$TASK_DIR/../amem_final_compact/final90/results" --pro-results "$TASK_DIR/../amem_pro/results" --output-dir "$TASK_DIR/results"
