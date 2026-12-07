#!/bin/sh
set -eu
TASK_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
for VARIANT in hybrid_budget hybrid_dedup_refill_budget; do
  python "$TASK_DIR/audit_evaluation.py" \
    --answers "$TASK_DIR/results/$VARIANT/answers.jsonl" \
    --dataset "/Users/linwanqing/Desktop/data mining/final project/locomo10.json" \
    --output-dir "$TASK_DIR/analysis/$VARIANT"
done
python "$TASK_DIR/summarize_ablation.py" --results-dir "$TASK_DIR/results" --output-dir "$TASK_DIR/analysis/comparison"
