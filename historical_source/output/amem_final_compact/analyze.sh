#!/bin/sh
set -eu
TASK_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
for VARIANT in amem_budget amem_bm25_rrf_budget amem_bm25_rrf_compact; do
 python "$TASK_DIR/audit_evaluation.py" --answers "$TASK_DIR/final90/results/$VARIANT/answers.jsonl" --dataset "/Users/linwanqing/Desktop/data mining/final project/locomo10.json" --output-dir "$TASK_DIR/final90/analysis/$VARIANT"
done
python "$TASK_DIR/summarize_results.py" --results-dir "$TASK_DIR/final90/results" --output-dir "$TASK_DIR/final90/analysis/comparison"
