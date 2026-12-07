#!/bin/bash
set -eu
SCRIPT_DIR="$(cd -- "$(dirname -- "$0")" && pwd)"
PROJECT_DIR="/Users/linwanqing/Desktop/data mining/final project"
AMEM_DIR="/Users/linwanqing/.codex/.chatgpt-projects/g-p-6acd99e926cc8191a4c7eced3025d18d/output/deepseek_setup/outputs/sampled20_seed20261110"
"$PROJECT_DIR/.venv/bin/python" "$SCRIPT_DIR/diagnose_full_history.py" \
  --dataset "$PROJECT_DIR/locomo10.json" \
  --amem-dir "$AMEM_DIR" \
  --output-dir "$PROJECT_DIR/results/full_history_sampled200" \
  "$@"
