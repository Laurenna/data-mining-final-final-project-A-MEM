#!/bin/sh
set -eu
TASK_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
exec python "$TASK_DIR/build_memories.py" --dataset "/Users/linwanqing/Desktop/data mining/final project/locomo10.json" "$@"
