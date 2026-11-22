#!/usr/bin/env bash
# Isolate only the planner child; Isaac keeps its physical GPU indices.
set -euo pipefail
: "${ROBOICL_PLANNER_GPU:?Planner physical GPU is required}"
: "${ROBOICL_PLANNER_PYTHON_REAL:?Planner interpreter is required}"
planner_uuid="$(nvidia-smi -i "$ROBOICL_PLANNER_GPU" --query-gpu=uuid --format=csv,noheader)"
[[ "$planner_uuid" == GPU-* && "$planner_uuid" != *$'\n'* ]] || { echo 'Invalid planner GPU UUID' >&2; exit 2; }
export CUDA_VISIBLE_DEVICES="$planner_uuid"
exec "$ROBOICL_PLANNER_PYTHON_REAL" "$@"
