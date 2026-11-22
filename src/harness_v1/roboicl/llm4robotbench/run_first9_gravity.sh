#!/usr/bin/env bash
set -euo pipefail
adapter_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
benchmark_root="${ROBOICL_BENCHMARK:-$adapter_dir/../../../..}"
output_root="${ROBOICL_ROOT:-$benchmark_root/../RoboICL}/results/llm4robotbench"
export ROBOICL_BATCH_GRAVITY=on
export ROBOICL_BATCH_TASKS='L1-01 L1-01_variant01 L1-02 L1-02_variant01 L1-03 L1-03_variant01 L1-04 L1-04_variant01 L1-05'
exec bash "$adapter_dir/run_all.sh" \
    "${1:-$output_root/gravity_on_first9_$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)}"
