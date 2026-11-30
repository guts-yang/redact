#!/usr/bin/env bash
# Background driver for the whole TCR matrix (T0–T4), resumable.
#
#   nohup bash scripts/run_pipeline.sh >/dev/null 2>&1 &
#
# Every phase is serial on one GPU; the runner skips completed runs from the
# ledger and writes metrics/gates after each phase. Monitor with:
#
#   python scripts/progress.py
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export UPBD_IMPL_HY4_WORKERS="${UPBD_IMPL_HY4_WORKERS:-8}"
export UPBD_IMPL_HY4_TIMEOUT="${UPBD_IMPL_HY4_TIMEOUT:-240}"

RESULTS="${UPBD_IMPL_RESULTS:-/jizhicfs/chenyliao/lrm-unlearning/results/upbd_impl}"
export UPBD_IMPL_RESULTS="$RESULTS"
export UPBD_IMPL_ENTITY_MAP_JSON="$RESULTS/_assets/entity_map.json"

LOG_DIR="$RESULTS/experiments/logs"
mkdir -p "$LOG_DIR"
STAMP="$(date +%Y%m%d_%H%M%S)"
LOG="$LOG_DIR/pipeline_${STAMP}.log"
ln -sf "$LOG" "$LOG_DIR/pipeline_latest.log"

exec > >(tee -a "$LOG") 2>&1

echo "[pipeline] start $(date -Is)"
echo "[pipeline] log=$LOG results=$RESULTS gpu=$CUDA_VISIBLE_DEVICES"

status=0
python scripts/run_experiments.py --only all --resume --restart-incomplete || status=$?
echo "[pipeline] run_experiments exit=$status"

python scripts/summarize_runs.py || echo "[pipeline] summarize failed"
echo "[pipeline] end $(date -Is) status=$status"
exit "$status"
