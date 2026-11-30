#!/usr/bin/env bash
# Two-lane driver: keeps the GPU busy while the other lane waits on Hy4 judges.
#
#   nohup bash scripts/run_lanes.sh >/dev/null 2>&1 &
#
# Each lane is a separate process with its own ledger/metrics/stress tag; the
# merge step folds them and recomputes G1–G5 before the next phase is allowed.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export UPBD_IMPL_HY4_WORKERS="${UPBD_IMPL_HY4_WORKERS:-6}"
export UPBD_IMPL_HY4_TIMEOUT="${UPBD_IMPL_HY4_TIMEOUT:-240}"
RESULTS="${UPBD_IMPL_RESULTS:-/jizhicfs/chenyliao/lrm-unlearning/results/upbd_impl}"
export UPBD_IMPL_RESULTS="$RESULTS"
export UPBD_IMPL_ENTITY_MAP_JSON="$RESULTS/_assets/entity_map.json"

LOG_DIR="$RESULTS/experiments/logs"
mkdir -p "$LOG_DIR"
STAMP="$(date +%Y%m%d_%H%M%S)"
LOG="$LOG_DIR/lanes_${STAMP}.log"
ln -sf "$LOG" "$LOG_DIR/lanes_latest.log"
exec > >(tee -a "$LOG") 2>&1

echo "[lanes] start $(date -Is) gpu=$CUDA_VISIBLE_DEVICES results=$RESULTS"

lane() {
  local phase="$1" tag="$2" arms="$3"
  python scripts/run_experiments.py --only "$phase" --arms "$arms" \
    --state-tag "$tag" --resume --restart-incomplete --no-gates
}

run_parallel() {
  local phase="$1" arms_a="$2" arms_b="$3"
  echo "[lanes] $phase A=$arms_a"
  lane "$phase" laneA "$arms_a" &
  local pa=$!
  echo "[lanes] $phase B=$arms_b"
  lane "$phase" laneB "$arms_b" &
  local pb=$!
  wait "$pa"; local sa=$?
  wait "$pb"; local sb=$?
  echo "[lanes] $phase exits A=$sa B=$sb"
  python scripts/merge_lanes.py || echo "[lanes] merge failed"
  return $(( sa != 0 || sb != 0 ))
}

g2_passed() {
  python - "$RESULTS" <<'PY'
import json, sys
from pathlib import Path
path = Path(sys.argv[1]) / "experiments" / "gates.json"
data = json.loads(path.read_text()) if path.is_file() else {}
sys.exit(0 if (data.get("gates", {}).get("T1", {}) or {}).get("passed") else 1)
PY
}

# T0 is resumable and idempotent.
python scripts/run_experiments.py --only T0 --resume || { echo "[lanes] T0 failed"; exit 3; }
python scripts/merge_lanes.py

# T1: 4 remaining arms split 2 + 2.
run_parallel T1 "tcr_c2_target_start:1001,tcr_full:1001" "tcr_full:2002,tcr_full:3003"   || { echo "[lanes] T1 lane failed"; exit 1; }

if g2_passed; then
  echo "[lanes] G2 PASS -> T2/T3"
  run_parallel T2 \
    "tcr_ablate_behavior:1001,tcr_ablate_representation:1001,tcr_ablate_parameter:1001" \
    "tcr_ablate_all:1001,tcr_random_basis:1001" \
    || echo "[lanes] T2 lane failed (continuing)"
  run_parallel T3 "tcr_transfer_r2mu_to_ga3:1001" "tcr_transfer_ga3_to_r2mu:1001" \
    || echo "[lanes] T3 lane failed (continuing)"
else
  echo "[lanes] G2 FAIL -> skip T2/T3, record negative"
fi

# T4 stress: 3 + 3, GPU-bound but independent per arm.
run_parallel T4 \
  "tcr_full_s1001,upbd_base_s1001,tcr_ablate_behavior_s1001" \
  "tcr_ablate_representation_s1001,tcr_ablate_parameter_s1001,tcr_random_basis_s1001" \
  || echo "[lanes] T4 lane failed (continuing)"

python scripts/merge_lanes.py
python scripts/summarize_runs.py || echo "[lanes] summarize failed"
echo "[lanes] end $(date -Is)"
