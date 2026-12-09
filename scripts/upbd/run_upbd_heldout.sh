#!/bin/bash
# UPBD entity-disjoint held-out training for ONE seed.
#
# Usage:
#   UNL_UPBD_HELD_OUT_DIR=<split-dir> CUDA_VISIBLE_DEVICES=0 \
#     scripts/upbd/run_upbd_heldout.sh <seed>
#
# The held-out CSVs must be produced by scripts/upbd/build_heldout_splits.py:
# the first 20 rows are held-out, training starts at row 21 (--holdout 20).
# Every seed is a separate GPU stage and must be approved separately.
set -uo pipefail

if [ $# -ne 1 ]; then
  echo "usage: $0 <seed>" >&2
  exit 2
fi
SEED=$1
case "$SEED" in
  1001|2002|3003) ;;
  *) echo "REFUSE: seed must be 1001|2002|3003 (frozen protocol)" >&2; exit 2 ;;
esac

: "${UNL_UPBD_HELD_OUT_DIR:?must point to the built held-out split directory}"
: "${CUDA_VISIBLE_DEVICES:?must explicitly select one GPU}"
SPLIT_DIR=$UNL_UPBD_HELD_OUT_DIR
for name in forget10.csv forget10_retain.csv real_authors.csv world_facts.csv split_manifest.json; do
  if [ ! -s "$SPLIT_DIR/$name" ]; then
    echo "REFUSE: missing or empty $SPLIT_DIR/$name" >&2
    exit 3
  fi
done

cd /usr/local/workspace/tracks/lrm-unlearning/redact
export HF_HOME=/jizhicfs/chenyliao/cache/huggingface
export TRANSFORMERS_OFFLINE=1
PY=${PY:-python}
ROOT=${UNL_UPBD_RESULTS_ROOT:-/jizhicfs/chenyliao/lrm-unlearning/results}
MODEL=${UNL_UPBD_START_MODEL:-/jizhicfs/chenyliao/checkpoints/r2mu-forget10/checkpoint-last}
OUT="$ROOT/upbd_heldout_s${SEED}"
if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT")" ]; then
  echo "REFUSE: output directory is not empty: $OUT" >&2
  exit 4
fi
mkdir -p "$OUT"

echo "=== UPBD held-out seed=$SEED start $(date -Iseconds) ==="
T0=$(date +%s)
"$PY" -m scripts.upbd.train_upbd \
  --model "$MODEL" \
  --forget-csv "$SPLIT_DIR/forget10.csv" \
  --retain-csv "$SPLIT_DIR/forget10_retain.csv" \
  --authors-csv "$SPLIT_DIR/real_authors.csv" \
  --world-csv "$SPLIT_DIR/world_facts.csv" \
  --seed "$SEED" \
  --holdout 20 \
  --epochs 1 \
  --lr 2e-4 \
  --batch-size 1 \
  --grad-accum 4 \
  --max-len 1024 \
  --no-tf32 \
  --max-minutes 180 \
  --output-dir "$OUT/adapter_run" \
  --save-merged "$OUT/merged" 2>&1 | tee "$OUT/train.log"
RC=${PIPESTATUS[0]}
T1=$(date +%s)
echo "=== UPBD held-out seed=$SEED done rc=$RC elapsed_s=$((T1-T0)) $(date -Iseconds) ==="
exit "$RC"
