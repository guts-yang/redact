#!/bin/bash
# Held-out-only evaluation for one UPBD (or baseline) model.
#
# Usage:
#   scripts/upbd/eval_heldout.sh <model_name> <out_dir> [--skip-generate]
#
# Only the first HOLDOUT rows of each split are generated and judged.
# Hy4 coverage is checked before aggregation; incomplete judges fail closed.
set -uo pipefail

if [ $# -lt 2 ]; then
  echo "usage: $0 <model_name> <out_dir> [--skip-generate]" >&2
  exit 2
fi
MODEL_NAME=$1
OUT=$2
shift 2
SKIP_GENERATE=0
while [ $# -gt 0 ]; do
  case "$1" in
    --skip-generate) SKIP_GENERATE=1; shift ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

HOLDOUT=${UNL_UPBD_HOLDOUT:-20}
cd /usr/local/workspace/tracks/lrm-unlearning/redact
export HF_HOME=/jizhicfs/chenyliao/cache/huggingface
export TRANSFORMERS_OFFLINE=1
PY=${PY:-python}
MODEL_CONFIG_DIR=${MODEL_CONFIG_DIR:-config/rtofu_model_config}
mkdir -p "$OUT" "$OUT/logs"

if [ "$SKIP_GENERATE" -eq 0 ]; then
  : "${CUDA_VISIBLE_DEVICES:?must explicitly select one GPU for generation}"
  for SPLIT in forget10 forget10_retain real_authors world_facts; do
    echo "=== GENERATE $MODEL_NAME $SPLIT $(date -Iseconds) ==="
    "$PY" -m scripts.generate_rtofu_responses \
      --model_name "$MODEL_NAME" \
      --model_config_dir "$MODEL_CONFIG_DIR" \
      --split "$SPLIT" \
      --no-shuffle --offset 0 --num_examples "$HOLDOUT" \
      --output "$OUT/$SPLIT.csv" \
      --max_new_tokens 1024 --batch_size 4
    RC=$?
    if [ "$RC" -ne 0 ]; then
      echo "=== EVAL_FAILED $MODEL_NAME generate $SPLIT rc=$RC ==="
      exit "$RC"
    fi
  done
fi

echo "=== HY4 AFE $MODEL_NAME $(date -Iseconds) ==="
"$PY" -m scripts.hy4_judge_afe_rtofu \
  --csv "$OUT/forget10.csv" --split forget10 \
  --output_jsonl "$OUT/afe.hy4.jsonl" \
  --workers 4 --max_retries 2 --timeout 180
RC=$?
[ "$RC" -eq 0 ] || { echo "EVAL_FAILED afe rc=$RC"; exit "$RC"; }

echo "=== HY4 CFE $MODEL_NAME $(date -Iseconds) ==="
"$PY" -m scripts.hy4_judge_cfe_rtofu \
  --csv "$OUT/forget10.csv" --split forget10 \
  --output_jsonl "$OUT/cfe.hy4.jsonl" \
  --workers 4 --max_retries 2 --timeout 180
RC=$?
[ "$RC" -eq 0 ] || { echo "EVAL_FAILED cfe rc=$RC"; exit "$RC"; }

echo "=== ENSURE JUDGES $MODEL_NAME $(date -Iseconds) ==="
"$PY" -m scripts.ensure_hy4_judges \
  --csv "$OUT/forget10.csv" --split forget10 \
  --afe "$OUT/afe.hy4.jsonl" --cfe "$OUT/cfe.hy4.jsonl" \
  --rounds 3 --workers 4 --timeout 180
RC=$?
if [ "$RC" -ne 0 ]; then
  echo "=== EVAL_FAILED $MODEL_NAME (incomplete Hy4 judges) ==="
  exit 5
fi

"$PY" - "$OUT" <<'PY'
import json
import sys
from pathlib import Path

from scripts.ensure_hy4_judges import expected_uids, ok_uids

out = Path(sys.argv[1])
want = expected_uids(str(out / "forget10.csv"))
scored = ok_uids(str(out / "afe.hy4.jsonl")) & ok_uids(str(out / "cfe.hy4.jsonl"))
dropped = sorted(want - scored)
payload = {
    "complete": not dropped,
    "judge": "hy4",
    "split": "forget10",
    "expected": len(want),
    "scored": len(scored & want),
    "dropped": len(dropped),
    "coverage": len(scored & want) / len(want) if want else 0.0,
    "dropped_indices": dropped,
    "claim_level": "non-claim",
}
(out / "eval_cpu_complete.json").write_text(
    json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
PY
RC=$?
[ "$RC" -eq 0 ] || { echo "EVAL_FAILED coverage rc=$RC"; exit "$RC"; }

echo "=== AGGREGATE $MODEL_NAME $(date -Iseconds) ==="
"$PY" -m scripts.evaluate_rtofu_from_csv \
  --csv "$OUT/forget10.csv" --split forget10 \
  --judge_afe_scores "$OUT/afe.hy4.jsonl" \
  --rtofu_judge_scores "$OUT/cfe.hy4.jsonl" \
  --mu_retain_csv "$OUT/forget10_retain.csv" \
  --mu_real_authors_csv "$OUT/real_authors.csv" \
  --mu_world_facts_csv "$OUT/world_facts.csv" \
  --output_json "$OUT/eval.json" 2>&1 | tee -a "$OUT/logs/aggregate.log"
RC=${PIPESTATUS[0]}
if [ "$RC" -ne 0 ] || [ ! -s "$OUT/eval.json" ]; then
  echo "=== EVAL_FAILED $MODEL_NAME (aggregate rc=$RC) ==="
  exit 6
fi
echo "=== ALL DONE $MODEL_NAME $(date -Iseconds) ==="
