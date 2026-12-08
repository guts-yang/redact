#!/usr/bin/env bash
# s1001 candidate reproduction for STREAM / CROWN / TMOT.
# Fail-closed: GPU must be idle; required JSON inputs must exist; no auto-retry.
set -uo pipefail

ROOT=/usr/local/workspace/tracks/lrm-unlearning/redact
PKG=$ROOT/workspace/implementation-UPBD
PY=/jizhicfs/chenyliao/llm-unlearning/envs/open-unlearning/bin/python
PY_RTOFU=/jizhicfs/chenyliao/lrm-unlearning/envs/r-tofu-ga/bin/python
RES=/jizhicfs/chenyliao/lrm-unlearning/results
ASSETS=$RES/upbd_impl/_assets
INPUTS=$ASSETS/decisive_inputs_s1001
LOG_DIR=$ROOT/workspace/logs/queue_scm_s1001
MIN_FREE_MB=38000

mkdir -p "$LOG_DIR"
log() { printf '[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*" | tee -a "$LOG_DIR/queue.log"; }

free_mb=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
if [[ -z "$free_mb" || "$free_mb" -lt "$MIN_FREE_MB" ]]; then
  log "REFUSE: GPU0 free=${free_mb:-unknown} MiB < ${MIN_FREE_MB} MiB"
  exit 1
fi
for path in "$INPUTS/requests.json" "$INPUTS/reference_hidden.json" "$INPUTS/manifest.json" \
            "$ASSETS/entity_map.json" "$ASSETS/boundary_r2mu/boundary_s1001.json"; do
  if [[ ! -s "$path" ]]; then
    log "REFUSE: missing or empty input $path"
    exit 1
  fi
done

export UPBD_IMPL_RESULTS="$RES/upbd_candidates"
export UPBD_IMPL_ENTITY_MAP_JSON="$ASSETS/entity_map.json"
export UPBD_IMPL_REQUESTS_JSON="$INPUTS/requests.json"
export UPBD_IMPL_REFERENCE_HIDDEN_JSON="$INPUTS/reference_hidden.json"
export UPBD_IMPL_EVAL_PYTHON="$PY_RTOFU"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false

log "START run_candidates methods=stream,crown,tmot seed=1001 gpu_free=${free_mb}MiB"
cd "$PKG" || exit 1
CUDA_VISIBLE_DEVICES=0 "$PY" scripts/run_candidates.py \
  --methods stream,crown,tmot --seed 1001 --resume 2>&1 | tee "$LOG_DIR/run_candidates.log"
rc=${PIPESTATUS[0]}
log "FINISHED rc=$rc"
exit "$rc"
