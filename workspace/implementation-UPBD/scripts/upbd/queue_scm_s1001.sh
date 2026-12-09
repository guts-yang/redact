#!/usr/bin/env bash
# s1001 single-method candidate reproduction: tmot | crown | stream.
# Fail-closed: GPU must be idle; required JSON inputs must exist; no auto-retry.
# Exactly one method per invocation so each GPU stage can be approved separately.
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

if [[ $# -lt 1 || $# -gt 2 ]]; then
  echo "usage: $0 {tmot|crown|stream} [--fresh]" >&2
  exit 2
fi
METHOD=$1
FRESH=0
if [[ $# -eq 2 ]]; then
  if [[ "$2" != "--fresh" ]]; then
    echo "REFUSE: unknown option '$2' (expected --fresh)" >&2
    exit 2
  fi
  FRESH=1
fi
case "$METHOD" in
  tmot|crown|stream) ;;
  *) echo "REFUSE: unknown method '$METHOD' (expected tmot|crown|stream)" >&2; exit 2 ;;
esac

mkdir -p "$LOG_DIR"
log() { printf '[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*" | tee -a "$LOG_DIR/queue.log"; }

REQUIRED=(
  "$ASSETS/entity_map.json"
  "$ASSETS/boundary_r2mu/boundary_s1001.json"
  "$INPUTS/manifest.json"
  "$INPUTS/reference_hidden.json"
)
case "$METHOD" in
  tmot) REQUIRED+=("$INPUTS/reference_hidden_smoke.json") ;;
  crown) REQUIRED+=("$INPUTS/requests_conflict.json") ;;
  stream) REQUIRED+=("$INPUTS/requests.json") ;;
esac
for path in "${REQUIRED[@]}"; do
  if [[ ! -s "$path" ]]; then
    log "REFUSE method=$METHOD: missing or empty input $path"
    exit 1
  fi
done

free_mb=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
if [[ -z "$free_mb" || "$free_mb" -lt "$MIN_FREE_MB" ]]; then
  log "REFUSE method=$METHOD: GPU0 free=${free_mb:-unknown} MiB < ${MIN_FREE_MB} MiB"
  exit 1
fi

export UPBD_IMPL_RESULTS="$RES/upbd_candidates"
export UPBD_IMPL_ENTITY_MAP_JSON="$ASSETS/entity_map.json"
export UPBD_IMPL_EVAL_PYTHON="$PY_RTOFU"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
unset UPBD_IMPL_REQUESTS_JSON UPBD_IMPL_REFERENCE_HIDDEN_JSON \
      UPBD_IMPL_REFERENCE_SMOKE_JSON UPBD_IMPL_ALLOW_CONCESSION

case "$METHOD" in
  tmot)
    export UPBD_IMPL_REFERENCE_HIDDEN_JSON="$INPUTS/reference_hidden.json"
    export UPBD_IMPL_REFERENCE_SMOKE_JSON="$INPUTS/reference_hidden_smoke.json"
    ;;
  crown)
    export UPBD_IMPL_REQUESTS_JSON="$INPUTS/requests_conflict.json"
    export UPBD_IMPL_ALLOW_CONCESSION=1
    ;;
  stream)
    export UPBD_IMPL_REQUESTS_JSON="$INPUTS/requests.json"
    ;;
esac

log "START method=$METHOD seed=1001 fresh=$FRESH gpu_free=${free_mb}MiB"
cd "$PKG" || exit 1
ARGS=(--methods "$METHOD" --seed 1001)
if [[ "$FRESH" -eq 0 ]]; then
  ARGS+=(--resume)
fi
CUDA_VISIBLE_DEVICES=0 "$PY" scripts/run_candidates.py \
  "${ARGS[@]}" 2>&1 | tee "$LOG_DIR/run_candidates_${METHOD}.log"
rc=${PIPESTATUS[0]}
log "FINISHED method=$METHOD rc=$rc"
exit "$rc"
