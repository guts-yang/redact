#!/usr/bin/env bash
# s1001 staged queue chain: wait for TMOT to finish AND GPU0 to be idle,
# then run CROWN followed by STREAM through the existing single-method queue.
#
# This auto-chaining overrides the per-stage confirmation rule in
# docs/SCM_S1001_MECHANISM_PREREG.md by explicit user authorization on
# 2026-12-08/09. Scientific criteria, non-claim status and the BLOCKED gate
# are unchanged. Fail-stop: any non-zero stage aborts the chain, no retry.
set -uo pipefail

ROOT=/usr/local/workspace/tracks/lrm-unlearning/redact
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
QUEUE_SH="$HERE/queue_scm_s1001.sh"
LOG_DIR=$ROOT/workspace/logs/queue_scm_s1001
QUEUE_LOG=$LOG_DIR/queue.log
CHAIN_LOG=$LOG_DIR/queue_chain.log
STATE=$LOG_DIR/chain_state.json
MIN_FREE_MB=38000
POLL_SEC=${CHAIN_POLL_SEC:-60}
DRY_RUN=${CHAIN_DRY_RUN:-0}

mkdir -p "$LOG_DIR"

log() {
  printf '[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*" | tee -a "$CHAIN_LOG" "$QUEUE_LOG"
}

write_state() {
  local phase=$1 status=$2 tmot_rc=$3 stage_rc=$4
  python3 - "$STATE" "$phase" "$status" "$tmot_rc" "$stage_rc" "$DRY_RUN" <<'PY'
import json, sys
from datetime import datetime

path, phase, status, tmot_rc, stage_rc, dry = sys.argv[1:7]

def maybe_int(x):
    return None if x in ("", "null") else int(x)

data = {
    "chain": "scm_s1001_tmot_crown_stream",
    "phase": phase,
    "status": status,
    "tmot_rc": maybe_int(tmot_rc),
    "stage_rc": maybe_int(stage_rc),
    "dry_run": dry == "1",
    "min_free_mb": 38000,
    "poll_sec": 60,
    "updated": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
}
with open(path, "w", encoding="utf-8") as fh:
    json.dump(data, fh, indent=2, ensure_ascii=False)
PY
}

tmot_running() {
  # Exact full-command-line match: wrapper shells that merely embed the script
  # text in an eval string must not keep the chain waiting forever.
  local p
  p=$( { pgrep -f -x 'bash scripts/upbd/queue_scm_s1001.sh tmot' || true
         pgrep -f -x "bash $QUEUE_SH tmot" || true; } 2>/dev/null | sort -u)
  [ -n "$p" ]
}

gpu_free_mb() {
  nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null \
    | head -1 | tr -d '[:space:]'
}

wait_tmot() {
  local line rc
  while true; do
    line=$(grep -E 'FINISHED method=tmot rc=[0-9]+' "$QUEUE_LOG" 2>/dev/null | tail -1 || true)
    if [ -n "$line" ]; then
      rc=$(printf '%s\n' "$line" | sed -n 's/.*FINISHED method=tmot rc=\([0-9][0-9]*\).*/\1/p')
      printf '%s' "$rc"
      return 0
    fi
    log "wait: no FINISHED marker for tmot yet"
    sleep "$POLL_SEC"
  done
}

wait_gpu_idle() {
  local stable=0 free
  while true; do
    if tmot_running; then
      stable=0
      log "wait: tmot process still alive"
      sleep "$POLL_SEC"
      continue
    fi
    free=$(gpu_free_mb)
    if [ -z "$free" ]; then
      stable=0
      log "wait: nvidia-smi unavailable"
      sleep "$POLL_SEC"
      continue
    fi
    if [ "$free" -ge "$MIN_FREE_MB" ]; then
      stable=$((stable + 1))
      log "wait: gpu0 free=${free}MiB (>=${MIN_FREE_MB}, ${stable}/2 consecutive)"
      if [ "$stable" -ge 2 ]; then
        return 0
      fi
    else
      stable=0
      log "wait: gpu0 free=${free}MiB < ${MIN_FREE_MB}MiB; reset"
    fi
    sleep "$POLL_SEC"
  done
}

on_signal() {
  log "[CHAIN SIGNAL] interrupted; state kept for inspection"
  write_state interrupted stopped null null
  exit 130
}
trap on_signal SIGTERM SIGINT

main() {
  local rc
  log "CHAIN START dry_run=$DRY_RUN poll=${POLL_SEC}s min_free=${MIN_FREE_MB}MiB"
  write_state initial running null null

  rc=$(wait_tmot)
  write_state tmot_done running "$rc" null
  if [ "$rc" -ne 0 ]; then
    write_state tmot_failed aborted "$rc" null
    log "[CHAIN ABORT] tmot rc=$rc; not launching crown/stream"
    return "$rc"
  fi
  log "[CHAIN] tmot finished rc=0"

  write_state wait_gpu running 0 null
  wait_gpu_idle
  log "[CHAIN] gpu0 idle gate satisfied"

  if [ "$DRY_RUN" = "1" ]; then
    write_state dry_run dry_run_done 0 null
    log "[CHAIN DRY-RUN] would launch: bash $QUEUE_SH crown ; then bash $QUEUE_SH stream"
    return 0
  fi

  write_state crown running 0 null
  log "[CHAIN] launch crown"
  bash "$QUEUE_SH" crown </dev/null
  rc=$?
  write_state crown_done running 0 "$rc"
  if [ "$rc" -ne 0 ]; then
    write_state crown_failed failed 0 "$rc"
    log "[CHAIN FAIL] crown rc=$rc; not launching stream"
    return "$rc"
  fi
  log "[CHAIN] crown finished rc=0"

  write_state stream running 0 null
  log "[CHAIN] launch stream"
  bash "$QUEUE_SH" stream </dev/null
  rc=$?
  write_state stream_done running 0 "$rc"
  if [ "$rc" -ne 0 ]; then
    write_state stream_failed failed 0 "$rc"
    log "[CHAIN FAIL] stream rc=$rc"
    return "$rc"
  fi

  write_state done completed 0 0
  log "[CHAIN DONE] crown and stream rc=0; non-claim, gate BLOCKED / dry_run=FAILED"
  return 0
}

main "$@"
