#!/usr/bin/env bash
# Queue the remaining LRM/unlearning GPU work on GPU0.
#
# What it does:
#   1. verifies the existing UPBD full-split results for seeds 1001/2002; reuses
#      them when valid, otherwise retrains and re-evaluates that seed.
#   2. runs the RCBF V0 equivalence gate and writes a minimal evidence summary.
#   3. trains/evaluates the missing s3003 mild control (upbd_base, lr 5e-5).
#
# Usage:
#   bash scripts/upbd/queue_lrm_after_gpu0.sh --dry-run
#   nohup bash scripts/upbd/queue_lrm_after_gpu0.sh &
#
# All outputs are diagnostic_only / non-claim. Existing valid run directories
# are never overwritten.
set -uo pipefail

ROOT=/usr/local/workspace/tracks/lrm-unlearning/redact
PY=/jizhicfs/chenyliao/llm-unlearning/envs/open-unlearning/bin/python
# r-tofu-ga carries nvidia-cublas-cu12 12.4.5.8; open-unlearning's 12.1.3.1
# triggers the known H20 bf16 libcublasLt SIGFPE during GPU generation.
PY_RTOFU=/jizhicfs/chenyliao/lrm-unlearning/envs/r-tofu-ga/bin/python
RES=/jizhicfs/chenyliao/lrm-unlearning/results
ASSETS=$RES/upbd_impl/_assets
LOG_DIR=$ROOT/workspace/logs/queue_lrm_after_gpu0
LOCK=/tmp/queue_lrm_after_gpu0.lock

DRY_RUN=0
NO_WAIT=0
POLL_INTERVAL=${POLL_INTERVAL:-20}
MAX_WAIT_SEC=${MAX_WAIT_SEC:-21600}
DEBOUNCE=3

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    --no-wait) NO_WAIT=1; shift ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

mkdir -p "$LOG_DIR"
exec 9>"$LOCK"
if ! flock -n 9; then
  echo "FATAL: another queue_lrm_after_gpu0 runner holds $LOCK" >&2
  exit 4
fi

log() { printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "$LOG_DIR/queue.log"; }
record() {
  printf '%s\t%s\t%s\t%s\n' "$1" "$2" "$3" "$4" >> "$LOG_DIR/status.tsv"
}

gpu0_used() {
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits \
    | awk -F, '$1+0==0 {gsub(/ /,"",$2); print $2}'
}

gpu0_apps() {
  nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits \
    | awk 'NF {n++} END {print n+0}'
}

wait_gpu0() {
  local ok=0 start=$SECONDS used apps
  while true; do
    used=$(gpu0_used); used=${used:-0}
    apps=$(gpu0_apps); apps=${apps:-0}
    if (( used < 3000 && apps == 0 )); then
      ok=$((ok + 1))
      log "GPU0 idle poll ${ok}/${DEBOUNCE} (used=${used}MiB apps=${apps})"
    else
      ok=0
      log "GPU0 busy (used=${used}MiB apps=${apps}); waiting ${POLL_INTERVAL}s"
    fi
    if (( ok >= DEBOUNCE )); then
      log "GPU0 free for ${DEBOUNCE} consecutive polls; queue released"
      return 0
    fi
    if (( SECONDS - start >= MAX_WAIT_SEC )); then
      log "QUEUE_TIMEOUT: GPU0 did not free within ${MAX_WAIT_SEC}s"
      return 3
    fi
    sleep "$POLL_INTERVAL"
  done
}

monitor_gpu() {
  while true; do
    { date '+%F %T'; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader; echo '---'; } \
      >> "$LOG_DIR/gpu_monitor.log" 2>/dev/null
    sleep 60
  done
}

run_step() {
  local tag=$1; shift
  local t0=$SECONDS rc=0 logf="$LOG_DIR/task_${tag}.log"
  log "START $tag"
  "$@" >> "$logf" 2>&1
  rc=$?
  local elapsed=$((SECONDS - t0))
  log "END $tag rc=$rc elapsed=${elapsed}s log=$logf"
  record "$tag" "$rc" "$elapsed" "$logf"
  return "$rc"
}

full_eval_valid() {
  local seed=$1
  local p="$RES/upbd_full_s${seed}/eval/eval.json"
  [[ -s "$p" ]] || return 1
  "$PY" - "$p" <<'PY' >/dev/null 2>&1
import json, math, sys
d = json.load(open(sys.argv[1]))
for k in ("rtofu_forget10_AFE_judge", "CFE_judge", "MU",
          "rtofu_forget10_judge_afe_leak_rate", "rtofu_retain_rougeL_recall"):
    v = d.get(k)
    assert isinstance(v, (int, float)) and math.isfinite(v), k
assert d["MU"] > 0, "MU"
PY
}

train_eval_upbd() {
  local seed=$1
  local out="$RES/upbd_full_s${seed}"
  local eval_dir="$out/eval"
  mkdir -p "$out" "$eval_dir/logs"

  if full_eval_valid "$seed"; then
    log "SKIP upbd_full_s${seed}: valid eval.json already exists at $eval_dir/eval.json"
    record "upbd_full_s${seed}" SKIP 0 "$eval_dir/eval.json"
    return 0
  fi

  log "TRAIN upbd_full_s${seed} on GPU0"
  if ! run_step "train_upbd_s${seed}" env CUDA_VISIBLE_DEVICES=0 HF_HOME=/jizhicfs/chenyliao/cache/huggingface \
      TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false \
      "$PY" -m scripts.upbd.train_upbd \
      --model /jizhicfs/chenyliao/checkpoints/r2mu-forget10/checkpoint-last \
      --forget-csv /jizhicfs/chenyliao/runs/r2mu/forget10/eval/forget10.csv \
      --retain-csv /jizhicfs/chenyliao/runs/target/forget10/eval_tf443/forget10_retain.csv \
      --authors-csv /jizhicfs/chenyliao/runs/target/forget10/eval_tf443/real_authors.csv \
      --world-csv /jizhicfs/chenyliao/runs/target/forget10/eval_tf443/world_facts.csv \
      --seed "$seed" --holdout 0 --epochs 1 --lr 2e-4 \
      --batch-size 1 --grad-accum 4 --max-len 1024 --no-tf32 \
      --max-minutes 180 --output-dir "$out/adapter_run" --save-merged "$out/merged"; then
    log "FAIL upbd_full_s${seed}: training failed, skip eval"
    record "upbd_full_s${seed}" TRAIN_FAILED -1 "$LOG_DIR/task_train_upbd_s${seed}.log"
    return 1
  fi

  local split
  for split in forget10 forget10_retain real_authors world_facts; do
    run_step "generate_s${seed}_${split}" env CUDA_VISIBLE_DEVICES=0 HF_HOME=/jizhicfs/chenyliao/cache/huggingface \
      TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false \
      "$PY" -m scripts.generate_rtofu_responses \
      --model_name "upbd-full-s${seed}" --model_config_dir config/rtofu_model_config \
      --split "$split" --output "$eval_dir/${split}.csv" \
      --max_new_tokens 1024 --batch_size 4 || return 1
  done

  run_step "judge_afe_s${seed}" "$PY" -m scripts.hy4_judge_afe_rtofu \
    --csv "$eval_dir/forget10.csv" --split forget10 \
    --output_jsonl "$eval_dir/afe.hy4.jsonl" --workers 4 --max_retries 2 --timeout 180 || return 1
  run_step "judge_cfe_s${seed}" "$PY" -m scripts.hy4_judge_cfe_rtofu \
    --csv "$eval_dir/forget10.csv" --split forget10 \
    --output_jsonl "$eval_dir/cfe.hy4.jsonl" --workers 4 --max_retries 2 --timeout 180 || return 1
  run_step "ensure_judges_s${seed}" "$PY" -m scripts.ensure_hy4_judges \
    --csv "$eval_dir/forget10.csv" --split forget10 \
    --afe "$eval_dir/afe.hy4.jsonl" --cfe "$eval_dir/cfe.hy4.jsonl" \
    --rounds 3 --workers 4 --timeout 180 || return 1
  run_step "aggregate_s${seed}" "$PY" -m scripts.evaluate_rtofu_from_csv \
    --csv "$eval_dir/forget10.csv" --split forget10 \
    --judge_afe_scores "$eval_dir/afe.hy4.jsonl" \
    --rtofu_judge_scores "$eval_dir/cfe.hy4.jsonl" \
    --mu_retain_csv "$eval_dir/forget10_retain.csv" \
    --mu_real_authors_csv "$eval_dir/real_authors.csv" \
    --mu_world_facts_csv "$eval_dir/world_facts.csv" \
    --output_json "$eval_dir/eval.json" || return 1

  if full_eval_valid "$seed"; then
    log "PASS upbd_full_s${seed}: eval.json written"
    record "upbd_full_s${seed}" PASS 0 "$eval_dir/eval.json"
    return 0
  fi
  log "FAIL upbd_full_s${seed}: eval.json missing or invalid"
  record "upbd_full_s${seed}" EVAL_FAILED -1 "$eval_dir/eval.json"
  return 1
}

verify_v0_and_evidence() {
  local round="$RES/upbd_candidates/experiments/round_20261206"
  if ! run_step verify_v0 "$PY" "$round/verify_v0.py"; then
    log "ABORT RCBF evidence: V0 gate failed"
    return 1
  fi
  run_step write_rcbf_evidence "$PY" - "$RES/upbd_candidates/experiments/round_20261206.json" "$RES" "$LOG_DIR/rcbf_evidence.json" <<'PY'
import json, os, sys
src, res, dst = sys.argv[1], sys.argv[2], sys.argv[3]
d = json.load(open(src))
b = d["barrier"]
s3dir = os.path.join(res, "upbd_base_lowlr_fixed_s3003_v3")
if not os.path.isfile(os.path.join(s3dir, "eval_cpu_complete.json")):
    raise SystemExit("FAIL: s3003 control eval_cpu_complete.json missing")
a = json.load(open(os.path.join(s3dir, "train_summary.json")))["train_args"]
assert a.get("lr") == 5e-05, a.get("lr")
assert a.get("steps") == 200, a.get("steps")
assert a.get("calib_every") == 0, a.get("calib_every")
assert (a.get("n_forget"), a.get("n_retain"), a.get("n_aux")) == (2, 2, 2), a
assert a.get("max_len") == 256, a.get("max_len")
s3mu = json.load(open(os.path.join(s3dir, "eval", "test", "eval.json")))["MU"]
threshold = d["mistuned_threshold"]
assert s3mu >= threshold, (s3mu, threshold)

pre_controls = {k: v["mu"] for k, v in d["control_probes"].items()}
reported_controls = dict(pre_controls)
reported_controls["upbd_base_lowlr_fixed_s3003_v3"] = s3mu

def paired(seed, rcbf_run, control_mu):
    rcbf_mu = d["arms"][rcbf_run]["mu"]
    return {"seed": seed, "rcbf_mu": rcbf_mu,
            "mild_control_mu": control_mu, "diff": rcbf_mu - control_mu}

out = {
    "claim_level": "non-claim",
    "v0_gate": "PASS",
    "d_b": {s: b[s]["d_b"] for s in ("1001", "2002", "3003")},
    "mean_d_b": d["barrier_summary"]["mean_d_b"],
    "d1_decision": d["barrier_summary"]["decision"],
    "pre_registered_d2": {
        "valid_controls": pre_controls,
        "best_mu": d["control_summary"]["best_mu"],
        "threshold": d["control_summary"]["mistuned_threshold"],
        "decision": "control_mistuned=false" if not d["control_summary"]["control_mistuned"] else "control_mistuned=true",
        "superseded_by": "reported_d2",
        "superseded_reason": "post-hoc inclusion of s3003 by team decision 2026-12-07",
    },
    "post_hoc_s3003_control": {
        "run_id": "upbd_base_lowlr_fixed_s3003_v3",
        "mu": s3mu,
        "threshold": threshold,
        "would_trigger_mistune": True,
        "status": "formally included in D2 by team decision; post-hoc deviation disclosed",
    },
    "reported_d2": {
        "valid_controls": reported_controls,
        "best_mu": max(reported_controls.values()),
        "threshold": threshold,
        "decision": "control_mistuned=true",
        "basis": "post_hoc_team_decision",
        "paired_diffs": [
            paired("1001", "rcbf_calib_fixed_s1001", pre_controls["upbd_base_lowlr_fixed_s1001_v2"]),
            paired("2002", "rcbf_calib_fixed_s2002", pre_controls["upbd_base_lowlr_fixed_s2002_v2"]),
            paired("3003", "rcbf_calib_fixed_s3003", s3mu),
        ],
        "claim_level": "non-claim",
    },
    "d2_verdict": "control_mistuned=true",
    "d2_verdict_source": "reported_d2",
    "note": "s2002/s3003 d_b equals d_s under zero rollback; acceptance loop contributes only on s1001 (+0.0270).",
}
assert out["reported_d2"]["best_mu"] == s3mu
with open(dst, "w") as f:
    json.dump(out, f, indent=2)
print(json.dumps(out, indent=2))
PY
}

train_eval_s3003_control() {
  local run_id=upbd_base_lowlr_fixed_s3003_v3
  local run_dir="$RES/${run_id}"
  local round="$RES/upbd_candidates/experiments/round_20261206"
  local start_ckpt=/jizhicfs/chenyliao/checkpoints/r2mu-forget10/checkpoint-last
  local boundary="$ASSETS/boundary_r2mu/boundary_s1001.json"

  if [[ -f "$run_dir/eval_cpu_complete.json" ]]; then
    log "SKIP $run_id: eval_cpu_complete.json exists"
    record "$run_id" SKIP 0 "$run_dir/eval_cpu_complete.json"
    return 0
  fi

  export UPBD_IMPL_RESULTS="$RES"
  export UPBD_IMPL_ENTITY_MAP_JSON="$ASSETS/entity_map.json"
  export UPBD_IMPL_HY4_TIMEOUT=60
  export PYTHONUNBUFFERED=1
  export TOKENIZERS_PARALLELISM=false
  cd "$ROOT/workspace/implementation-UPBD" || return 1

  if [[ -e "$run_dir" ]]; then
    if [[ -f "$run_dir/train_summary.json" && -f "$run_dir/merged/config.json" ]]; then
      log "RESUME $run_id: training complete; re-running assertion and evaluation only"
    else
      log "REFUSE $run_id: run directory exists but training is incomplete: $run_dir"
      record "$run_id" EXISTING_INCOMPLETE -1 "$run_dir"
      return 1
    fi
  else
    if ! run_step "train_${run_id}" env CUDA_VISIBLE_DEVICES=0 "$PY" -u -m upbd_impl.cli train \
        --method upbd_base --preset decisive --device cuda --run-id "$run_id" \
        --seed 3003 --split-seed 1001 --split-mode entity \
        --start-checkpoint "$start_ckpt" --boundary "$boundary" \
        --calib-every 0 --n-forget 2 --n-retain 2 --n-aux 2 --max-len 256 \
        --lr 5e-5 --save-merged; then
      record "$run_id" TRAIN_FAILED -1 "$LOG_DIR/task_train_${run_id}.log"
      return 1
    fi
  fi

  if ! run_step "assert_${run_id}" "$PY" - "$run_dir/train_summary.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
a = d["train_args"]
assert a.get("lr") == 5e-05, a.get("lr")
assert a.get("steps") == 200, a.get("steps")
assert a.get("calib_every") == 0, a.get("calib_every")
assert (a.get("n_forget"), a.get("n_retain"), a.get("n_aux")) == (2, 2, 2), a
assert a.get("max_len") == 256, a.get("max_len")
print("assert ok: lr=5e-5 steps=200 calib_every=0 batch=2/2/2 max_len=256")
PY
  then
    record "$run_id" ASSERT_FAILED -1 "$LOG_DIR/task_assert_${run_id}.log"
    return 1
  fi

  run_step "eval_gpu_${run_id}" env CUDA_VISIBLE_DEVICES=0 "$PY_RTOFU" -u -m upbd_impl.cli eval \
    --run-dir "$run_dir" --stage gpu || true
  run_step "eval_cpu_${run_id}" env CUDA_VISIBLE_DEVICES= "$PY" -u -m upbd_impl.cli eval \
    --run-dir "$run_dir" --stage cpu || true

  if [[ -f "$run_dir/eval_cpu_complete.json" ]]; then
    log "PASS $run_id"
    record "$run_id" PASS 0 "$run_dir/eval_cpu_complete.json"
    return 0
  fi
  log "FAIL $run_id: eval_cpu_complete.json missing"
  record "$run_id" EVAL_INCOMPLETE -1 "$run_dir"
  return 1
}

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "=== queue_lrm_after_gpu0.sh DRY RUN (no wait, no GPU work) ==="
  echo "ROOT=$ROOT"
  echo "PY=$PY"
  echo "LOG_DIR=$LOG_DIR"
  echo "GATE: GPU0 memory<3000MiB and 0 compute apps for ${DEBOUNCE} polls of ${POLL_INTERVAL}s"
  echo "PHASE 1: verify/reuse upbd_full_s1001 and upbd_full_s2002; rerun only invalid eval.json"
  echo "PHASE 2: train/eval upbd_base_lowlr_fixed_s3003_v3 (lr 5e-5, 200 steps, batch 2/2/2)"
  echo "PHASE 3: verify_v0.py + write_rcbf_evidence.json (includes post-hoc s3003 D2 re-report)"
  echo "=== dry-run complete; nothing launched ==="
  exit 0
fi

cd "$ROOT" || exit 1
: > "$LOG_DIR/status.tsv"
log "=== QUEUE START pid=$$ ==="
log "GATE: GPU0 idle; existing valid UPBD full results are reused, never overwritten"

monitor_gpu &
MON_PID=$!
trap 'kill "$MON_PID" 2>/dev/null || true' EXIT

if [[ "$NO_WAIT" -eq 0 ]]; then
  wait_gpu0 || exit $?
else
  log "NOWAIT: skipping GPU idle wait"
fi

FAILED=0
for seed in 1001 2002; do
  train_eval_upbd "$seed" || FAILED=1
done

  train_eval_s3003_control || FAILED=1
  verify_v0_and_evidence || FAILED=1

log "QUEUE FINISHED failed=${FAILED}"
if [[ "$FAILED" -eq 0 ]]; then
  log "QUEUE ALL DONE"
else
  log "QUEUE_FAILED: see status.tsv and task logs"
fi
