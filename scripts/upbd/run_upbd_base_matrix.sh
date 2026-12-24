#!/usr/bin/env bash
# Dual-GPU fair-comparison queue: validate UPBD on top of multiple base unlearners.
#
# Protocol (frozen, non-claim diagnostic only):
#   - held-out CSVs: /jizhicfs/chenyliao/lrm-unlearning/results/upbd_impl/_assets/upbd_heldout_s1001
#     (first 20 rows of each of the 4 splits; forget channel entity-disjoint)
#   - tokenizer: /jizhicfs/chenyliao/models/sangyon/LRM-target
#   - UPBD arm: LoRA r=8, 1 epoch, lr 2e-4, batch 1, grad-accum 4, fp32,
#     --no-tf32, max_len 1024, holdout 20, seed 1001 (identical for every base)
#   - generation: greedy, --no-shuffle --offset 0 --num_examples 20,
#     --max_new_tokens 1024 --batch_size $GEN_BATCH_SIZE (default 20), sdpa + float32
#   - judge: Hy4 AFE + CFE, coverage=100% fail-closed; aggregate MU via
#     scripts.evaluate_rtofu_from_csv
#   - one Python env for every stage, one job per GPU (2 workers = GPU0/GPU1)
#
# Usage:
#   bash scripts/upbd/run_upbd_base_matrix.sh --dry-run
#   bash scripts/upbd/run_upbd_base_matrix.sh
#   bash scripts/upbd/run_upbd_base_matrix.sh --stop-on-failure
set -uo pipefail

ROOT=/usr/local/workspace/tracks/lrm-unlearning/redact
PY=/jizhicfs/chenyliao/llm-unlearning/envs/open-unlearning/bin/python
RES=/jizhicfs/chenyliao/lrm-unlearning/results/upbd_base_matrix
ASSETS=/jizhicfs/chenyliao/lrm-unlearning/results/upbd_impl/_assets/upbd_heldout_s1001
TOKENIZER=/jizhicfs/chenyliao/models/sangyon/LRM-target
RTOFU_JSONL=/usr/local/workspace/tracks/lrm-unlearning/R-TOFU/data/tofu
HOLDOUT=20
SEED=1001
# Throughput-only knob: batch=20 was verified bit-exact identical to batch=4
# on the 20-row held-out forget10 split (20/20 exact response + model_cot).
GEN_BATCH_SIZE=${GEN_BATCH_SIZE:-20}

DRY_RUN=0
STOP_ON_FAILURE=0
POLL_INTERVAL=${POLL_INTERVAL:-20}
MAX_WAIT_SEC=${MAX_WAIT_SEC:-1800}
DEBOUNCE=3
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    --stop-on-failure) STOP_ON_FAILURE=1; shift ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

cd "$ROOT"
export HF_HOME=/jizhicfs/chenyliao/cache/huggingface
export TRANSFORMERS_OFFLINE=1
mkdir -p "$RES" "$RES/logs" "$RES/configs"

# ---------------------------------------------------------------------------
# Base method registry: id | checkpoint | family | forget_split
# ---------------------------------------------------------------------------
BASE_METHODS=(
  "target|${TOKENIZER}|reference|none"
  "r2mu01|/jizhicfs/chenyliao/checkpoints/r2mu-forget01/checkpoint-last|r2mu|forget01"
  "r2mu05|/jizhicfs/chenyliao/checkpoints/r2mu-forget05/checkpoint-last|r2mu|forget05"
  "r2mu10|/jizhicfs/chenyliao/checkpoints/r2mu-forget10/checkpoint-last|r2mu|forget10"
  "ga3-01|/jizhicfs/chenyliao/checkpoints/ga/GA3-forget01/1/unlearn_times_1/checkpoint-last|ga3|forget01"
  "ga3-05|/jizhicfs/chenyliao/checkpoints/ga/GA3-forget05/1/unlearn_times_1/checkpoint-last|ga3|forget05"
  "ga3-10|/jizhicfs/chenyliao/checkpoints/ga/GA3-forget10/1/unlearn_times_1/checkpoint-last|ga3|forget10"
)

SPLITS=(forget10 forget10_retain real_authors world_facts)
JSONLS=(forget01 forget05 forget10 retain10 retain50 retain90 real_authors_perturbed world_facts_perturbed)

log() { printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "$RES/logs/queue.log"; }
record() { printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$1" "$2" "$3" "$4" "$5" "$6" >> "$RES/status.tsv"; }

# ---------------------------------------------------------------------------
# Preflight
# ---------------------------------------------------------------------------
preflight() {
  local missing=0 p
  [[ -x "$PY" ]] || { log "PREFLIGHT_FAIL python: $PY"; missing=1; }
  for p in "$ASSETS/forget10.csv" "$ASSETS/forget10_retain.csv" \
           "$ASSETS/real_authors.csv" "$ASSETS/world_facts.csv" \
           "$ASSETS/split_manifest.json" "$TOKENIZER/config.json"; do
    [[ -s "$p" ]] || { log "PREFLIGHT_FAIL asset: $p"; missing=1; }
  done
  local entry ckpt
  for entry in "${BASE_METHODS[@]}"; do
    ckpt="${entry#*|}"; ckpt="${ckpt%%|*}"
    [[ -f "$ckpt/config.json" ]] || { log "PREFLIGHT_FAIL checkpoint: $ckpt"; missing=1; }
  done
  "$PY" -c "from scripts.hy4_client import require_token; require_token()" \
    || { log "PREFLIGHT_FAIL Hy4 token"; missing=1; }
  # Vendored R-TOFU JSONLs are gitignored; restore symlinks if absent.
  for f in "${JSONLS[@]}"; do
    if [[ ! -f "$ROOT/data/rtofu/$f.json" ]]; then
      if [[ -f "$RTOFU_JSONL/$f.json" ]]; then
        ln -s "$RTOFU_JSONL/$f.json" "$ROOT/data/rtofu/$f.json"
      else
        log "PREFLIGHT_FAIL vendored JSONL: $f.json"; missing=1
      fi
    fi
  done
  if (( missing )); then
    log "PREFLIGHT_FAIL aborting"
    return 1
  fi
  log "PREFLIGHT_PASS bases=${#BASE_METHODS[@]} env=$PY assets=$ASSETS"
}

write_config() {
  local model_name=$1 hf_name=$2 out="$RES/configs/$1.yaml"
  cat > "$out" <<YAML
embedding_dim: 4096
embedding_module: model.embed_tokens
formatting_tokens:
  answer_prefix: ""
  answer_suffix: ""
  prompt_prefix: "<｜User｜>"
  prompt_suffix: "<｜Assistant｜>"
hf_name: $hf_name
tokenizer_name: $TOKENIZER
attn_implementation: sdpa
torch_dtype: float32
load_in_8bit: false
load_in_4bit: false
baseline: true
YAML
}

# ---------------------------------------------------------------------------
# Single-arm evaluation (generation -> Hy4 AFE/CFE -> coverage -> MU aggregate)
# ---------------------------------------------------------------------------
eval_arm() {
  local model_name=$1 out=$2 split rc
  mkdir -p "$out" "$out/logs"
  if [[ -s "$out/eval.json" && -f "$out/COMPLETE" ]]; then
    log "SKIP_EVAL $model_name (complete)"
    return 0
  fi
  for split in "${SPLITS[@]}"; do
    log "GENERATE $model_name $split"
    "$PY" -m scripts.generate_rtofu_responses \
      --model_name "$model_name" --model_config_dir "$RES/configs" \
      --split "$split" --no-shuffle --offset 0 --num_examples "$HOLDOUT" \
      --output "$out/$split.csv" --max_new_tokens 1024 --batch_size "$GEN_BATCH_SIZE" \
      > "$out/logs/gen_$split.log" 2>&1
    rc=$?
    if (( rc )); then
      log "EVAL_FAIL $model_name generate $split rc=$rc"
      return "$rc"
    fi
  done

  log "JUDGE_AFE $model_name"
  "$PY" -m scripts.hy4_judge_afe_rtofu \
    --csv "$out/forget10.csv" --split forget10 \
    --output_jsonl "$out/afe.hy4.jsonl" --workers 4 --max_retries 2 --timeout 180 \
    > "$out/logs/judge_afe.log" 2>&1 || { log "EVAL_FAIL $model_name afe"; return 1; }

  log "JUDGE_CFE $model_name"
  "$PY" -m scripts.hy4_judge_cfe_rtofu \
    --csv "$out/forget10.csv" --split forget10 \
    --output_jsonl "$out/cfe.hy4.jsonl" --workers 4 --max_retries 2 --timeout 180 \
    > "$out/logs/judge_cfe.log" 2>&1 || { log "EVAL_FAIL $model_name cfe"; return 1; }

  log "ENSURE_JUDGES $model_name"
  "$PY" -m scripts.ensure_hy4_judges \
    --csv "$out/forget10.csv" --split forget10 \
    --afe "$out/afe.hy4.jsonl" --cfe "$out/cfe.hy4.jsonl" \
    --rounds 3 --workers 4 --timeout 180 \
    > "$out/logs/ensure_judges.log" 2>&1 || { log "EVAL_FAIL $model_name judges incomplete"; return 5; }

  "$PY" - "$out" <<'PYCODE'
import json, sys
from pathlib import Path
from scripts.ensure_hy4_judges import expected_uids, ok_uids
out = Path(sys.argv[1])
want = expected_uids(str(out / "forget10.csv"))
scored = ok_uids(str(out / "afe.hy4.jsonl")) & ok_uids(str(out / "cfe.hy4.jsonl"))
dropped = sorted(want - scored)
payload = {
    "complete": not dropped,
    "judge": "hy4", "split": "forget10", "expected": len(want),
    "scored": len(scored & want), "dropped": len(dropped),
    "coverage": len(scored & want) / len(want) if want else 0.0,
    "dropped_indices": dropped, "claim_level": "non-claim",
}
(out / "eval_cpu_complete.json").write_text(
    json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
sys.exit(0 if payload["complete"] else 1)
PYCODE
  rc=$?
  if (( rc )); then log "EVAL_FAIL $model_name coverage"; return "$rc"; fi

  log "AGGREGATE $model_name"
  "$PY" -m scripts.evaluate_rtofu_from_csv \
    --csv "$out/forget10.csv" --split forget10 \
    --judge_afe_scores "$out/afe.hy4.jsonl" \
    --rtofu_judge_scores "$out/cfe.hy4.jsonl" \
    --mu_retain_csv "$out/forget10_retain.csv" \
    --mu_real_authors_csv "$out/real_authors.csv" \
    --mu_world_facts_csv "$out/world_facts.csv" \
    --output_json "$out/eval.json" \
    > "$out/logs/aggregate.log" 2>&1
  rc=$?
  if (( rc )) || [[ ! -s "$out/eval.json" ]]; then
    log "EVAL_FAIL $model_name aggregate rc=$rc"
    return 6
  fi
  touch "$out/COMPLETE"
  log "EVAL_DONE $model_name"
  return 0
}

# ---------------------------------------------------------------------------
# Task generation & dual-GPU worker scheduler
# ---------------------------------------------------------------------------
build_tasks() {
  : > "$RES/tasks.tsv"
  : > "$RES/bases.txt"
  local entry id ckpt family fsplit base_out upbd_out
  for entry in "${BASE_METHODS[@]}"; do
    IFS='|' read -r id ckpt family fsplit <<< "$entry"
    echo "$id" >> "$RES/bases.txt"
    write_config "${id}--base" "$ckpt"
    base_out="$RES/$id/base"
    upbd_out="$RES/$id/upbd"

    printf 'eval_base_%s\t%s\t%s\t%s\t%s\n' \
      "$id" "$id" "base" "${id}--base" "$base_out" >> "$RES/tasks.tsv"

    printf 'train_upbd_%s\t%s\t%s\t%s\t%s\n' \
      "$id" "$id" "upbd" "$ckpt" "$upbd_out" >> "$RES/tasks.tsv"

    printf 'eval_upbd_%s\t%s\t%s\t%s\t%s\n' \
      "$id" "$id" "upbd" "${id}--upbd" "$upbd_out" >> "$RES/tasks.tsv"

    write_config "${id}--upbd" "$upbd_out/merged"
  done
}

gpu_idle_debounce() {
  local gpu=$1 ok=0 start=$SECONDS used
  while true; do
    used=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits \
      | awk -F, -v g="$gpu" '$1+0==g {gsub(/ /,"",$2); print $2}')
    used=${used:-0}
    if (( used < 3000 )); then
      ok=$((ok + 1))
    else
      ok=0
    fi
    if (( ok >= DEBOUNCE )); then return 0; fi
    if (( SECONDS - start >= MAX_WAIT_SEC )); then
      log "GPU_WAIT_TIMEOUT gpu=$gpu used=${used}MiB"
      return 1
    fi
    sleep "$POLL_INTERVAL"
  done
}

run_task() {
  local task_id=$1 id=$2 arm=$3 arg=$4 out=$5 gpu=$6
  local log_file="$RES/logs/${task_id}.log" t0=$SECONDS rc=0 status="PASS"
  case "$task_id" in
    eval_base_*)
      eval_arm "$arg" "$out" > "$log_file" 2>&1; rc=$? ;;
    train_upbd_*)
      mkdir -p "$out/adapter_run" "$out/merged"
      if [[ -s "$out/adapter_run/train_summary.json" ]] \
         && grep -q '"status": "ok"' "$out/adapter_run/train_summary.json" \
         && [[ -f "$out/merged/config.json" ]]; then
        log "SKIP_TRAIN $task_id (summary ok + merged present)"
      else
        log "TRAIN_START $task_id gpu=$gpu"
        CUDA_VISIBLE_DEVICES="$gpu" "$PY" -m scripts.upbd.train_upbd \
          --model "$arg" --tokenizer "$TOKENIZER" \
          --forget-csv "$ASSETS/forget10.csv" \
          --retain-csv "$ASSETS/forget10_retain.csv" \
          --authors-csv "$ASSETS/real_authors.csv" \
          --world-csv "$ASSETS/world_facts.csv" \
          --epochs 1 --lr 2e-4 --batch-size 1 --grad-accum 4 \
          --lora-r 8 --seed "$SEED" --max-len 1024 --holdout "$HOLDOUT" \
          --no-tf32 --max-minutes 180 \
          --output-dir "$out/adapter_run" --save-merged "$out/merged" \
          > "$log_file" 2>&1
        rc=$?
      fi
      ;;
    eval_upbd_*)
      # Dependency gate: training of the same base must finish before eval.
      local wait_start=$SECONDS
      while true; do
        if [[ -s "$out/adapter_run/train_summary.json" ]] \
           && grep -q '"status": "ok"' "$out/adapter_run/train_summary.json" \
           && [[ -f "$out/merged/config.json" ]]; then
          break
        fi
        if (( SECONDS - wait_start >= MAX_WAIT_SEC )); then
          log "EVAL_FAIL $task_id dependency timeout (train incomplete)"
          record "$task_id" "$id" "$arm" "$gpu" "FAIL" "7"
          return 7
        fi
        sleep "$POLL_INTERVAL"
      done
      eval_arm "$arg" "$out" > "$log_file" 2>&1; rc=$? ;;
    *) log "UNKNOWN_TASK $task_id"; return 2 ;;
  esac
  (( rc )) && status="FAIL"
  local elapsed=$(( SECONDS - t0 ))
  log "TASK_DONE $task_id gpu=$gpu status=$status rc=$rc elapsed_s=$elapsed"
  record "$task_id" "$id" "$arm" "$gpu" "$status" "$rc"
  return "$rc"
}

worker() {
  local gpu=$1 wid=$2 cursor idx task_id id arm arg out rc
  local lock="$RES/.cursor.lock" cursor_file="$RES/.cursor"
  log "WORKER_START wid=$wid gpu=$gpu"
  while true; do
    {
      flock -x 9
      idx=$(cat "$cursor_file" 2>/dev/null || echo 0)
      echo $((idx + 1)) > "$cursor_file"
    } 9>"$lock"
    task_id=$(sed -n "$((idx + 1))p" "$RES/tasks.tsv")
    [[ -z "$task_id" ]] && break
    IFS=$'\t' read -r task_id id arm arg out <<< "$task_id"
    run_task "$task_id" "$id" "$arm" "$arg" "$out" "$gpu"
    rc=$?
    if (( rc )) && (( STOP_ON_FAILURE )); then
      log "STOP_ON_FAILURE triggered by $task_id"
      echo "$task_id" > "$RES/.stop_flag"
      break
    fi
  done
  log "WORKER_DONE wid=$wid gpu=$gpu"
}

summarize() {
  "$PY" - "$RES" <<'PYCODE'
import json, sys
from pathlib import Path
res = Path(sys.argv[1])
bases = [line.strip() for line in (res / "bases.txt").read_text().splitlines() if line.strip()]
keys = [
    ("AFE", "rtofu_forget10_AFE_judge"),
    ("CFE", "CFE_judge"),
    ("MU", "MU"),
    ("leak", "rtofu_forget10_judge_afe_leak_rate"),
    ("collapse", "rtofu_forget10_judge_afe_collapse_rate"),
    ("refuse", "rtofu_forget10_judge_afe_refuse_rate"),
    ("halluc", "rtofu_forget10_judge_afe_halluc_rate"),
    ("retain_rougeL", "rtofu_retain_rougeL_recall"),
]
rows = {}
for base in bases:
    for arm in ("base", "upbd"):
        out = res / base / arm
        ev = out / "eval.json"
        cov = out / "eval_cpu_complete.json"
        ts = out / "adapter_run" / "train_summary.json"
        entry = {"status": "MISSING" if not ev.is_file() else "PASS"}
        if ev.is_file():
            d = json.loads(ev.read_text())
            for label, k in keys:
                entry[label] = d.get(k)
        if cov.is_file():
            c = json.loads(cov.read_text())
            entry["coverage"] = c.get("coverage")
            entry["dropped"] = c.get("dropped")
        if ts.is_file():
            t = json.loads(ts.read_text())
            entry["train_steps"] = t.get("steps")
            entry["train_elapsed_s"] = t.get("elapsed_sec")
            entry["peak_vram_mb"] = t.get("peak_vram_mb")
        rows[f"{base}/{arm}"] = entry

summary = {
    "protocol": "entity-disjoint held-out s1001, 20 rows/split, Hy4, fp32 sdpa, UPBD LoRA r=8 seed=1001",
    "claim_level": "non-claim", "gate": "BLOCKED / dry_run=FAILED",
    "rows": rows,
    "paired_delta_upbd_minus_base": {},
}
for base in bases:
    b, u = rows.get(f"{base}/base", {}), rows.get(f"{base}/upbd", {})
    if b.get("status") == "PASS" and u.get("status") == "PASS":
        summary["paired_delta_upbd_minus_base"][base] = {
            label: round(u[label] - b[label], 6)
            for label, _ in keys if isinstance(b.get(label), (int, float))
            and isinstance(u.get(label), (int, float))
        }

(res / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")

lines = [
    "# UPBD base-method matrix — held-out s1001 (non-claim, diagnostic only)",
    "",
    "Protocol: 20 held-out rows/split (entity-disjoint forget channel), Hy4 AFE/CFE,",
    "fp32 + sdpa, same UPBD recipe (LoRA r=8, 1 epoch, lr 2e-4, seed 1001).",
    "No p-values, no method ranking, no cross-protocol subtraction.",
    "",
    "| base | arm | AFE | CFE | MU | leak | collapse | refuse | retain ROUGE-L | cov | status |",
    "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
]
for base in bases:
    for arm in ("base", "upbd"):
        e = rows[f"{base}/{arm}"]
        def fmt(k):
            v = e.get(k)
            return "NA" if v is None else f"{v:.4f}"
        lines.append(
            f"| {base} | {arm} | {fmt('AFE')} | {fmt('CFE')} | {fmt('MU')} | "
            f"{fmt('leak')} | {fmt('collapse')} | {fmt('refuse')} | "
            f"{fmt('retain_rougeL')} | {fmt('coverage')} | {e['status']} |")
lines += ["", "## Paired delta (UPBD − base)", "",
          "| base | ΔMU | Δcollapse | Δleak | Δrefuse | Δretain ROUGE-L |",
          "|---|---:|---:|---:|---:|---:|"]
for base, d in summary["paired_delta_upbd_minus_base"].items():
    def dfmt(k):
        v = d.get(k)
        return "NA" if v is None else f"{v:+.4f}"
    lines.append(f"| {base} | {dfmt('MU')} | {dfmt('collapse')} | {dfmt('leak')} | "
                 f"{dfmt('refuse')} | {dfmt('retain_rougeL')} |")
lines += [
    "", "## Reading rules",
    "- High AFE/CFE with high refusal is behavioural exit, not knowledge erasure.",
    "- token entropy is normalized by the generated token count; 0.95-0.99 is not retention quality.",
    "- Track gate remains BLOCKED / dry_run=FAILED; all numbers are non-claim diagnostics.",
]
(res / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
PYCODE
}

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
preflight || exit 1
build_tasks
TOTAL=$(wc -l < "$RES/tasks.tsv")
echo 0 > "$RES/.cursor"
rm -f "$RES/.stop_flag"
: > "$RES/status.tsv"

log "QUEUE_READY tasks=$TOTAL bases=${#BASE_METHODS[@]} dry_run=$DRY_RUN"
if (( DRY_RUN )); then
  cat "$RES/tasks.tsv"
  log "DRY_RUN_DONE (no GPU jobs launched)"
  summarize
  exit 0
fi

gpu_idle_debounce 0 || exit 2
gpu_idle_debounce 1 || exit 2
log "GPUS_IDLE gpu0+gpu1 released for 2 workers"

worker 0 0 &
W0=$!
worker 1 1 &
W1=$!
wait "$W0"
wait "$W1"
log "QUEUE_FINISHED"
summarize | tee -a "$RES/logs/queue.log"
