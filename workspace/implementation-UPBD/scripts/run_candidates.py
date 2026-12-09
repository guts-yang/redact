#!/usr/bin/env python3
"""Run candidate UPBD methods end-to-end on one GPU, serial, with a deadline.

Every arm is: domain check -> optional smoke -> decisive train -> GPU generation
-> CPU judge/aggregate. Commands reuse ``upbd_impl.cli`` and the helpers from
``scripts/run_experiments.py`` (``eval_commands`` / ``collect_metrics``), so no
training or evaluation logic is duplicated here.

Results are written under ``UPBD_IMPL_RESULTS`` only; the repository is not a
data location.

    CUDA_VISIBLE_DEVICES=0 python scripts/run_candidates.py \
        --methods rcbf,bless --deadline 18:00 --resume
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from run_experiments import collect_metrics, eval_commands  # noqa: E402
from upbd_impl.runtime.paths import Paths  # noqa: E402

DEFAULT_RESULTS = "/jizhicfs/chenyliao/lrm-unlearning/results/upbd_candidates"
SHARED_ASSETS = Path("/jizhicfs/chenyliao/lrm-unlearning/results/upbd_impl/_assets")
SPLITS = ["forget10", "forget10_retain", "real_authors", "world_facts"]
# smoke 2 min + decisive train 20 min + gpu/cpu eval 12 min, rounded up.
ESTIMATE_MINUTES = 36
MIN_FREE_VRAM_MB = 38_000


def _log(path: Path, entry: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, ensure_ascii=False) + "\n")


def _run(command: list[str], *, log_path: Path, env: dict[str, str]) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write("$ " + " ".join(command) + "\n")
        handle.flush()
        subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT,
                       env=env, cwd=str(ROOT), check=True)
    print(f"    ok ({time.time() - started:.0f}s) -> {log_path.name}", flush=True)


def _free_vram_mb() -> int:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True).stdout.strip().splitlines()
        return min(int(line.strip()) for line in out if line.strip())
    except Exception:  # noqa: BLE001 - a missing driver must not look like free VRAM
        return 0


def _deadline(text: str) -> datetime:
    now = datetime.now()
    if not text:
        return now + timedelta(hours=12)
    hour, minute = (int(part) for part in text.split(":", 1))
    target = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    return target


def _boundary_for(method: str, results: Path) -> Path:
    merged = results / "_assets" / f"boundary_r2mu_{method}_s1001.json"
    if merged.is_file():
        return merged
    return SHARED_ASSETS / "boundary_r2mu" / "boundary_s1001.json"


def _train_command(method: str, run_id: str, preset: str, seed: int,
                   boundary: Path) -> list[str]:
    command = [
        sys.executable, "-m", "upbd_impl.cli", "train",
        "--method", method,
        "--preset", preset,
        "--device", "cuda",
        "--run-id", run_id,
        "--seed", str(seed),
        "--boundary", str(boundary),
    ]
    if preset == "decisive":
        command += [
            "--split-mode", "entity",
            "--start-checkpoint",
            str(Paths.from_env().unlearned_model),
            "--save-merged",
        ]
    return command


def _judge_rates(run_dir: Path) -> dict:
    path = run_dir / "eval" / "test" / "eval.json"
    if not path.is_file():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {
        "halluc": payload.get("rtofu_forget10_judge_afe_halluc_rate_among_nonleak"),
        "collapse": payload.get("rtofu_forget10_judge_afe_collapse_rate_among_nonleak"),
        "refuse": payload.get("rtofu_forget10_judge_afe_refuse_rate_among_nonleak"),
    }


def _collect(run_dir: Path, method: str) -> dict:
    """Metrics for one arm; plugins without a certificate fall back to the summary."""
    values = {**collect_metrics(run_dir), "method": method, **_judge_rates(run_dir)}
    summary_path = run_dir / "train_summary.json"
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        for key, source in (("rollbacks", "rollback_count"),
                            ("calibration_checks", "calibration_checks")):
            if values.get(key) is None and summary.get(source) is not None:
                values[key] = summary[source]
    return values


def _fmt(value, digits: int = 4) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _write_comparison(results: Path, metrics: dict) -> None:
    columns = ["run_id", "method", "afe", "cfe", "mu", "leak_rate", "halluc",
               "collapse", "refuse", "energy_ratio_max", "coverage", "rollbacks",
               "scientific_valid"]
    rows = []
    for run_id, values in sorted(metrics.items()):
        rows.append({"run_id": run_id, "method": values.get("method"), **values})
    lines = ["# Candidate methods (diagnostic, non-claim)", "",
             "| " + " | ".join(columns) + " |",
             "|" + "|".join(["---"] * len(columns)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(_fmt(row.get(column)) for column in columns) + " |")
    if not rows:
        lines.append("_No runs recorded._")
    path = results / "experiments" / "comparison.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods", default="rcbf",
                        help="comma-separated method slugs, run in this order")
    parser.add_argument("--results", default=DEFAULT_RESULTS)
    parser.add_argument("--deadline", default="",
                        help="local HH:MM; arms that cannot finish are skipped")
    parser.add_argument("--seed", type=int, default=1001)
    parser.add_argument("--splits", default=",".join(SPLITS))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-smoke", action="store_true")
    parser.add_argument("--estimate-minutes", type=int, default=ESTIMATE_MINUTES)
    args = parser.parse_args(argv)

    methods = [item.strip() for item in args.methods.split(",") if item.strip()]
    splits = [item.strip() for item in args.splits.split(",") if item.strip()]
    results = Path(args.results)
    experiments = results / "experiments"
    log_path = experiments / f"candidates_{datetime.now():%Y%m%d_%H%M%S}.log"
    run_log = experiments / "run_log.jsonl"
    metrics_path = experiments / "metrics.json"
    skipped_path = experiments / "skipped.json"

    os.environ["UPBD_IMPL_RESULTS"] = str(results)
    os.environ["UPBD_IMPL_ENTITY_MAP_JSON"] = str(SHARED_ASSETS / "entity_map.json")
    env = os.environ.copy()
    visible = env.get("CUDA_VISIBLE_DEVICES", "")
    if not visible.strip():
        parser.error("CUDA_VISIBLE_DEVICES must be set explicitly (single GPU)")
    smoke_reference = os.environ.get("UPBD_IMPL_REFERENCE_SMOKE_JSON", "")
    if "tmot" in methods and not args.skip_smoke and not smoke_reference:
        print("STOP: TMOT smoke requires UPBD_IMPL_REFERENCE_SMOKE_JSON", flush=True)
        return 4

    free = _free_vram_mb()
    if free < MIN_FREE_VRAM_MB:
        print(f"STOP: only {free} MiB free on GPU; another job is using the card")
        return 4

    deadline = _deadline(args.deadline)
    metrics = {}
    if metrics_path.is_file():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    skipped: list[dict] = []

    print(f"[candidates] methods={methods} results={results} "
          f"deadline={deadline:%H:%M} free={free} MiB", flush=True)

    for method in methods:
        run_id = f"{method}_decisive_s{args.seed}"
        run_dir = results / run_id
        done_marker = run_dir / "eval_cpu_complete.json"
        if args.resume and done_marker.is_file():
            print(f"[{method}] resume: already evaluated", flush=True)
            metrics[run_id] = _collect(run_dir, method)
            continue
        if run_dir.exists() and any(run_dir.iterdir()):
            attic = run_dir.with_name(f"{run_dir.name}.incomplete.{int(time.time())}")
            print(f"[{method}] move incomplete {run_dir.name} -> {attic.name}", flush=True)
            shutil.move(str(run_dir), str(attic))

        remaining = (deadline - datetime.now()).total_seconds() / 60.0
        if remaining < args.estimate_minutes + 5:
            reason = (f"deadline guard: {remaining:.0f} min left, "
                      f"needs ~{args.estimate_minutes + 5}")
            print(f"[{method}] SKIP {reason}", flush=True)
            skipped.append({"method": method, "reason": reason})
            continue

        boundary = _boundary_for(method, results)
        if not args.skip_smoke:
            smoke_id = f"{method}_smoke_s{args.seed}"
            smoke_dir = results / smoke_id
            if smoke_dir.exists() and any(smoke_dir.iterdir()):
                shutil.move(str(smoke_dir),
                            str(smoke_dir.with_name(f"{smoke_id}.py.{int(time.time())}")))
            print(f"[{method}] smoke", flush=True)
            smoke_env = env
            if smoke_reference:
                smoke_env = dict(env)
                smoke_env["UPBD_IMPL_REFERENCE_HIDDEN_JSON"] = smoke_reference
            try:
                _run(_train_command(method, smoke_id, "smoke", args.seed, boundary),
                     log_path=log_path, env=smoke_env)
                _log(run_log, {"method": method, "stage": "smoke",
                               "status": "ok", "at": time.time()})
            except subprocess.CalledProcessError as error:
                print(f"[{method}] smoke failed rc={error.returncode}; skip method",
                      flush=True)
                _log(run_log, {"method": method, "stage": "smoke",
                               "status": "failed", "returncode": error.returncode,
                               "at": time.time()})
                skipped.append({"method": method,
                                "reason": f"smoke failed rc={error.returncode}"})
                continue

        print(f"[{method}] decisive train", flush=True)
        try:
            _run(_train_command(method, run_id, "decisive", args.seed, boundary),
                 log_path=log_path, env=env)
        except subprocess.CalledProcessError as error:
            print(f"[{method}] train failed rc={error.returncode}", flush=True)
            _log(run_log, {"method": method, "stage": "train", "status": "failed",
                           "returncode": error.returncode, "at": time.time()})
            skipped.append({"method": method,
                            "reason": f"train failed rc={error.returncode}"})
            continue
        _log(run_log, {"method": method, "stage": "train", "status": "ok",
                       "at": time.time()})

        commands = eval_commands(run_dir, splits, {})
        eval_python = os.environ.get("UPBD_IMPL_EVAL_PYTHON", "")
        if eval_python:
            commands = [[eval_python, *command[1:]] for command in commands]
        failed_stage = ""
        for stage, command in zip(("gpu", "cpu"), commands):
            marker = run_dir / f"eval_{stage}_complete.json"
            if args.resume and marker.is_file():
                print(f"[{method}] eval {stage}: already complete", flush=True)
                continue
            print(f"[{method}] eval {stage}", flush=True)
            try:
                _run(command, log_path=log_path, env=env)
            except subprocess.CalledProcessError as error:
                failed_stage = stage
                _log(run_log, {"method": method, "stage": f"eval:{stage}",
                               "status": "failed", "returncode": error.returncode,
                               "at": time.time()})
                print(f"[{method}] eval {stage} failed rc={error.returncode}",
                      flush=True)
                break
            _log(run_log, {"method": method, "stage": f"eval:{stage}",
                           "status": "ok", "at": time.time()})
        if failed_stage:
            skipped.append({"method": method,
                            "reason": f"eval:{failed_stage} failed"})
            continue

        metrics[run_id] = _collect(run_dir, method)
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
                               encoding="utf-8")
        print(f"[{method}] afe={metrics[run_id].get('afe')} "
              f"mu={metrics[run_id].get('mu')}", flush=True)

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
                            encoding="utf-8")
    skipped_path.write_text(json.dumps(skipped, ensure_ascii=False, indent=2) + "\n",
                            encoding="utf-8")
    _write_comparison(results, metrics)
    print(f"[candidates] wrote {metrics_path} and comparison.md", flush=True)
    for entry in skipped:
        print(f"[candidates] skipped {entry['method']}: {entry['reason']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
