#!/usr/bin/env python3
"""Merge per-lane state files and recompute gates.

Lanes write ``metrics.<tag>.json`` / ``stress.<tag>.json`` / ``ledger.<tag>.jsonl``
so two GPU processes never race on the canonical files. This script folds them
into ``metrics.json`` / ``stress.json`` / ``ledger.jsonl`` and re-runs G1–G5 from
the merged numbers.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

from scripts.run_experiments import (  # noqa: E402
    collect_metrics, collect_stress, evaluate_t1_metrics, evaluate_t2_metrics,
    evaluate_t3_metrics, evaluate_t4_metrics,
)
from upbd_impl.runtime import gates  # noqa: E402
from upbd_impl.runtime.paths import Paths  # noqa: E402


def _load(path: Path, default):
    if not path.is_file():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _merge_dict_files(directory: Path, pattern: str) -> dict:
    merged: dict = {}
    for path in sorted(directory.glob(pattern)):
        payload = _load(path, {})
        if isinstance(payload, dict):
            merged.update(payload)
    return merged


def _merge_ledger(directory: Path, target: Path) -> dict[str, dict]:
    latest: dict[str, dict] = {}
    order: list[str] = []
    for path in sorted(directory.glob("ledger*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            entry = json.loads(line)
            run_id = entry.get("run_id", "")
            if run_id not in latest:
                order.append(run_id)
            latest[run_id] = entry
    target.write_text("\n".join(json.dumps(latest[run_id], ensure_ascii=False)
                                for run_id in order) + "\n", encoding="utf-8")
    return latest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="")
    parser.add_argument("--config", default=str(ROOT / "configs" / "experiments.yaml"))
    args = parser.parse_args(argv)

    results = Path(args.results) if args.results else Paths.from_env().results
    directory = results / "experiments"
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))

    metrics = _merge_dict_files(directory, "metrics*.json")
    stress = _merge_dict_files(directory, "stress*.json")
    for run_dir in sorted(results.glob("*_s[0-9]*")):
        run_id = run_dir.name
        if run_id not in metrics and (run_dir / "eval" / "test" / "eval.json").is_file():
            try:
                metrics[run_id] = collect_metrics(run_dir)
            except Exception as error:  # noqa: BLE001 - report, do not abort merge
                print(f"skip {run_id}: {error}")
        if run_id not in stress and (run_dir / "stress" / "aggregate.json").is_file():
            stress[run_id] = collect_stress(run_dir)
    ledger = _merge_ledger(directory, directory / "ledger.jsonl")
    (directory / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (directory / "stress.json").write_text(
        json.dumps(stress, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    verdicts = {"T1": evaluate_t1_metrics(cfg, metrics)}
    verdicts["T2"] = evaluate_t2_metrics(cfg, metrics, stress)
    verdicts["T3"] = evaluate_t3_metrics(cfg, metrics)
    verdicts["T4"] = evaluate_t4_metrics(cfg, stress)
    components = []
    for path in sorted((results / "_assets").glob("boundary_*/boundary_stability.json")):
        payload = _load(path, {})
        verdict = gates.gate_t0(payload)
        verdict["checkpoint"] = path.parent.name.replace("boundary_", "")
        components.append(verdict)
    verdicts["T0"] = {
        "gate": "G1/T0",
        "passed": bool(components) and all(item["passed"] for item in components),
        "components": components,
    }
    skipped = [f"no metrics for {key}" for key in ("T1", "T2", "T3", "T4")
               if not metrics and not stress]
    payload = {"gates": verdicts, "skipped": skipped}
    (directory / "gates.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"merged {len(metrics)} runs, {len(stress)} stress runs, "
          f"{len(ledger)} ledger entries")
    for name, verdict in verdicts.items():
        print(f"{name}: {'PASS' if verdict.get('passed') else 'FAIL'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
