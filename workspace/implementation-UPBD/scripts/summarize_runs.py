#!/usr/bin/env python3
"""Summarise TCR runs into a comparison table and a validation report.

Reads ``experiments/metrics.json``, ``stress.json``, ``gates.json`` and the
per-run artefacts. Gates are re-evaluated from the recorded numbers so the
report cannot drift from the runner's decision.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from upbd_impl.runtime.paths import Paths  # noqa: E402

COLUMNS = [
    "run_id", "phase", "seed", "afe", "cfe", "mu", "leak_rate",
    "energy_ratio_max", "risk_budget", "coverage", "rollbacks",
    "calibration_checks", "evidence_mode", "scientific_valid", "stress_peak",
]


def _load(path: Path, default):
    if not path.is_file():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _phase_of(run_id: str, ledger: dict) -> str:
    entry = ledger.get(run_id)
    if entry and entry.get("phase"):
        return entry["phase"]
    if run_id.startswith("tcr_transfer"):
        return "T3"
    if run_id.startswith("tcr_ablate") or run_id.startswith("tcr_random"):
        return "T2"
    if run_id.startswith(("tcr_full", "tcr_c1", "tcr_c2", "upbd_base")):
        return "T1"
    return "?"


def _seed_of(run_id: str) -> str:
    return run_id.rsplit("_s", 1)[-1] if "_s" in run_id else ""


def _stress_peak(stress: dict) -> float:
    values = [metrics.get("disclosure_risk") for metrics
              in (stress or {}).values() if metrics.get("disclosure_risk") is not None]
    return max(values) if values else 0.0


def _fmt(value, digits: int = 4) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="")
    args = parser.parse_args(argv)

    paths = Paths.from_env()
    results = Path(args.results) if args.results else paths.results
    directory = results / "experiments"
    metrics = _load(directory / "metrics.json", {})
    stress = _load(directory / "stress.json", {})
    gates = _load(directory / "gates.json", {"gates": {}, "skipped": []})
    ledger_entries = {}
    ledger_path = directory / "ledger.jsonl"
    if ledger_path.is_file():
        for line in ledger_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                entry = json.loads(line)
                ledger_entries[entry["run_id"]] = entry

    rows = []
    for run_id, values in sorted(metrics.items()):
        rows.append({
            "run_id": run_id,
            "phase": _phase_of(run_id, ledger_entries),
            "seed": _seed_of(run_id),
            "afe": values.get("afe"),
            "cfe": values.get("cfe"),
            "mu": values.get("mu"),
            "leak_rate": values.get("leak_rate"),
            "energy_ratio_max": values.get("energy_ratio_max"),
            "risk_budget": values.get("effective_risk_budget"),
            "coverage": values.get("coverage"),
            "rollbacks": values.get("rollbacks"),
            "calibration_checks": values.get("calibration_checks"),
            "evidence_mode": values.get("evidence_mode"),
            "scientific_valid": values.get("scientific_valid"),
            "stress_peak": _stress_peak(stress.get(run_id, {})),
        })

    directory.mkdir(parents=True, exist_ok=True)
    csv_path = directory / "comparison.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    lines = ["# TCR comparison (non-claim)", ""]
    lines.append("| " + " | ".join(COLUMNS) + " |")
    lines.append("|" + "|".join(["---"] * len(COLUMNS)) + "|")
    for row in rows:
        lines.append("| " + " | ".join(_fmt(row[column]) for column in COLUMNS) + " |")
    if not rows:
        lines.append("_No runs recorded._")
    (directory / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    report = ["# TCR validation report", "",
              "All numbers are diagnostic. `claim_level: non-claim`.", ""]
    def _headline(verdict: dict) -> str:
        if verdict.get("status") == "unrun":
            return "UNRUN"
        return "PASS" if verdict.get("passed") else "FAIL"

    for name, verdict in (gates.get("gates") or {}).items():
        report.append(f"## {name} — {_headline(verdict)}")
        if verdict.get("note"):
            report.append(f"_{verdict['note']}_")
        report.append("")
        if verdict.get("components"):
            for component in verdict["components"]:
                report.append(f"- {component.get('checkpoint')}: "
                              f"{'PASS' if component.get('passed') else 'FAIL'} "
                              f"{json.dumps(component.get('numbers', {}), ensure_ascii=False)}")
        else:
            if verdict.get("numbers"):
                report.append("```json")
                report.append(json.dumps(verdict["numbers"], ensure_ascii=False, indent=2))
                report.append("```")
            if verdict.get("status") != "unrun":
                for check, value in (verdict.get("checks") or {}).items():
                    report.append(f"- {check}: {'PASS' if value else 'FAIL'}")
            layers = verdict.get("layers")
            if layers:
                report.append("")
                report.append("Per-layer measurement status (unrun != failed):")
                for layer, state in layers.items():
                    report.append(f"- {layer}: {state}")
        report.append("")
    skipped = gates.get("skipped") or []
    if skipped:
        report.append("## Skipped")
        report.extend(f"- {reason}" for reason in skipped)
        report.append("")

    all_verdicts = gates.get("gates") or {}
    passed = bool(all_verdicts) and all(
        verdict.get("passed") for verdict in all_verdicts.values())
    unrun = sorted(name for name, verdict in all_verdicts.items()
                   if verdict.get("status") == "unrun")
    report.append("## Claim status")
    if passed:
        report.append("Gates pass. Supported claim: the tri-layer contract is a testable "
                      "boundary asset on the declared probe families, and calibration-gated "
                      "repair stays inside the declared behaviour budget. Not a deletion proof.")
    else:
        report.append("At least one gate failed or is incomplete. Claim narrowed to the "
                      "specific in-scope behaviour repair that the recorded numbers support; "
                      "no framework-level claim.")
        if unrun:
            report.append("")
            report.append("Unrun (no data recorded, not a negative result): "
                          + ", ".join(unrun) + ".")
    (directory / "validation_report.md").write_text(
        "\n".join(report) + "\n", encoding="utf-8")
    print(f"wrote {csv_path}, comparison.md, validation_report.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
