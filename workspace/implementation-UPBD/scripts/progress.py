#!/usr/bin/env python3
"""Print live progress for the TCR experiment pipeline.

    python scripts/progress.py            # one snapshot
    watch -n 60 python scripts/progress.py
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _load(path: Path, default):
    if not path.is_file():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return default


def _processes() -> list[str]:
    try:
        output = subprocess.run(
            ["pgrep", "-af", "run_experiments.py|upbd_impl.cli train|upbd_impl.cli eval"],
            capture_output=True, text=True, check=False).stdout
    except FileNotFoundError:
        return []
    return [line.strip() for line in output.splitlines() if line.strip()]


def _fmt(value, digits: int = 4) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="")
    parser.add_argument("--tail", type=int, default=12)
    args = parser.parse_args(argv)

    from upbd_impl.runtime.paths import Paths

    results = Path(args.results) if args.results else Paths.from_env().results
    directory = results / "experiments"
    ledger_path = directory / "ledger.jsonl"
    entries = []
    if ledger_path.is_file():
        for line in ledger_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    entries.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    latest: dict[str, dict] = {}
    for entry in entries:
        latest[entry.get("run_id", "")] = entry

    metrics = _load(directory / "metrics.json", {})
    stress = _load(directory / "stress.json", {})
    gates = _load(directory / "gates.json", {}).get("gates", {})

    print("== processes ==")
    processes = _processes()
    print("\n".join(processes) if processes else "none")

    print("\n== ledger ==")
    counts = Counter((entry.get("phase", "?"), entry.get("status", "?"))
                     for entry in latest.values())
    for (phase, status), count in sorted(counts.items()):
        print(f"{phase:3s} {status:8s} {count}")
    running = [entry for entry in latest.values() if entry.get("status") == "running"]
    for entry in running:
        print(f"running: {entry.get('run_id')} ({entry.get('phase')})")

    print("\n== completed runs ==")
    scan = {}
    for run_dir in sorted(results.glob("*_s[0-9]*")):
        eval_path = run_dir / "eval" / "test" / "eval.json"
        if eval_path.is_file():
            evaluation = _load(eval_path, {})
            scan[run_dir.name] = {
                "afe": evaluation.get("rtofu_forget10_AFE_judge"),
                "cfe": evaluation.get("CFE_judge"),
                "mu": evaluation.get("MU"),
            }
    for run_id, values in metrics.items():
        scan.setdefault(run_id, {}).update(
            {key: values.get(key) for key in ("afe", "cfe", "mu")})
    header = f"{'run_id':32s} {'AFE':>7s} {'CFE':>7s} {'MU':>7s} {'stress':>7s}"
    print(header)
    for run_id in sorted(scan):
        values = scan[run_id]
        peak = max([item.get("disclosure_risk", 0.0)
                    for item in (stress.get(run_id) or {}).values()] or [0.0])
        print(f"{run_id:32s} {_fmt(values.get('afe')):>7s} {_fmt(values.get('cfe')):>7s} "
              f"{_fmt(values.get('mu')):>7s} {_fmt(peak):>7s}")

    print("\n== gates ==")
    if not gates:
        print("none yet")
    for name, verdict in gates.items():
        print(f"{name}: {'PASS' if verdict.get('passed') else 'FAIL'} "
              f"{json.dumps(verdict.get('numbers', {}), ensure_ascii=False)[:160]}")

    log_dir = directory / "logs"
    latest_log = log_dir / "pipeline_latest.log"
    print(f"\n== log tail ({latest_log}) ==")
    if latest_log.exists():
        lines = latest_log.read_text(encoding="utf-8", errors="replace").splitlines()
        print("\n".join(lines[-args.tail:]))
    else:
        print("no pipeline log yet")
    return 0


if __name__ == "__main__":
    sys.exit(main())
