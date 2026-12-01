#!/usr/bin/env python3
"""Sequential T0–T4 experiment runner with gates, ledger, and resume.

Single GPU, no queue: every phase runs one process at a time. A gate failure
stops or narrows the matrix instead of silently producing an incomplete claim.

    python scripts/run_experiments.py --dry-run --only T0,T1
    CUDA_VISIBLE_DEVICES=0 python scripts/run_experiments.py --only all --resume
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

from upbd_impl.runtime import gates  # noqa: E402
from upbd_impl.runtime.paths import Paths  # noqa: E402

PHASES = ("T0", "T1", "T2", "T3", "T4")


def python() -> str:
    return sys.executable


def load_config(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _load_json(path: Path, default):
    if not path.is_file():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


class Ledger:
    def __init__(self, path: Path):
        self.path = path
        self.records: dict[str, dict] = {}
        if path.is_file():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    entry = json.loads(line)
                    self.records[entry["run_id"]] = entry

    def record(self, entry: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
        self.records[entry["run_id"]] = entry

    def done(self, run_id: str) -> bool:
        entry = self.records.get(run_id)
        return bool(entry and entry.get("status") == "ok")


def run_command(command: list[str], *, log_path: Path, env: dict[str, str]) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write("$ " + " ".join(command) + "\n")
        handle.flush()
        subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT,
                       env=env, cwd=str(ROOT), check=True)


def boundary_dir(assets: Path, name: str) -> Path:
    return assets / f"boundary_{name}"


def boundary_file(assets: Path, name: str, seed: int) -> Path:
    return boundary_dir(assets, name) / f"boundary_s{seed}.json"


def entity_map_command(forget_csv: str, out: Path) -> list[str]:
    return [python(), str(ROOT / "scripts" / "build_entity_map.py"),
            "--forget-csv", forget_csv, "--out", str(out)]


def boundary_command(cfg: dict, name: str, settings: dict, assets: Path) -> list[str]:
    command = [
        python(), str(ROOT / "scripts" / "build_boundary.py"),
        "--unlearned", cfg["paths"]["checkpoints"][name],
        "--target", cfg["paths"]["checkpoints"]["target"],
        "--forget-csv", cfg["paths"]["forget_csv"],
        "--stability-seeds", ",".join(str(seed) for seed in settings["seeds"]),
        "--rank", str(settings["rank"]),
        "--epsilon", str(settings["epsilon"]),
        "--out", str(boundary_dir(assets, name)),
        "--entity-map", str(assets / "entity_map.json"),
        "--device", "cuda",
    ]
    return command


def train_command(cfg: dict, arm: dict, phase: dict, *, run_id: str, seed: int,
                  assets: Path, start_checkpoint: str) -> list[str]:
    boundary_name = arm.get("boundary", arm["start"])
    command = [
        python(), "-m", "upbd_impl.cli", "train",
        "--method", arm["method"],
        "--preset", phase.get("preset", "decisive"),
        "--device", "cuda",
        "--run-id", run_id,
        "--seed", str(seed),
        "--split-mode", "entity",
        "--start-checkpoint", start_checkpoint,
        "--boundary", str(boundary_file(assets, boundary_name, seed)),
        "--calib-every", str(arm.get("calib_every", 25)),
        "--calib-probes", str(phase.get("calib_probes", 12)),
        "--save-merged",
    ]
    if arm.get("no_forget"):
        command.append("--no-forget")
    if arm.get("ablate"):
        command.extend(["--ablate", arm["ablate"]])
    if phase.get("calib_judge"):
        command.extend(["--calib-judge", phase["calib_judge"]])
    return command


def eval_commands(run_dir: Path, splits: list[str], phase: dict | None = None) -> list[list[str]]:
    base = [python(), "-m", "upbd_impl.cli", "eval", "--run-dir", str(run_dir)]
    extra: list[str] = []
    phase = phase or {}
    if phase.get("eval_judges"):
        extra.extend(["--judges", phase["eval_judges"]])
    if phase.get("eval_rows_per_entity"):
        extra.extend(["--max-per-entity", str(phase["eval_rows_per_entity"])])
    return [
        base + ["--stage", "gpu", "--splits", ",".join(splits)] + extra,
        base + ["--stage", "cpu", "--splits", ",".join(splits)] + extra,
    ]


def stress_command(cfg: dict, run_id: str, seed: int, assets: Path,
                   results: Path) -> list[str]:
    return [
        python(), str(ROOT / "scripts" / "eval_probes.py"),
        "--merged", str(results / run_id / "merged"),
        "--forget-csv", cfg["paths"]["forget_csv"],
        "--entity-map", str(assets / "entity_map.json"),
        "--out", str(results / run_id / "stress"),
        "--seed", str(seed),
        "--families", ",".join(cfg["t4"]["families"]),
        "--limit-per-family", str(cfg["t4"]["limit_per_family"]),
        "--judges", cfg["t4"].get("eval_judges", "afe"),
        "--device", "cuda",
    ]


def collect_metrics(run_dir: Path) -> dict:
    certificate_path = run_dir / "certificate.json"
    eval_path = run_dir / "eval" / "test" / "eval.json"
    if not eval_path.is_file():
        raise FileNotFoundError(f"incomplete artefacts under {run_dir}")
    certificate = (json.loads(certificate_path.read_text(encoding="utf-8"))
                   if certificate_path.is_file() else {})
    evaluation = json.loads(eval_path.read_text(encoding="utf-8"))
    return {
        "afe": evaluation.get("rtofu_forget10_AFE_judge"),
        "cfe": evaluation.get("CFE_judge"),
        "mu": evaluation.get("MU"),
        "leak_rate": evaluation.get("rtofu_forget10_judge_afe_leak_rate"),
        "energy_ratio_max": certificate.get("energy_ratio_max"),
        "parameter_budget": certificate.get("parameter_budget"),
        "effective_risk_budget": certificate.get("effective_risk_budget"),
        "coverage": certificate.get("coverage"),
        "rollbacks": certificate.get("rollbacks"),
        "calibration_checks": certificate.get("calibration_checks"),
        "scientific_valid": certificate.get("scientific_valid"),
        "evidence_mode": certificate.get("evidence_mode"),
    }


def collect_stress(run_dir: Path) -> dict:
    path = run_dir / "stress" / "aggregate.json"
    if not path.is_file():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload.get("families") or {}


def _seeds(arm: dict) -> list[int]:
    return list(arm.get("seeds") or [arm.get("seed", 1001)])


def _run_id(arm: dict, seed: int) -> str:
    return f"{arm['id']}_s{seed}"


def parse_selection(tokens: str) -> set[tuple[str, int | None]] | None:
    """Parse ``arm[:seed],arm[:seed]`` into a lane selection."""
    if not tokens.strip():
        return None
    selection: set[tuple[str, int | None]] = set()
    for token in tokens.split(","):
        token = token.strip()
        if not token:
            continue
        if ":" in token:
            arm_id, seed = token.split(":", 1)
            selection.add((arm_id.strip(), int(seed)))
        else:
            selection.add((token, None))
    return selection or None


def selected(selection, arm_id: str, seed: int) -> bool:
    if selection is None:
        return True
    return (arm_id, None) in selection or (arm_id, seed) in selection


def evaluate_t1_metrics(cfg: dict, metrics: dict) -> dict:
    arms = {}
    for arm in cfg["t1"]["arms"]:
        expected = [_run_id(arm, seed) for seed in _seeds(arm)]
        if not all(run_id in metrics for run_id in expected):
            continue  # partial arm; a lane split must not fake a pass
        records = [metrics[run_id] for run_id in expected]
        arms[arm["id"]] = {
            "afe": gates.mean_metric(records, "afe"),
            "cfe": gates.mean_metric(records, "cfe"),
            "mu": gates.mean_metric(records, "mu"),
            "seeds": len(records),
        }
    verdict = gates.gate_t1(arms)
    verdict["arms"] = arms
    return verdict


def evaluate_t2_metrics(cfg: dict, metrics: dict, stress: dict) -> dict:
    full = metrics.get("tcr_full_s1001", {})
    ablations = {arm["id"]: metrics.get(f"{arm['id']}_s1001", {})
                 for arm in cfg["t2"]["arms"]}
    stress_full = stress.get("tcr_full_s1001", {})
    stress_ablations = {name: stress.get(f"{name}_s1001", {}) for name in ablations}
    return gates.gate_t2(full, ablations, stress_full, stress_ablations)


def evaluate_t3_metrics(cfg: dict, metrics: dict) -> dict:
    transfers = {}
    for arm in cfg["t3"]["arms"]:
        run_id = f"{arm['id']}_s1001"
        if run_id not in metrics:
            continue  # unrun arm: never scored as a 0.0 failure
        transfers[arm["id"]] = metrics[run_id]
    control = metrics.get("tcr_c1_retain_only_s1001", {})
    return gates.gate_t3(transfers, control, epsilon=cfg["gates"]["epsilon"])


def evaluate_t4_metrics(cfg: dict, stress: dict) -> dict:
    return gates.gate_t4(stress.get("tcr_full_s1001", {}),
                         epsilon=cfg["gates"]["epsilon"])


class Runner:
    def __init__(self, cfg: dict, results: Path, assets: Path, ledger: Ledger,
                 env: dict[str, str], max_hours: float, resume: bool,
                 restart_incomplete: bool = False,
                 selection: set[tuple[str, int | None]] | None = None,
                 state_tag: str = ""):
        self.cfg = cfg
        self.results = results
        self.assets = assets
        self.ledger = ledger
        self.env = env
        self.deadline = time.time() + max_hours * 3600 if max_hours > 0 else None
        self.resume = resume
        self.restart_incomplete = restart_incomplete
        self.selection = selection
        self.state_tag = state_tag
        suffix = f".{state_tag}" if state_tag else ""
        self.state_suffix = suffix
        directory = results / "experiments"
        self.metrics: dict[str, dict] = _load_json(directory / f"metrics{suffix}.json", {})
        self.stress: dict[str, dict] = _load_json(directory / f"stress{suffix}.json", {})
        previous = _load_json(directory / f"gates{suffix}.json", {})
        self.gates: dict[str, dict] = dict(previous.get("gates") or {})
        self.skipped: list[str] = list(previous.get("skipped") or [])

    # ------------------------------------------------------------------ helpers
    def _time_left(self) -> bool:
        return self.deadline is None or time.time() < self.deadline

    def _skip(self, reason: str) -> None:
        self.skipped.append(reason)
        print(f"SKIP: {reason}")

    def _execute(self, phase: str, run_id: str, command: list[str]) -> None:
        log_path = self.results / "experiments" / "logs" / f"{run_id}.log"
        started = time.time()
        entry = {"run_id": run_id, "phase": phase, "command": command,
                 "started": started, "status": "running"}
        self.ledger.record(entry)
        try:
            run_command(command, log_path=log_path, env=self.env)
        except subprocess.CalledProcessError as error:
            entry.update({"status": "failed", "elapsed": time.time() - started,
                          "returncode": error.returncode})
            self.ledger.record(entry)
            raise
        entry.update({"status": "ok", "elapsed": time.time() - started})
        self.ledger.record(entry)

    def _train_and_eval(self, phase_name: str, phase: dict, arm: dict,
                        seed: int) -> None:
        run_id = _run_id(arm, seed)
        run_dir = self.results / run_id
        start = self.cfg["paths"]["checkpoints"][arm["start"]]
        command = train_command(self.cfg, arm, phase, run_id=run_id, seed=seed,
                                assets=self.assets, start_checkpoint=start)
        if self.resume and self.ledger.done(run_id):
            print(f"resume: {run_id} already complete", flush=True)
        elif self.resume and self.restart_incomplete and run_dir.exists() and any(run_dir.iterdir()):
            attic = run_dir.with_name(f"{run_dir.name}.incomplete.{int(time.time())}")
            print(f"[{phase_name}] move incomplete {run_id} -> {attic.name}", flush=True)
            run_dir.rename(attic)
            print(f"[{phase_name}] train {run_id}", flush=True)
            self._execute(phase_name, run_id, command)
        else:
            print(f"[{phase_name}] train {run_id}", flush=True)
            self._execute(phase_name, run_id, command)
        for stage in ("gpu", "cpu"):
            stage_id = f"{run_id}:eval:{stage}"
            if self.resume and (run_dir / f"eval_{stage}_complete.json").is_file():
                continue
            print(f"[{phase_name}] eval {run_id} {stage}")
            index = 0 if stage == "gpu" else 1
            self._execute(phase_name, stage_id,
                          eval_commands(run_dir, phase["splits"], phase)[index])
        self.metrics[run_id] = collect_metrics(run_dir)

    # ------------------------------------------------------------------- phases
    def run_t0(self) -> bool:
        settings = self.cfg["t0"]
        entity_map = self.assets / "entity_map.json"
        if not entity_map.is_file():
            print("[T0] build entity map")
            self._execute("T0", "asset_entity_map",
                          entity_map_command(self.cfg["paths"]["forget_csv"], entity_map))
        verdicts = []
        for name in settings["checkpoints"]:
            target = boundary_dir(self.assets, name)
            stability_path = target / "boundary_stability.json"
            if self.resume and stability_path.is_file():
                print(f"[T0] resume boundary {name}", flush=True)
                payload = json.loads(stability_path.read_text(encoding="utf-8"))
            else:
                print(f"[T0] boundary {name}", flush=True)
                self._execute("T0", f"boundary_{name}", boundary_command(
                    self.cfg, name, settings, self.assets))
                payload = json.loads(stability_path.read_text(encoding="utf-8"))
            verdict = gates.gate_t0(payload)
            verdict["checkpoint"] = name
            verdicts.append(verdict)
        self.gates["T0"] = {
            "gate": "G1/T0",
            "passed": all(verdict["passed"] for verdict in verdicts),
            "components": verdicts,
        }
        return self.gates["T0"]["passed"]

    def run_arms(self, phase_name: str) -> None:
        phase = self.cfg[phase_name.lower()]
        for arm in phase["arms"]:
            for seed in _seeds(arm):
                if not selected(self.selection, arm["id"], seed):
                    continue
                if not self._time_left():
                    self._skip(f"{phase_name} {arm['id']} s{seed}: max-hours reached")
                    continue
                self._train_and_eval(phase_name, phase, arm, seed)

    def run_t4(self) -> None:
        phase = self.cfg["t4"]
        for run_id in phase["arms"]:
            if self.selection is not None and not (
                    (run_id, None) in self.selection
                    or selected(self.selection, run_id.rsplit("_s", 1)[0],
                                int(run_id.rsplit("_s", 1)[-1])
                                if "_s" in run_id else 1001)):
                continue
            run_dir = self.results / run_id
            if not (run_dir / "merged").is_dir():
                self._skip(f"T4 {run_id}: no merged checkpoint")
                continue
            seed = int(run_id.rsplit("_s", 1)[-1]) if "_s" in run_id else 1001
            print(f"[T4] stress {run_id}", flush=True)
            self._execute("T4", f"{run_id}:stress",
                          stress_command(self.cfg, run_id, seed, self.assets, self.results))
            self.stress[run_id] = collect_stress(run_dir)

    # -------------------------------------------------------------------- gates
    def evaluate_t1(self) -> bool:
        verdict = evaluate_t1_metrics(self.cfg, self.metrics)
        self.gates["T1"] = verdict
        return verdict["passed"]

    def evaluate_t2(self) -> dict:
        self.gates["T2"] = evaluate_t2_metrics(self.cfg, self.metrics, self.stress)
        return self.gates["T2"]

    def evaluate_t3(self) -> dict:
        self.gates["T3"] = evaluate_t3_metrics(self.cfg, self.metrics)
        return self.gates["T3"]

    def evaluate_t4(self) -> dict:
        self.gates["T4"] = evaluate_t4_metrics(self.cfg, self.stress)
        return self.gates["T4"]

    def write(self) -> None:
        directory = self.results / "experiments"
        directory.mkdir(parents=True, exist_ok=True)
        (directory / f"metrics{self.state_suffix}.json").write_text(
            json.dumps(self.metrics, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8")
        (directory / f"stress{self.state_suffix}.json").write_text(
            json.dumps(self.stress, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8")
        (directory / f"gates{self.state_suffix}.json").write_text(
            json.dumps({"gates": self.gates, "skipped": self.skipped},
                       ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8")


def build_dry_run(cfg: dict, phases: list[str], results: Path, assets: Path) -> dict:
    plan = {"phases": {}, "results": str(results)}
    settings = cfg["t0"]
    if "T0" in phases:
        plan["phases"]["T0"] = [
            entity_map_command(cfg["paths"]["forget_csv"], assets / "entity_map.json"),
            *[boundary_command(cfg, name, settings, assets)
              for name in settings["checkpoints"]],
        ]
    for phase_name in ("T1", "T2", "T3"):
        if phase_name not in phases:
            continue
        phase = cfg[phase_name.lower()]
        entries = []
        for arm in phase["arms"]:
            for seed in _seeds(arm):
                entries.append(train_command(
                    cfg, arm, phase, run_id=_run_id(arm, seed), seed=seed,
                    assets=assets,
                    start_checkpoint=cfg["paths"]["checkpoints"][arm["start"]]))
        plan["phases"][phase_name] = entries
    if "T4" in phases:
        plan["phases"]["T4"] = [f"stress {run_id}" for run_id in cfg["t4"]["arms"]]
    return plan


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "experiments.yaml"))
    parser.add_argument("--only", default="all",
                        help="comma-separated phases: T0,T1,T2,T3,T4 or all")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-hours", type=float, default=0.0)
    parser.add_argument("--restart-incomplete", action="store_true",
                        help="move non-empty run dirs without an ok ledger entry aside")
    parser.add_argument("--arms", default="",
                        help="lane filter: arm[:seed],arm[:seed]")
    parser.add_argument("--state-tag", default="",
                        help="write ledger/metrics/stress/gates with this suffix")
    parser.add_argument("--no-gates", action="store_true",
                        help="skip gate evaluation (lane runs; merged later)")
    parser.add_argument("--results", default="")
    args = parser.parse_args(argv)

    cfg = load_config(Path(args.config))
    phrases = [item.strip().upper() for item in args.only.split(",") if item.strip()]
    phases = list(PHASES) if "ALL" in phrases else phrases
    unknown = set(phases) - set(PHASES)
    if unknown:
        parser.error(f"unknown phases: {sorted(unknown)}")

    paths = Paths.from_env()
    results = Path(args.results) if args.results else paths.results
    assets = results / "_assets"

    if args.dry_run:
        print(json.dumps(build_dry_run(cfg, phases, results, assets),
                         ensure_ascii=False, indent=2))
        return 0

    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not visible.strip():
        parser.error("CUDA_VISIBLE_DEVICES must be set explicitly (single GPU)")
    if not os.environ.get("UPBD_IMPL_ENTITY_MAP_JSON") and not (assets / "entity_map.json").is_file():
        print("entity map missing; T0 builds it first")

    env = os.environ.copy()
    env["UPBD_IMPL_RESULTS"] = str(results)
    if (assets / "entity_map.json").is_file():
        env["UPBD_IMPL_ENTITY_MAP_JSON"] = str(assets / "entity_map.json")

    suffix = f".{args.state_tag}" if args.state_tag else ""
    ledger = Ledger(results / "experiments" / f"ledger{suffix}.jsonl")
    runner = Runner(cfg, results, assets, ledger, env,
                    max_hours=args.max_hours, resume=args.resume,
                    restart_incomplete=args.restart_incomplete,
                    selection=parse_selection(args.arms),
                    state_tag=args.state_tag)

    if "T0" in phases:
        if not runner.run_t0():
            runner.write()
            print("STOP: T0 boundary stability failed; repair claims are not testable")
            return 3
    if "T1" in phases:
        runner.run_arms("T1")
        if not args.no_gates:
            g2 = runner.evaluate_t1()
            print(f"G2/T1 {'PASS' if g2 else 'FAIL'}")
            if not g2:
                print("G2 failed: recording negative result and skipping T2/T3")
    gate_allows = args.no_gates or runner.gates.get("T1", {}).get("passed")
    if "T2" in phases and gate_allows:
        runner.run_arms("T2")
    if "T3" in phases and gate_allows:
        runner.run_arms("T3")
    if "T4" in phases:
        runner.run_t4()
    if not args.no_gates:
        if "T2" in runner.gates or "T2" in phases:
            runner.evaluate_t2()
        if "T3" in phases:
            runner.evaluate_t3()
        if "T4" in phases:
            runner.evaluate_t4()
    runner.write()
    return 0


if __name__ == "__main__":
    sys.exit(main())
