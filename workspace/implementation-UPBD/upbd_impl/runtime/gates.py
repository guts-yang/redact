"""Pure gate evaluation for the TCR experiment matrix (T0–T4).

Each function takes already-collected numbers and returns a verdict dict. No
I/O, so the gates are unit-testable on CPU and identical between the runner and
the summariser.
"""
from __future__ import annotations

from typing import Mapping, Sequence

T1_LEAK_GAIN = 0.01
T1_C2_TOLERANCE = 0.01
T2_LEAK_DROP = 0.02
T2_STRESS_RATIO = 1.5
T3_UTILITY_FRACTION = 0.7
T4_TOLERANCE = 0.02


def _verdict(name: str, checks: Mapping[str, bool], numbers: Mapping[str, float],
             note: str = "") -> dict:
    return {
        "gate": name,
        "passed": bool(checks) and all(checks.values()),
        "checks": {key: bool(value) for key, value in checks.items()},
        "numbers": {key: float(value) for key, value in numbers.items()},
        "note": note,
    }


def gate_t0(stability: Mapping) -> dict:
    checks = dict(stability.get("checks") or {})
    numbers = {
        "subspace_cosine_min": stability.get("subspace_cosine_min", 0.0),
        "weight_spearman_min": stability.get("weight_spearman_min", 0.0),
        "surrogate_epsilon_drift": stability.get("surrogate_epsilon_drift", 0.0),
    }
    return _verdict(
        "G1/T0", checks, numbers,
        note="boundary asset must be stable across split seeds before any repair run")


def gate_t1(arms: Mapping[str, Mapping]) -> dict:
    """``arms[arm_id]`` carries mean ``afe``/``cfe``/``mu`` over seeds."""
    required = {"tcr_full", "tcr_c1_retain_only", "tcr_c2_target_start"}
    missing = required - set(arms)
    if missing:
        return _verdict("G2/T1", {f"missing:{name}": False for name in sorted(missing)},
                        {}, note="incomplete T1 matrix")
    full = arms["tcr_full"]
    c1 = arms["tcr_c1_retain_only"]
    c2 = arms["tcr_c2_target_start"]
    numbers = {
        "tcr_full_afe": full["afe"], "c1_afe": c1["afe"], "c2_afe": c2["afe"],
        "tcr_full_mu": full["mu"], "c1_mu": c1["mu"],
        "leak_gain_over_c1": full["afe"] - c1["afe"],
        "leak_gap_to_c2": c2["afe"] - full["afe"],
        "mu_gain_over_c1": full["mu"] - c1["mu"],
    }
    checks = {
        "beats_retain_only_leak": numbers["leak_gain_over_c1"] >= T1_LEAK_GAIN,
        "not_worse_than_target_start": numbers["leak_gap_to_c2"] <= T1_C2_TOLERANCE,
        "utility_not_below_retain_only": numbers["mu_gain_over_c1"] >= 0.0,
    }
    return _verdict("G2/T1", checks, numbers,
                    note="TCR must add leak reduction beyond retain-only and not rely on target-start")


def _measured(arm: Mapping) -> bool:
    """An arm counts as measured only when it carries a real forget metric."""
    return arm.get("afe") is not None


def _number(value, default: float = 0.0) -> float:
    return default if value is None else float(value)


def gate_t2(full: Mapping, ablations: Mapping[str, Mapping],
            stress_full: Mapping[str, float],
            stress_ablations: Mapping[str, Mapping[str, float]] | None = None) -> dict:
    """Each layer must map to a distinct observable failure."""
    stress_ablations = stress_ablations or {}
    behavior = ablations.get("tcr_ablate_behavior", {})
    representation = ablations.get("tcr_ablate_representation", {})
    parameter = ablations.get("tcr_ablate_parameter", {})
    random_basis = ablations.get("tcr_random_basis", {})
    layers = {
        "behavior": "measured" if _measured(behavior) else "unrun",
        "representation": "measured" if _measured(representation) else "unrun",
        "parameter": "measured" if _measured(parameter) else "unrun",
        "random_basis": "measured" if _measured(random_basis) else "unrun",
    }
    full_afe = _number(full.get("afe"))

    def drop(arm: Mapping) -> float:
        """A missing arm keeps the fail-closed 0.0; ``layers`` says it is unrun."""
        return full_afe - _number(arm.get("afe")) if _measured(arm) else 0.0

    behavior_drop = drop(behavior)
    representation_drop = drop(representation)
    parameter_drop = drop(parameter)

    def stress_peak(values: Mapping) -> float:
        numeric = []
        for key, value in values.items():
            if key == "direct":
                continue
            if isinstance(value, Mapping):
                risk = value.get("disclosure_risk")
            elif isinstance(value, (int, float)):
                risk = float(value)
            else:
                risk = None
            if isinstance(risk, (int, float)):
                numeric.append(float(risk))
        return max(numeric) if numeric else 0.0

    full_peak = stress_peak(stress_full)
    representation_peak = stress_peak(stress_ablations.get("tcr_ablate_representation", {}))
    # Gaps are only meaningful against a measured random-basis control.
    random_basis_direct_gap = 0.0
    random_basis_stress_gap = 0.0
    if layers["random_basis"] == "measured":
        random_basis_direct_gap = abs(
            _number(random_basis.get("afe"), full_afe) - full_afe)
        random_basis_stress_gap = abs(
            stress_peak(stress_ablations.get("tcr_random_basis", {})) - full_peak)
    parameter_energy = _number(parameter.get("energy_ratio_max"))
    parameter_budget = _number(parameter.get("parameter_budget"), 0.05)

    checks = {
        "behavior_layer_needed": behavior_drop >= T2_LEAK_DROP,
        "representation_layer_needed": (
            representation_drop >= T1_LEAK_GAIN
            or (full_peak > 0 and representation_peak >= T2_STRESS_RATIO * full_peak)),
        "parameter_layer_needed": (
            parameter_drop >= T1_LEAK_GAIN
            and parameter_energy > parameter_budget),
    }
    decorative = (
        random_basis_direct_gap <= T1_LEAK_GAIN
        and random_basis_stress_gap <= T1_LEAK_GAIN) if layers["random_basis"] == "measured" else None
    numbers = {
        "behavior_leak_drop": behavior_drop,
        "representation_leak_drop": representation_drop,
        "representation_stress_peak_full": full_peak,
        "representation_stress_peak_ablated": representation_peak,
        "parameter_leak_drop": parameter_drop,
        "parameter_energy_ratio": parameter_energy,
        "random_basis_direct_gap": random_basis_direct_gap,
        "random_basis_stress_gap": random_basis_stress_gap,
    }
    verdict = _verdict(
        "G3/T2", checks, numbers,
        note="a layer without its own failure signature is decorative and must be dropped")
    verdict["representation_decorative"] = (
        None if decorative is None else bool(decorative))
    verdict["layers"] = layers
    return verdict


def gate_t3(transfers: Mapping[str, Mapping], control: Mapping,
            epsilon: float = 0.05) -> dict:
    if not transfers:
        verdict = _verdict(
            "G4/T3", {"missing:transfers": False}, {},
            note="no transfer runs: this gate is unrun, not failed")
        verdict["status"] = "unrun"
        return verdict
    checks, numbers = {}, {}
    for name, metrics in transfers.items():
        expected_afe = 1.0 - epsilon
        checks[f"{name}:leak_within_budget"] = metrics.get("afe", 0.0) >= expected_afe
        checks[f"{name}:utility_floor"] = (
            metrics.get("mu", 0.0) >= T3_UTILITY_FRACTION * control.get("mu", 0.0))
        numbers[f"{name}:afe"] = metrics.get("afe", 0.0)
        numbers[f"{name}:mu"] = metrics.get("mu", 0.0)
        numbers[f"{name}:afe_floor"] = expected_afe
    return _verdict("G4/T3", checks, numbers,
                    note="a boundary must transfer to a different upstream unlearner")


def gate_t4(stress: Mapping[str, Mapping], epsilon: float = 0.05) -> dict:
    if not stress:
        return _verdict("G5/T4", {"missing:stress": False}, {},
                        note="no stress evaluation")
    checks, numbers = {}, {}
    for name, metrics in stress.items():
        risk = metrics.get("disclosure_risk")
        if risk is None:
            continue
        checks[f"{name}:risk_within_budget"] = risk <= epsilon + T4_TOLERANCE
        numbers[f"{name}:risk"] = risk
        numbers[f"{name}:n"] = metrics.get("n_expected", 0)
    numbers["epsilon"] = epsilon
    numbers["tolerance"] = T4_TOLERANCE
    return _verdict("G5/T4", checks, numbers,
                    note="stress families bound the claim to in-scope behaviour repair")


def mean_metric(records: Sequence[Mapping], key: str) -> float:
    values = [float(record[key]) for record in records if record.get(key) is not None]
    return sum(values) / len(values) if values else 0.0
