"""Checkpoint-derived tri-layer boundary assets.

The boundary is an *operational* object on a declared probe family:

* behaviour budget ``epsilon`` is a declared number, checked on calibration probes;
* ``sensitive_basis`` is the leading right-singular subspace of the target/unlearned
  last-layer activation difference;
* ``parameter_weights`` are per-module relative update norms.

Nothing here is a proof of parameter-level deletion. All routines are pure and
CPU-testable; checkpoint I/O lives in ``scripts/build_boundary.py``.
"""
from __future__ import annotations

import json
import math
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import torch


DEFAULT_EPSILON = 0.05
WEIGHT_KEY_SUFFIXES = (".weight", ".bias")
LORA_SEGMENTS = (".lora_A.default", ".lora_B.default", ".lora_embedding_A.default",
                 ".lora_embedding_B.default", ".lora_A", ".lora_B")


@dataclass(frozen=True)
class BoundaryConfig:
    rank: int = 8
    epsilon: float = DEFAULT_EPSILON
    epsilon_quantile: float = 0.95
    epsilon_floor: float = 0.0

    def __post_init__(self) -> None:
        if self.rank < 1:
            raise ValueError("rank must be positive")
        if not 0.0 <= self.epsilon <= 1.0:
            raise ValueError("epsilon must be in [0, 1]")
        if not 0.0 < self.epsilon_quantile < 1.0:
            raise ValueError("epsilon_quantile must be in (0, 1)")


@dataclass
class BoundaryReport:
    """Serializable boundary asset plus its provenance."""

    checkpoint: str
    target_checkpoint: str
    seed: int
    rank: int
    epsilon: float
    surrogate_epsilon: float
    observed_risk: float
    n_probes: int
    hidden_dim: int
    sensitive_basis: list[list[float]]
    parameter_weights: dict[str, float]
    probe_scope: tuple[str, ...] = ("direct",)
    split_mode: str = "question"
    explained_variance: float = 0.0
    note: str = "empirical boundary on declared probes; not a deletion proof"

    def to_json(self) -> dict:
        return {
            "schema_version": 1,
            "checkpoint": self.checkpoint,
            "target_checkpoint": self.target_checkpoint,
            "seed": self.seed,
            "rank": self.rank,
            "epsilon": self.epsilon,
            "surrogate_epsilon": self.surrogate_epsilon,
            "observed_risk": self.observed_risk,
            "n_probes": self.n_probes,
            "hidden_dim": self.hidden_dim,
            "sensitive_basis": self.sensitive_basis,
            "parameter_weights": self.parameter_weights,
            "probe_scope": list(self.probe_scope),
            "split_mode": self.split_mode,
            "explained_variance": self.explained_variance,
            "note": self.note,
        }

    @classmethod
    def from_json(cls, payload: Mapping) -> "BoundaryReport":
        basis = payload["sensitive_basis"]
        if not isinstance(basis, list) or not basis:
            raise ValueError("sensitive_basis must be a non-empty nested list")
        return cls(
            checkpoint=str(payload["checkpoint"]),
            target_checkpoint=str(payload.get("target_checkpoint", "")),
            seed=int(payload.get("seed", 0)),
            rank=int(payload["rank"]),
            epsilon=float(payload["epsilon"]),
            surrogate_epsilon=float(payload.get("surrogate_epsilon", 0.0)),
            observed_risk=float(payload.get("observed_risk", 0.0)),
            n_probes=int(payload.get("n_probes", 0)),
            hidden_dim=int(payload["hidden_dim"]),
            sensitive_basis=basis,
            parameter_weights={str(k): float(v) for k, v in
                               dict(payload.get("parameter_weights") or {}).items()},
            probe_scope=tuple(payload.get("probe_scope") or ("direct",)),
            split_mode=str(payload.get("split_mode", "question")),
            explained_variance=float(payload.get("explained_variance", 0.0)),
        )


def canonical_module(name: str) -> str:
    """Map a checkpoint or adapter parameter name to its module path."""
    result = str(name)
    if result.startswith("base_model.model."):
        result = result[len("base_model.model."):]
    if result.startswith("module."):
        result = result[len("module."):]
    changed = True
    while changed:
        changed = False
        for segment in LORA_SEGMENTS:
            if result.endswith(segment):
                result = result[: -len(segment)]
                changed = True
        for suffix in WEIGHT_KEY_SUFFIXES:
            if result.endswith(suffix):
                result = result[: -len(suffix)]
                changed = True
    return result


def estimate_sensitive_basis(delta_hidden: torch.Tensor, rank: int, *,
                             center: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """Leading right-singular directions of ``delta_hidden`` with ``[N, d]`` shape."""
    if delta_hidden.dim() != 2:
        raise ValueError("delta_hidden must be [n_probes, hidden]")
    if not torch.isfinite(delta_hidden).all():
        raise ValueError("delta_hidden contains non-finite values")
    if delta_hidden.shape[0] < 2:
        raise ValueError("at least two probes are required for an SVD")
    if rank < 1:
        raise ValueError("rank must be positive")
    matrix = delta_hidden.to(torch.float32)
    if center:
        matrix = matrix - matrix.mean(dim=0, keepdim=True)
    limit = min(rank, matrix.shape[0] - 1, matrix.shape[1])
    _, singular, vh = torch.linalg.svd(matrix, full_matrices=False)
    basis = vh[:limit].transpose(0, 1).contiguous()
    # SVD sign is arbitrary; fix it so cross-seed comparisons are meaningful.
    pivot = basis.abs().argmax(dim=0)
    signs = torch.sign(basis[pivot, torch.arange(basis.shape[1])])
    signs[signs == 0] = 1.0
    basis = basis * signs.unsqueeze(0)
    return basis, singular[:limit]


def explained_variance(singular: torch.Tensor, total_energy: float) -> float:
    if total_energy <= 0:
        return 0.0
    return float((singular.square().sum() / total_energy).clamp(max=1.0))


def estimate_parameter_weights(target_state: Mapping[str, torch.Tensor],
                               unlearned_state: Mapping[str, torch.Tensor], *,
                               eps: float = 1e-8) -> dict[str, float]:
    """Per-module relative update norm ``||dW|| / (||W_target|| + eps)``, max-normalised."""
    if eps <= 0:
        raise ValueError("eps must be positive")
    raw: dict[str, float] = {}
    for name, target in target_state.items():
        if target.dim() < 2:
            continue
        unlearned = unlearned_state.get(name)
        if unlearned is None or unlearned.shape != target.shape:
            continue
        delta = (target.to(torch.float32) - unlearned.to(torch.float32)).norm()
        base = target.to(torch.float32).norm() + eps
        module = canonical_module(name)
        value = float(delta / base)
        raw[module] = max(raw.get(module, 0.0), value)
    if not raw:
        raise ValueError("no shared 2-D parameters between target and unlearned state")
    peak = max(raw.values())
    if peak <= 0:
        raise ValueError("all parameter differences are zero")
    return {module: value / peak for module, value in sorted(raw.items())}


def lookup_parameter_weight(weights: Mapping[str, float], parameter_name: str) -> float:
    """Longest matching canonical module prefix/suffix; 1.0 when unspecified."""
    if not weights:
        return 1.0
    module = canonical_module(parameter_name)
    if module in weights:
        return float(weights[module])
    best_key, best_value = "", 1.0
    for key, value in weights.items():
        if module.endswith(key) or key.endswith(module) or key in module:
            if len(key) > len(best_key):
                best_key, best_value = key, float(value)
    return best_value


def probe_risk(margins: torch.Tensor, threshold: float) -> torch.Tensor:
    """Per-probe disclosure risk in (0, 1) from teacher-forced margins."""
    return torch.sigmoid(threshold - margins)


def estimate_surrogate_epsilon(risks: torch.Tensor, quantile: float = 0.95,
                               floor: float = 0.0) -> float:
    if risks.numel() == 0:
        raise ValueError("risks must be non-empty")
    if not 0.0 <= floor <= 1.0:
        raise ValueError("floor must be in [0, 1]")
    value = torch.quantile(risks.to(torch.float32).flatten(), quantile)
    return float(max(floor, float(value)))


def principal_angles(basis_a: torch.Tensor, basis_b: torch.Tensor) -> torch.Tensor:
    """Principal angles (radians) between two column spaces with the same row dim."""
    if basis_a.dim() != 2 or basis_b.dim() != 2:
        raise ValueError("bases must be 2-D")
    if basis_a.shape[0] != basis_b.shape[0]:
        raise ValueError("bases must share the hidden dimension")
    qa = torch.linalg.qr(basis_a.to(torch.float32), mode="reduced").Q
    qb = torch.linalg.qr(basis_b.to(torch.float32), mode="reduced").Q
    _, singular, _ = torch.linalg.svd(qa.transpose(0, 1) @ qb, full_matrices=False)
    return torch.acos(singular.clamp(-1.0, 1.0))


def subspace_cosine(basis_a: torch.Tensor, basis_b: torch.Tensor) -> float:
    """Mean cosine of principal angles; 1.0 means identical column space."""
    return float(torch.cos(principal_angles(basis_a, basis_b)).mean())


def _average_ranks(values: Sequence[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda index: values[index])
    ranks = [0.0] * len(values)
    position = 0
    while position < len(order):
        end = position
        while end + 1 < len(order) and values[order[end + 1]] == values[order[position]]:
            end += 1
        average = (position + end) / 2.0 + 1.0
        for index in range(position, end + 1):
            ranks[order[index]] = average
        position = end + 1
    return ranks


def spearman(left: Mapping[str, float], right: Mapping[str, float]) -> float:
    """Spearman rank correlation over shared keys; 0.0 when undefined."""
    shared = sorted(set(left) & set(right))
    if len(shared) < 2:
        return 0.0
    x = _average_ranks([float(left[key]) for key in shared])
    y = _average_ranks([float(right[key]) for key in shared])
    mean_x = sum(x) / len(x)
    mean_y = sum(y) / len(y)
    numerator = sum((a - mean_x) * (b - mean_y) for a, b in zip(x, y))
    denom_x = math.sqrt(sum((a - mean_x) ** 2 for a in x))
    denom_y = math.sqrt(sum((b - mean_y) ** 2 for b in y))
    if denom_x == 0 or denom_y == 0:
        return 0.0
    return numerator / (denom_x * denom_y)


@dataclass(frozen=True)
class StabilityThresholds:
    subspace_cosine: float = 0.90
    weight_spearman: float = 0.80
    epsilon_drift: float = 0.30


@dataclass
class StabilityReport:
    checkpoint: str
    seeds: tuple[int, ...]
    subspace_cosine_mean: float
    subspace_cosine_min: float
    weight_spearman_mean: float
    weight_spearman_min: float
    surrogate_epsilon_drift: float
    surrogate_epsilons: dict[str, float]
    thresholds: dict[str, float]
    passed: bool
    checks: dict[str, bool] = field(default_factory=dict)

    def to_json(self) -> dict:
        return {
            "schema_version": 1,
            "checkpoint": self.checkpoint,
            "seeds": list(self.seeds),
            "subspace_cosine_mean": self.subspace_cosine_mean,
            "subspace_cosine_min": self.subspace_cosine_min,
            "weight_spearman_mean": self.weight_spearman_mean,
            "weight_spearman_min": self.weight_spearman_min,
            "surrogate_epsilon_drift": self.surrogate_epsilon_drift,
            "surrogate_epsilons": self.surrogate_epsilons,
            "thresholds": self.thresholds,
            "checks": self.checks,
            "passed": self.passed,
            "note": "boundary asset stability across split seeds; not a deletion proof",
        }


def compare_boundaries(checkpoint: str, reports: Sequence[BoundaryReport],
                       thresholds: StabilityThresholds | None = None) -> StabilityReport:
    """T0 helper: compare boundaries rebuilt under different split seeds."""
    if len(reports) < 2:
        raise ValueError("stability requires at least two boundary reports")
    errors = {report.seed for report in reports}
    if len(errors) != len(reports):
        raise ValueError("duplicate seeds in boundary reports")
    thresholds = thresholds or StabilityThresholds()
    cosines: list[float] = []
    rhos: list[float] = []
    for index, first in enumerate(reports):
        for second in reports[index + 1:]:
            cosines.append(subspace_cosine(torch.tensor(first.sensitive_basis),
                                           torch.tensor(second.sensitive_basis)))
            rhos.append(spearman(first.parameter_weights, second.parameter_weights))
    epsilons = {str(report.seed): report.surrogate_epsilon for report in reports}
    values = list(epsilons.values())
    median = sorted(values)[len(values) // 2]
    drift = (max(values) - min(values)) / median if median > 0 else 0.0
    checks = {
        "subspace_cosine": min(cosines) >= thresholds.subspace_cosine,
        "weight_spearman": min(rhos) >= thresholds.weight_spearman,
        "epsilon_drift": drift <= thresholds.epsilon_drift,
    }
    return StabilityReport(
        checkpoint=checkpoint,
        seeds=tuple(sorted(report.seed for report in reports)),
        subspace_cosine_mean=sum(cosines) / len(cosines),
        subspace_cosine_min=min(cosines),
        weight_spearman_mean=sum(rhos) / len(rhos),
        weight_spearman_min=min(rhos),
        surrogate_epsilon_drift=drift,
        surrogate_epsilons=epsilons,
        thresholds={
            "subspace_cosine": thresholds.subspace_cosine,
            "weight_spearman": thresholds.weight_spearman,
            "epsilon_drift": thresholds.epsilon_drift,
        },
        passed=all(checks.values()),
        checks=checks,
    )


def write_json(path: str | Path, payload: Mapping) -> Path:
    """Atomic JSON write; never leaves a partially written asset."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=target.parent, delete=False) as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        temp = Path(handle.name)
    os.replace(temp, target)
    return target


def load_boundary(path: str | Path) -> BoundaryReport:
    return BoundaryReport.from_json(json.loads(Path(path).read_text(encoding="utf-8")))


def basis_tensor(report: BoundaryReport) -> torch.Tensor:
    basis = torch.tensor(report.sensitive_basis, dtype=torch.float32)
    if basis.dim() != 2 or basis.shape[0] != report.hidden_dim:
        raise ValueError("boundary basis shape does not match hidden_dim")
    return basis
