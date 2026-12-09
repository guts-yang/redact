"""Explicit JSON inputs for proposal-specific state used by real GPU runs."""
from __future__ import annotations

import json
from pathlib import Path

from upbd_impl.contracts import BoundaryAsset, RequestSpec
from upbd_impl.runtime.paths import Paths, env


def _read_json(path: str) -> object:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_prepare_inputs(paths: Paths, *, hidden_dim: int, device):
    import torch

    stats_path = env("BOUNDARY_STATS_JSON")
    stats = _read_json(stats_path) if stats_path else {}
    basis = stats.get("representation_sensitivity")
    if basis is None:
        basis = stats.get("sensitive_basis")
    weights = stats.get("parameter_weights")
    if isinstance(weights, dict):
        weights = {str(key): float(value) for key, value in weights.items()}
    elif weights is not None:
        weights = torch.tensor(weights, dtype=torch.float32, device=device)
    epsilon = stats.get("epsilon")
    boundary = BoundaryAsset(
        checkpoint=str(paths.unlearned_model),
        probe_scope=("direct", "paraphrase", "alias", "multi-hop", "decoding"),
        representation_sensitivity=(
            torch.tensor(basis, dtype=torch.float32, device=device)
            if basis is not None else None),
        parameter_weights=weights,
        metadata={
            "stats_path": stats_path or "synthetic-default",
            "epsilon": float(epsilon) if epsilon is not None else None,
            "surrogate_epsilon": stats.get("surrogate_epsilon"),
            "split_mode": stats.get("split_mode"),
        },
    )
    extras = {
        "hidden_dim": hidden_dim,
        "benign_operator_drops": stats.get("benign_operator_drops"),
        "outside_operator_family": bool(stats.get("outside_operator_family", False)),
        "aliases": stats.get("aliases") or {},
        "allow_concession": bool(stats.get("allow_concession", False)),
    }
    allow_env = env("ALLOW_CONCESSION")
    if allow_env:
        extras["allow_concession"] = allow_env.strip().lower() in {"1", "true", "yes", "on"}
    reference_path = env("REFERENCE_HIDDEN_JSON")
    if reference_path:
        extras["reference_hidden"] = torch.tensor(
            _read_json(reference_path), dtype=torch.float32, device=device)

    requests_path = env("REQUESTS_JSON")
    raw_requests = _read_json(requests_path) if requests_path else []
    if not isinstance(raw_requests, list):
        raise ValueError("UPBD_IMPL_REQUESTS_JSON must contain a list")
    requests = tuple(
        RequestSpec(
            request_id=str(item["request_id"]),
            forget=tuple(item.get("forget", ())),
            protect=tuple(item.get("protect", ())),
            aux=tuple(item.get("aux", ())),
            risk_budget=float(item.get("risk_budget", 0.05)),
            min_utility=float(item.get("min_utility", 0.0)),
        )
        for item in raw_requests
    )
    return boundary, requests, extras


def validate_decisive_inputs(method: str, boundary: BoundaryAsset,
                             requests: tuple[RequestSpec, ...], extras: dict) -> None:
    if method == "tcr" and boundary.representation_sensitivity is None:
        raise ValueError("decisive TCR requires BOUNDARY_STATS_JSON representation_sensitivity")
    if method == "bless" and not extras.get("benign_operator_drops"):
        raise ValueError("decisive BLESS requires non-empty benign_operator_drops")
    if method == "tmot":
        reference = extras.get("reference_hidden")
        if reference is None:
            raise ValueError("decisive TMOT requires REFERENCE_HIDDEN_JSON")
        hidden_dim = extras.get("hidden_dim")
        if reference.dim() != 2 or (hidden_dim is not None and reference.shape[1] != hidden_dim):
            raise ValueError(
                f"decisive TMOT reference_hidden must be [B, hidden_dim], got {tuple(reference.shape)}")
    if method in {"stream", "crown"} and not requests:
        raise ValueError(f"decisive {method} requires REQUESTS_JSON")
