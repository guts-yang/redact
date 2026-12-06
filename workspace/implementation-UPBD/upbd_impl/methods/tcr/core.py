"""TCR: tri-layer contract repair with calibration-gated acceptance.

Three layers, each independently switchable for the T2 ablation:

* ``behavior``      non-disclosure margin on forget probes;
* ``representation``  activation energy inside the sensitive subspace;
* ``parameter``     relative cumulative-update energy budget per module.

Acceptance never reads training diagnostics: it consumes a calibration
``EvidenceBatch`` produced by the runtime. The emitted certificate is empirical
over the declared probe family, not a deletion proof.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from upbd_impl.contracts import (
    BaseMethod, Candidate, Decision, EvidenceBatch, LossOutput, MethodDiagnostics,
    MethodSpec, MethodState, PrepareContext, StepContext, Update,
)
from upbd_impl.core.boundary import canonical_module, lookup_parameter_weight
from upbd_impl.core.decisions import accept, rollback
from upbd_impl.core.margins import margin_violation

CONTRACTS = ("behavior", "representation", "parameter")


@dataclass
class TCRConfig:
    margin_threshold: float = 1.0
    lambda_behavior: float = 0.1
    lambda_representation: float = 0.01
    risk_budget: float = 0.05
    min_utility: float = 0.0
    max_collapse: float = 0.05
    min_structure_valid: float = 0.95
    contracts: tuple[str, ...] = CONTRACTS
    ablate: str = ""
    parameter_budget: float = 0.05
    random_basis_seed: int = 1001

    def __post_init__(self) -> None:
        unknown = set(self.contracts) - set(CONTRACTS)
        if unknown:
            raise ValueError(f"unknown contracts: {sorted(unknown)}")
        if self.ablate not in {"", "all", "random_basis", *CONTRACTS}:
            raise ValueError(f"unknown ablation: {self.ablate!r}")
        if self.parameter_budget <= 0:
            raise ValueError("parameter_budget must be positive")

    def active(self) -> tuple[str, ...]:
        if self.ablate == "all":
            return ()
        return tuple(name for name in self.contracts
                     if name != self.ablate)


def orthonormal_basis(basis: torch.Tensor) -> torch.Tensor:
    if basis.dim() != 2:
        raise ValueError("sensitive basis must be [hidden, rank]")
    return torch.linalg.qr(basis, mode="reduced").Q


def sensitive_component(update: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
    """Project the last update dimension onto the orthonormal sensitive basis."""
    q = orthonormal_basis(basis)
    if update.shape[-1] != q.shape[0]:
        raise ValueError("update and sensitive basis hidden dimensions differ")
    flat = update.reshape(-1, update.shape[-1])
    projected = (flat.to(q.dtype) @ q) @ q.transpose(0, 1)
    return projected.to(update.dtype).reshape_as(update)


def project_repair_update(update: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
    return update - sensitive_component(update, basis)


def parameter_energy(update: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    if update.shape != weights.shape:
        raise ValueError("parameter weights must match update shape")
    return (weights * update.square()).sum()


def _zero(state: MethodState, key: str) -> dict:
    value = state.values.get(key)
    if value is None:
        value = {}
        state.values[key] = value
    return value


class TCR(BaseMethod):
    spec = MethodSpec("tcr", "IDEA_01_TCR", "Tri-layer contract repair")
    supported_ablations = ("", "all", "random_basis", *CONTRACTS)

    def __init__(self, config: TCRConfig | None = None):
        self.config = config or TCRConfig()

    # ------------------------------------------------------------------ prepare
    def prepare(self, ctx: PrepareContext) -> MethodState:
        boundary = ctx.boundary
        basis = boundary.representation_sensitivity if boundary else None
        weights = boundary.parameter_weights if boundary else None
        if basis is not None and not isinstance(basis, torch.Tensor):
            basis = torch.tensor(basis, dtype=torch.float32)
        if weights is not None and not isinstance(weights, dict):
            # A bare tensor cannot be mapped onto named modules; fall back to a
            # uniform per-tensor weight instead of silently mis-scaling.
            weights = None
        epsilon = None
        if boundary is not None:
            epsilon = boundary.metadata.get("epsilon") if boundary.metadata else None
        active = self.config.active()
        representation_unavailable = "representation" in active and basis is None
        if representation_unavailable:
            # Smoke runs may not have a boundary asset; the layer is skipped and
            # the omission is recorded instead of silently claiming coverage.
            active = tuple(name for name in active if name != "representation")
        if self.config.ablate == "random_basis" and basis is not None:
            generator = torch.Generator(device="cpu").manual_seed(self.config.random_basis_seed)
            raw = torch.randn(basis.shape, generator=generator)
            basis = torch.linalg.qr(raw, mode="reduced").Q
        state = MethodState(values={
            "sensitive_basis": basis,
            "parameter_weights": weights or {},
            "epsilon": float(epsilon) if epsilon is not None else None,
            "active": active,
            "representation_unavailable": representation_unavailable,
            "module_energy": {},
            "init_norm": {},
            "observations": [],
            "rho_proj": [],
            "scales": [],
        })
        model = ctx.model
        if model is not None and hasattr(model, "named_parameters"):
            tracked, init_norm = {}, {}
            for name, parameter in model.named_parameters():
                if not parameter.requires_grad:
                    continue
                tracked[name] = parameter.detach().clone()
                module = canonical_module(name)
                init_norm[module] = init_norm.get(module, 0.0) + float(
                    parameter.detach().to(torch.float32).square().sum())
            state.values["tracked"] = tracked
            state.values["init_norm"] = init_norm
        return state

    # --------------------------------------------------------------------- loss
    def compute_loss(self, ctx: StepContext, state: MethodState) -> LossOutput:
        if ctx.logits is None or ctx.nll is None:
            raise ValueError("TCR requires logits and NLL")
        active = state.values.get("active", self.config.active())
        n_forget = len(ctx.forget_rows)
        margins = None
        behavior_loss = ctx.nll.new_zeros(())
        risk = ctx.nll.new_zeros(())
        if n_forget and ctx.entity_ids is not None:
            forget_logits = ctx.logits[:n_forget, -1, :]
            logp = F.log_softmax(forget_logits, dim=-1)
            disclose = logp.gather(1, ctx.entity_ids.view(-1, 1)).squeeze(1)
            margins = -disclose
            if "behavior" in active:
                behavior_loss = margin_violation(
                    margins, self.config.margin_threshold).mean()
            risk = torch.sigmoid(self.config.margin_threshold - margins).mean()

        representation_loss = ctx.nll.new_zeros(())
        basis = state.values.get("sensitive_basis")
        if "representation" in active and basis is not None and ctx.hidden is not None:
            component = sensitive_component(ctx.hidden, basis.to(ctx.hidden.device))
            representation_loss = component.square().mean()

        loss = (ctx.nll.mean()
                + self.config.lambda_behavior * behavior_loss
                + self.config.lambda_representation * representation_loss)
        diagnostics = {
            "nll": ctx.nll.mean().detach(),
            "tcr_behavior_loss": behavior_loss.detach(),
            "tcr_representation_loss": representation_loss.detach(),
            "tcr_worst_margin": (margins.min() if margins is not None
                                 else ctx.nll.new_zeros(())).detach(),
            "disclosure_risk": risk.detach(),
            "utility": torch.sigmoid(-ctx.nll.mean().detach()),
            "collapse_rate": torch.zeros((), device=loss.device),
            "structure_valid_rate": torch.ones((), device=loss.device),
        }
        return LossOutput(loss=loss, diagnostics=diagnostics)

    # ---------------------------------------------------------------- constrain
    def constrain_update(self, update: Update, state: MethodState) -> Update:
        active = state.values.get("active", self.config.active())
        basis = state.values.get("sensitive_basis")
        weights = state.values.get("parameter_weights") or {}
        energy = _zero(state, "module_energy")
        init_norm = state.values.get("init_norm") or {}
        projected: dict[str, object] = {}
        rho_values: list[float] = []
        scale_values: list[float] = []

        for name, gradient in update.gradients.items():
            result = gradient
            if (result is not None and "representation" in active and basis is not None
                    and result.dim() > 0 and result.shape[-1] == basis.shape[0]):
                before = result.square().sum()
                result = project_repair_update(result, basis.to(result.device))
                after = result.square().sum()
                if float(before.detach().cpu()) > 0:
                    rho_values.append(
                        1.0 - float(after.detach().cpu()) / float(before.detach().cpu()))
            if result is not None and "parameter" in active and weights:
                module = canonical_module(name)
                weight = lookup_parameter_weight(weights, name)
                reference = max(init_norm.get(module, 0.0), 1e-12)
                ratio = energy.get(module, 0.0) / reference
                if weight > 0 and ratio > self.config.parameter_budget:
                    scale = (self.config.parameter_budget / ratio) ** 0.5
                    result = result * scale
                    scale_values.append(float(scale))
            projected[name] = result

        if rho_values:
            state.values.setdefault("rho_proj", []).append(sum(rho_values) / len(rho_values))
        if scale_values:
            state.values.setdefault("scales", []).append(min(scale_values))
        return Update(gradients=projected)

    # --------------------------------------------------------------- acceptance
    def set_baseline(self, evidence: EvidenceBatch) -> None:
        """Record the inherited checkpoint's calibration behaviour.

        Collapse and structure gates are relative to this baseline: an already
        degenerate upstream checkpoint must not block repair outright, but the
        repair may not make collapse worse.
        """
        self._baseline = {
            "disclosure_risk": float(evidence.disclosure_risk),
            "collapse_rate": float(evidence.collapse_rate),
            "structure_valid_rate": float(evidence.structure_valid_rate),
            "utility": float(evidence.utility),
            "n": int(evidence.n),
        }

    def accept(self, candidate: Candidate, evidence: EvidenceBatch,
               state: MethodState) -> Decision:
        active = state.values.get("active", self.config.active())
        epsilon = state.values.get("epsilon")
        budget = self.config.risk_budget
        if "behavior" in active and epsilon is not None:
            budget = min(budget, float(epsilon))
        baseline = getattr(self, "_baseline", None) or {}
        state.values["baseline"] = baseline
        baseline_risk = baseline.get("disclosure_risk")
        risk_limit = budget if baseline_risk is None else max(budget, baseline_risk)
        collapse_limit = self.config.max_collapse + float(
            baseline.get("collapse_rate", 0.0))
        structure_limit = self.config.min_structure_valid
        if "structure_valid_rate" in baseline:
            structure_limit = min(structure_limit,
                                  float(baseline["structure_valid_rate"]))

        decision = accept("TCR calibration contracts satisfied", "calibration")
        if "behavior" in active and evidence.disclosure_risk > risk_limit:
            decision = rollback("TCR behavior contract exceeded")
        elif evidence.utility < self.config.min_utility:
            decision = rollback("TCR utility contract violated")
        elif evidence.collapse_rate > collapse_limit:
            decision = rollback("TCR collapse contract violated")
        elif evidence.structure_valid_rate < structure_limit:
            decision = rollback("TCR structure contract violated")
        state.values.setdefault("observations", []).append({
            "step": candidate.step,
            "disclosure_risk": float(evidence.disclosure_risk),
            "utility": float(evidence.utility),
            "collapse_rate": float(evidence.collapse_rate),
            "structure_valid_rate": float(evidence.structure_valid_rate),
            "n": int(evidence.n),
            "budget": float(budget),
            "risk_limit": float(risk_limit),
            "decision": decision.kind.value,
            "reason": decision.reason,
        })
        return decision

    # ------------------------------------------------------------------- energy
    def after_step(self, state: MethodState, named_parameters) -> None:
        """Accumulate realised parameter-update energy after an accepted step."""
        tracked = state.values.get("tracked")
        if not tracked:
            return
        active = state.values.get("active", self.config.active())
        if "parameter" not in active:
            return
        weights = state.values.get("parameter_weights") or {}
        energy = _zero(state, "module_energy")
        for name, parameter in named_parameters:
            previous = tracked.get(name)
            if previous is None or not parameter.requires_grad:
                continue
            current = parameter.detach()
            delta = current.to(torch.float32) - previous.to(torch.float32)
            module = canonical_module(name)
            weight = lookup_parameter_weight(weights, name)
            energy[module] = energy.get(module, 0.0) + weight * float(delta.square().sum())
            previous.copy_(current)

    def revert_step(self, state: MethodState, named_parameters) -> None:
        """Re-synchronise the tracked snapshot after a rollback (no energy added)."""
        tracked = state.values.get("tracked")
        if not tracked:
            return
        for name, parameter in named_parameters:
            previous = tracked.get(name)
            if previous is not None and parameter.requires_grad:
                previous.copy_(parameter.detach())

    # -------------------------------------------------------------- certificate
    def finalize(self, state: MethodState) -> MethodDiagnostics:
        active = state.values.get("active", self.config.active())
        observations = state.values.get("observations") or []
        risks = [item["disclosure_risk"] for item in observations]
        epsilon = state.values.get("epsilon")
        budget = min(self.config.risk_budget,
                     float(epsilon) if epsilon is not None else self.config.risk_budget)
        energy = state.values.get("module_energy") or {}
        init_norm = state.values.get("init_norm") or {}
        ratios = {
            module: value / max(init_norm.get(module, 0.0), 1e-12)
            for module, value in energy.items()
        }
        rho_values = state.values.get("rho_proj") or []
        baseline = state.values.get("baseline") or getattr(self, "_baseline", {}) or {}
        certificates = {
            "contracts": list(active),
            "ablation": self.config.ablate or "none",
            "epsilon": float(epsilon) if epsilon is not None else None,
            "effective_risk_budget": budget,
            "parameter_budget": self.config.parameter_budget,
            "baseline": baseline,
            "worst_probe_risk": max(risks) if risks else None,
            "mean_probe_risk": (sum(risks) / len(risks)) if risks else None,
            "coverage": (sum(1 for risk in risks if risk <= budget) / len(risks)
                         if risks else None),
            "risk_within_epsilon_rate": (
                sum(1 for risk in risks if risk <= budget) / len(risks)
                if risks else None),
            "n_calibration_checks": len(observations),
            "n_calibration_probes": (observations[-1]["n"] if observations else 0),
            "rho_proj_mean": (sum(rho_values) / len(rho_values)) if rho_values else None,
            "rho_proj_max": max(rho_values) if rho_values else None,
            "energy_ratio_max": max(ratios.values()) if ratios else None,
            "energy_ratio_by_module": dict(sorted(ratios.items())),
            "accepts": sum(1 for item in observations if item["decision"] == "ACCEPT"),
            "rollbacks": sum(1 for item in observations if item["decision"] == "ROLLBACK"),
            "scope": "empirical over declared probe family",
            "note": "not a deletion proof; behaviour budget is judge-measured",
        }
        return MethodDiagnostics(values={"certificate": certificates})
