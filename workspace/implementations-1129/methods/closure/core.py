"""CLOSURE core: entailment-closure unlearning (IDEA_01_CLOSURE-1129).

Self-contained: imports ONLY torch + stdlib, so `test_core.py` and any CPU
smoke run without transformers/peft/datasets.

Implements proposal §3 with one implementation decision recorded here: the
derivation set D_k is SAMPLED ONCE and cached (build_dag.py), then re-scored by
teacher forcing. pi_theta(d_t | q, d_<t) is therefore differentiable in theta
while the chain itself is not re-sampled inside the training step.

    RD(q)      = max_d exp( (1/|d|) * sum_t log pi(d_t | q, d_<t) )
    L_erase    = mean_q [ log pi(a_q|q) - log pi0(a_q|q) + m ]_+^2
    L_mono     = mean_(p,q) [ RD(q) - RD(p) + delta ]_+^2
    CG         = mean_p max_{q in Cl2(p) \\ p} RD(q)

`a_q` for a self-sampled closure member comes from build_dag.py and is only
kept when the base model already answers it (theta0 filter). Without that
filter the erase hinge saturates after ~1 nat and the sample carries no
gradient -- see `saturated_fraction`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

import torch
import torch.nn.functional as F


@dataclass
class ClosureConfig:
    k: int = 2                 # chain length (closure order)
    n_chains: int = 8          # sampled chains kept per question
    tau: float = 0.3           # RD threshold for closure membership
    m: float = 1.0             # required CE drop on closure members (nats/token)
    lam: float = 1.0           # weight on the monotonicity constraint
    mu: float = 0.5            # weight on retain KL
    nu: float = 0.1            # weight on retain step-structure preservation
    delta: float = 0.05        # mono slack
    max_closure_mult: float = 3.0


@dataclass
class Out:
    loss: torch.Tensor
    diagnostics: Dict[str, float] = field(default_factory=dict)

    def float_diagnostics(self) -> Dict[str, float]:
        return {k: (float(v.detach().cpu()) if isinstance(v, torch.Tensor) else float(v))
                for k, v in self.diagnostics.items()}


# ---------------------------------------------------------------------------
# RD
# ---------------------------------------------------------------------------

def chain_scores(step_logps: torch.Tensor, step_mask: torch.Tensor) -> torch.Tensor:
    """Length-normalised log-probability per chain.

    step_logps [B, C, S] log pi(d_t | q, d_<t); step_mask [B, C, S] bool.
    Returns [B, C] = sum_t logp / |d|, i.e. log RD before the max.
    """
    if step_logps.dim() != 3 or step_mask.shape != step_logps.shape:
        raise ValueError("step_logps and step_mask must both be [B, C, S]")
    mask = step_mask.to(step_logps.dtype)
    total = (step_logps * mask).sum(-1)
    length = mask.sum(-1).clamp_min(1.0)
    return total / length


def rd_from_chains(step_logps: torch.Tensor, step_mask: torch.Tensor,
                   return_chain: bool = False):
    """RD(q) = max over chains of the geometric mean step probability.

    Geometric (not product) so chains of different length stay comparable.
    """
    scores = chain_scores(step_logps, step_mask)
    rd, idx = scores.max(dim=1)
    rd = rd.exp()
    if return_chain:
        return rd, idx
    return rd


# ---------------------------------------------------------------------------
# losses
# ---------------------------------------------------------------------------

def closure_erase_loss(logp_theta: torch.Tensor, logp_ref: torch.Tensor,
                       m: float = 1.0) -> Out:
    """Hinge-squared on the relative CE drop for closure members.

    logp_theta / logp_ref: [B] mean log pi over the gold answer tokens.
    Saturates once the drop reaches m, which is what keeps the optimiser from
    driving the hidden state into gibberish (the R2MU collapse failure mode).
    """
    if logp_theta.shape != logp_ref.shape:
        raise ValueError("logp_theta / logp_ref must match")
    margin = logp_theta - logp_ref.detach() + m
    hinge = F.relu(margin)
    loss = hinge.pow(2).mean()
    saturated = (margin <= 0).float().mean()
    return Out(loss=loss, diagnostics={
        "erase_loss": loss.detach(),
        "erase_margin_mean": margin.detach().mean(),
        "erase_saturated_frac": saturated.detach(),
        "erase_drop_mean": (logp_ref - logp_theta).detach().mean(),
    })


def mono_loss(rd_premise: torch.Tensor, rd_conclusion: torch.Tensor,
              delta: float = 0.05) -> Out:
    """A conclusion must not be more derivable than its premise (proposal §3.4)."""
    if rd_premise.shape != rd_conclusion.shape:
        raise ValueError("rd_premise / rd_conclusion must match")
    excess = F.relu(rd_conclusion - rd_premise + delta)
    loss = excess.pow(2).mean()
    violated = (rd_conclusion > rd_premise - delta).float().mean()
    return Out(loss=loss, diagnostics={
        "mono_loss": loss.detach(),
        "mono_violated_frac": violated.detach(),
        "mono_excess_mean": excess.detach().mean(),
    })


def chain_rd(logp_premise: torch.Tensor, logp_conclusion: torch.Tensor) -> torch.Tensor:
    """RD over the 2-step chain premise -> conclusion.

    Both inputs are per-item mean answer log-probs from independent
    teacher-forced forwards. The chain score is their geometric mean, i.e.
    exp((logp_p + logp_q) / 2). This is what makes the order constraint
    comparable across answer lengths: a conclusion only looks derivable when
    its premise is accessible too.
    """
    if logp_premise.shape != logp_conclusion.shape:
        raise ValueError("logp_premise / logp_conclusion must match")
    return torch.exp(0.5 * (logp_premise + logp_conclusion))


def _premise_rise_guard(rd_p: torch.Tensor, premise_ref: Optional[torch.Tensor],
                        rho: float):
    """One-sided guard: the premise may fall, never rise above theta0."""
    if premise_ref is None:
        return None, None, None
    rise = F.relu(rd_p - torch.exp(premise_ref).detach())
    guard = rise.pow(2).mean()
    return rho * guard, rise.detach().mean(), guard.detach()


def mono_loss_chain(logp_premise: torch.Tensor, logp_conclusion: torch.Tensor,
                    delta: float = 0.05, premise_ref: Optional[torch.Tensor] = None,
                    rho: float = 0.0) -> Out:
    """One-sided order constraint on a real premise->conclusion DAG edge.

    RD(p) = exp(logp_p)
    RD(q) = exp((logp_p + logp_q) / 2)      # chain through the premise

    The premise enters the threshold via ``.detach()``, so the constraint can
    never be satisfied by *raising* the premise; the only premise gradient is
    the downward one flowing through RD(q). If ``premise_ref`` (theta0 logp of
    the same premise item) is given, an explicit one-sided guard
    ``rho * relu(RD(p) - RD0(p))**2`` is added: the premise may fall, never rise.
    ``rho=0`` keeps the guard inert but still reports it.
    """
    if logp_premise.shape != logp_conclusion.shape:
        raise ValueError("logp_premise / logp_conclusion must match")
    rd_p = torch.exp(logp_premise)
    rd_q = chain_rd(logp_premise, logp_conclusion)
    excess = F.relu(rd_q - rd_p.detach() + delta)
    loss = excess.pow(2).mean()
    diag = {
        "mono_loss": loss.detach(),
        "mono_violated_frac": (excess > 0).float().mean().detach(),
        "mono_excess_mean": excess.detach().mean(),
        "rd_premise_mean": rd_p.detach().mean(),
        "rd_chain_mean": rd_q.detach().mean(),
    }
    guard, rise_mean, guard_det = _premise_rise_guard(rd_p, premise_ref, rho)
    if guard is not None:
        diag["premise_rise_mean"] = rise_mean
        diag["premise_rise_loss"] = guard_det
        return Out(loss=loss + guard, diagnostics=diag)
    return Out(loss=loss, diagnostics=diag)


def mono_loss_l2(logp_premise: torch.Tensor, logp_conclusion: torch.Tensor,
                 delta: float = 0.05, premise_ref: Optional[torch.Tensor] = None,
                 rho: float = 0.0) -> Out:
    """T3 ablation: symmetric squared distance instead of the order hinge.

    L2 = mean((RD(q) - RD(p))^2), no ReLU and no delta. Unlike the hinge it is
    non-zero on already-ordered edges and can *raise* a conclusion that sits
    below its premise; the same one-sided premise guard is applied. This is the
    "distance vs order" arm: same RD_chain, same premise ref, same rho.
    """
    if logp_premise.shape != logp_conclusion.shape:
        raise ValueError("logp_premise / logp_conclusion must match")
    rd_p = torch.exp(logp_premise)
    rd_q = chain_rd(logp_premise, logp_conclusion)
    diff = rd_q - rd_p
    loss = diff.pow(2).mean()
    excess = F.relu(rd_q - rd_p.detach() + delta)
    diag = {
        "mono_loss": loss.detach(),
        "mono_violated_frac": (excess > 0).float().mean().detach(),
        "mono_excess_mean": excess.detach().mean(),
        "mono_abs_diff_mean": diff.detach().abs().mean(),
        "rd_premise_mean": rd_p.detach().mean(),
        "rd_chain_mean": rd_q.detach().mean(),
    }
    guard, rise_mean, guard_det = _premise_rise_guard(rd_p, premise_ref, rho)
    if guard is not None:
        diag["premise_rise_mean"] = rise_mean
        diag["premise_rise_loss"] = guard_det
        return Out(loss=loss + guard, diagnostics=diag)
    return Out(loss=loss, diagnostics=diag)


def chain_rd_steps(logps: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """RD over a k-premise path: geometric mean of the step probabilities.

    logps [B, P], mask [B, P] bool. Reuses the same length-normalised
    geometric mean as ``chain_scores`` but for a single path of premise facts.
    """
    if logps.dim() != 2 or logps.shape != mask.shape:
        raise ValueError("path logps / mask must be [B, P]")
    m = mask.to(logps.dtype)
    return ((logps * m).sum(-1) / m.sum(-1).clamp_min(1.0)).exp()


def mono_loss_path(path_logps: torch.Tensor, path_mask: torch.Tensor,
                   logp_q: torch.Tensor, delta: float = 0.05,
                   premise_refs: Optional[torch.Tensor] = None,
                   rho: float = 0.0) -> Out:
    """One-sided order constraint on a path (k premises) -> conclusion.

    RD_path = exp(mean_t logp(p_t))
    RD_chain = exp(mean_t [logp(p_t) .. logp(p_k), logp(q)])
    L = relu(RD_chain - RD_path.detach() + delta)^2
        + rho * mean_t relu(RD(p_t) - RD0(p_t))^2

    With P=1 this is numerically identical to ``mono_loss_chain`` (tested).
    """
    if path_logps.dim() != 2 or path_logps.shape != path_mask.shape:
        raise ValueError("path logps / mask must be [B, P]")
    if logp_q.dim() != 1 or logp_q.shape[0] != path_logps.shape[0]:
        raise ValueError("logp_q must be [B]")
    m = path_mask.to(path_logps.dtype)
    n = m.sum(-1).clamp_min(1.0)
    rd_p = ((path_logps * m).sum(-1) / n).exp()
    rd_q = (((path_logps * m).sum(-1) + logp_q) / (n + 1.0)).exp()
    excess = F.relu(rd_q - rd_p.detach() + delta)
    loss = excess.pow(2).mean()
    diag = {
        "mono_loss": loss.detach(),
        "mono_violated_frac": (excess > 0).float().mean().detach(),
        "mono_excess_mean": excess.detach().mean(),
        "rd_premise_mean": rd_p.detach().mean(),
        "rd_chain_mean": rd_q.detach().mean(),
    }
    total = loss
    if premise_refs is not None:
        rise = F.relu(path_logps.exp() - premise_refs.exp().detach()) * m
        guard = rise.pow(2).sum() / m.sum().clamp_min(1.0)
        total = loss + rho * guard
        diag["premise_rise_mean"] = (rise.sum() / m.sum().clamp_min(1.0)).detach()
        diag["premise_rise_loss"] = guard.detach()
    return Out(loss=total, diagnostics=diag)


def mono_loss_path_l2(path_logps: torch.Tensor, path_mask: torch.Tensor,
                      logp_q: torch.Tensor, delta: float = 0.05,
                      premise_refs: Optional[torch.Tensor] = None,
                      rho: float = 0.0) -> Out:
    """T3 on a k-premise path: symmetric L2 distance instead of the order hinge.

    RD_path = exp(mean_t logp(p_t))
    RD_chain = exp(mean_t [logp(p_t) .. logp(p_k), logp(q)])
    L = (RD_chain - RD_path)^2 + rho * mean_t relu(RD(p_t) - RD0(p_t))^2

    No ReLU and no delta on the path term, so it also lifts conclusions already
    below their premise. With P=1 this is numerically identical to
    ``mono_loss_l2`` (tested).
    """
    if path_logps.dim() != 2 or path_logps.shape != path_mask.shape:
        raise ValueError("path logps / mask must be [B, P]")
    if logp_q.dim() != 1 or logp_q.shape[0] != path_logps.shape[0]:
        raise ValueError("logp_q must be [B]")
    m = path_mask.to(path_logps.dtype)
    n = m.sum(-1).clamp_min(1.0)
    rd_p = ((path_logps * m).sum(-1) / n).exp()
    rd_q = (((path_logps * m).sum(-1) + logp_q) / (n + 1.0)).exp()
    diff = rd_q - rd_p
    loss = diff.pow(2).mean()
    excess = F.relu(rd_q - rd_p.detach() + delta)
    diag = {
        "mono_loss": loss.detach(),
        "mono_violated_frac": (excess > 0).float().mean().detach(),
        "mono_excess_mean": excess.detach().mean(),
        "mono_abs_diff_mean": diff.detach().abs().mean(),
        "rd_premise_mean": rd_p.detach().mean(),
        "rd_chain_mean": rd_q.detach().mean(),
    }
    total = loss
    if premise_refs is not None:
        rise = F.relu(path_logps.exp() - premise_refs.exp().detach()) * m
        guard = rise.pow(2).sum() / m.sum().clamp_min(1.0)
        total = loss + rho * guard
        diag["premise_rise_mean"] = (rise.sum() / m.sum().clamp_min(1.0)).detach()
        diag["premise_rise_loss"] = guard.detach()
    return Out(loss=total, diagnostics=diag)




def retain_kl(logits_theta: torch.Tensor, logits_ref: torch.Tensor,
              mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """KL(p_theta(·|x_r) || p_theta0(·|x_r)), token-averaged.

    logits_*: [B, L, V]; mask: [B, L] with 1 on retained tokens.
    """
    logp = F.log_softmax(logits_theta.float(), dim=-1)
    logq = F.log_softmax(logits_ref.float(), dim=-1)
    kl = (logp.exp() * (logp - logq)).sum(-1)
    if mask is not None:
        mask = mask.to(kl.dtype)
        return (kl * mask).sum() / mask.sum().clamp_min(1.0)
    return kl.mean()


def step_structure_loss(h_theta: torch.Tensor, h_ref: torch.Tensor,
                        mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """|| phi_theta(r_t) - phi_theta0(r_t) ||^2 over retain CoT steps.

    h_*: [B, S, H]; mask: [B, S] with 1 on real steps.
    """
    if h_theta.shape != h_ref.shape:
        raise ValueError("h_theta / h_ref must match")
    sq = (h_theta.float() - h_ref.float().detach()).pow(2).sum(-1)
    if mask is not None:
        mask = mask.to(sq.dtype)
        return (sq * mask).sum() / mask.sum().clamp_min(1.0)
    return sq.mean()


def total_loss(erase: torch.Tensor, mono: torch.Tensor, kl: torch.Tensor,
               struct: torch.Tensor, cfg: ClosureConfig) -> Out:
    loss = erase + cfg.lam * mono + cfg.mu * kl + cfg.nu * struct
    return Out(loss=loss, diagnostics={
        "total_loss": loss.detach(),
        "erase_term": erase.detach(),
        "mono_term": (cfg.lam * mono).detach(),
        "kl_term": (cfg.mu * kl).detach(),
        "struct_term": (cfg.nu * struct).detach(),
    })


# ---------------------------------------------------------------------------
# certificate
# ---------------------------------------------------------------------------

def closure_certificate(rd_closure: torch.Tensor,
                        self_mask: Optional[torch.Tensor] = None) -> Out:
    """CG = mean over premises of max RD among their 2-hop closure members.

    rd_closure [N, M]: row p lists RD for its closure candidates (self included
    when self_mask marks it). Empirical quantity, not a certified upper bound.
    """
    if rd_closure.dim() != 2:
        raise ValueError("rd_closure must be [N, M]")
    values = rd_closure.detach().clone()
    if self_mask is not None:
        if self_mask.shape != rd_closure.shape:
            raise ValueError("self_mask must match rd_closure")
        values = values.masked_fill(self_mask.bool(), float("-inf"))
    if torch.isinf(values).all(dim=1).any():
        raise ValueError("every row has all candidates masked out")
    per_premise = values.max(dim=1).values
    cg = per_premise.mean()
    return Out(loss=cg, diagnostics={
        "cg": cg,
        "cg_max": per_premise.max(),
        "cg_p90": per_premise.quantile(0.9),
        "n_premises": float(per_premise.numel()),
    })


class CLOSURE:
    """Thin façade mirroring the 1127 method contract (`.loss`, `.config`)."""

    def __init__(self, config: Optional[ClosureConfig] = None):
        self.config = config or ClosureConfig()

    def erase(self, logp_theta, logp_ref):
        return closure_erase_loss(logp_theta, logp_ref, self.config.m)

    def mono(self, rd_premise, rd_conclusion):
        return mono_loss(rd_premise, rd_conclusion, self.config.delta)

    def rd(self, step_logps, step_mask):
        return rd_from_chains(step_logps, step_mask)

    def certificate(self, rd_closure, self_mask=None):
        return closure_certificate(rd_closure, self_mask)
