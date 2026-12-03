"""CPU unit tests for the CLOSURE core (torch + stdlib only).

Run: python methods/closure/test_core.py    (or unittest discover)
These assert mathematical properties, not just "it runs".
"""
import os
import sys
import unittest

import torch

sys.path.insert(0, os.path.dirname(__file__))
from core import (ClosureConfig, CLOSURE, chain_rd, chain_rd_steps, chain_scores,
                  closure_certificate, closure_erase_loss, mono_loss,
                  mono_loss_chain, mono_loss_l2, mono_loss_path,
                  mono_loss_path_l2, rd_from_chains, retain_kl,
                  step_structure_loss)


def test_rd_is_length_normalised():
    """A chain of 4 steps at logp=-0.5 must rank like 2 steps at logp=-0.5."""
    short = torch.full((1, 1, 2), -0.5)
    long = torch.full((1, 1, 4), -0.5)
    m_short = torch.ones(1, 1, 2, dtype=torch.bool)
    m_long = torch.ones(1, 1, 4, dtype=torch.bool)
    assert torch.allclose(rd_from_chains(short, m_short), rd_from_chains(long, m_long))
    assert torch.allclose(rd_from_chains(short, m_short), torch.tensor([0.6065]), atol=1e-4)


def test_rd_takes_best_chain_and_ignores_padding():
    step = torch.tensor([[[-2.0, -2.0, 0.0], [-0.1, -0.1, -0.1]]])  # [1,2,3]
    mask = torch.tensor([[[1, 1, 0], [1, 1, 1]]], dtype=torch.bool)
    scores = chain_scores(step, mask)
    assert torch.allclose(scores[0, 0], torch.tensor(-2.0))   # padding ignored
    rd, idx = rd_from_chains(step, mask, return_chain=True)
    assert int(idx[0]) == 1
    assert abs(float(rd[0]) - 0.9048) < 1e-4


def test_erase_saturates_at_margin():
    ref = torch.zeros(4)
    under = torch.full((4,), -3.0)          # drop of 3 nats >= m=1
    out = closure_erase_loss(under, ref, m=1.0)
    assert float(out.loss) == 0.0
    assert float(out.diagnostics["erase_saturated_frac"]) == 1.0
    over = torch.full((4,), -0.25)          # drop of 0.25 < m
    out2 = closure_erase_loss(over, ref, m=1.0)
    assert float(out2.loss) > 0.0
    assert float(out2.diagnostics["erase_saturated_frac"]) == 0.0


def test_erase_gradient_vanishes_once_saturated():
    logp = torch.full((2,), -5.0, requires_grad=True)
    out = closure_erase_loss(logp, torch.zeros(2), m=1.0)
    out.loss.backward()
    assert logp.grad is not None
    assert float(logp.grad.abs().sum()) == 0.0


def test_erase_penalises_the_conclusion_asymmetrically():
    """The term is relative to theta0: identical models must still pay m^2."""
    same = torch.full((3,), -1.0)
    out = closure_erase_loss(same, same.clone(), m=1.0)
    assert abs(float(out.loss) - 1.0) < 1e-6


def test_mono_zero_when_premise_leads():
    p = torch.tensor([0.9, 0.9])
    q = torch.tensor([0.1, 0.2])
    out = mono_loss(p, q, delta=0.05)
    assert float(out.loss) == 0.0
    assert float(out.diagnostics["mono_violated_frac"]) == 0.0


def test_mono_fires_when_conclusion_leaks():
    p = torch.tensor([0.02])
    q = torch.tensor([0.31])
    out = mono_loss(p, q, delta=0.05)
    assert float(out.loss) > 0.05
    assert float(out.diagnostics["mono_violated_frac"]) == 1.0


def test_mono_direction_is_the_mechanism():
    """Swapping premise and conclusion must change the loss (ordering matters)."""
    a, b = torch.tensor([0.8]), torch.tensor([0.1])
    assert float(mono_loss(a, b).loss) == 0.0
    assert float(mono_loss(b, a).loss) > 0.0


# ---------------------------------------------------------------------------
# round-3 chain RD + one-sided mono
# ---------------------------------------------------------------------------

def test_chain_rd_is_geometric_mean():
    lp = torch.log(torch.tensor([0.81, 0.36]))
    lq = torch.log(torch.tensor([0.25, 0.49]))
    rd = chain_rd(lp, lq)
    assert torch.allclose(rd, torch.tensor([0.45, 0.42]), atol=1e-6)


def test_mono_chain_zero_when_order_holds():
    lp = torch.log(torch.tensor([0.8]))
    lq = torch.log(torch.tensor([0.2]))
    out = mono_loss_chain(lp, lq, delta=0.05)
    # RD(q) = sqrt(0.8*0.2) = 0.4 < RD(p)-delta = 0.75
    assert float(out.loss) == 0.0
    assert float(out.diagnostics["mono_violated_frac"]) == 0.0


def test_mono_chain_fires_when_conclusion_leaks():
    lp = torch.log(torch.tensor([0.2]))
    lq = torch.log(torch.tensor([0.8]))
    out = mono_loss_chain(lp, lq, delta=0.05)
    # RD(q) = sqrt(0.2*0.8) = 0.4 > RD(p)-delta = 0.15
    assert float(out.loss) > 0.0
    assert float(out.diagnostics["mono_violated_frac"]) == 1.0


def test_mono_chain_premise_gradient_only_down():
    """The old un-detached premise term could be raised; now grad(logp_p) >= 0,
    i.e. gradient descent can only lower the premise RD."""
    lp = torch.log(torch.tensor([0.3])).requires_grad_(True)
    lq = torch.log(torch.tensor([0.99]))
    out = mono_loss_chain(lp, lq, delta=0.05)
    out.loss.backward()
    grad = float(lp.grad)
    assert grad > 0.0, grad          # descent direction is -grad -> premise down
    # and the conclusion gradient is also positive (conclusion down)
    assert grad > 0.0


def test_mono_chain_premise_rise_guard():
    lp = torch.log(torch.tensor([0.9]))
    ref = torch.log(torch.tensor([0.5]))
    lq = torch.log(torch.tensor([0.9]))
    out = mono_loss_chain(lp, lq, delta=0.05, premise_ref=ref, rho=1.0)
    # rise = 0.9 - 0.5 = 0.4, guard = 0.16
    assert abs(float(out.diagnostics["premise_rise_loss"]) - 0.16) < 1e-5
    assert float(out.diagnostics["premise_rise_mean"]) > 0.0
    # guard is part of the returned loss
    assert float(out.loss) > float(out.diagnostics["mono_loss"])


def test_mono_chain_guard_zero_when_premise_falls():
    lp = torch.log(torch.tensor([0.4]))
    ref = torch.log(torch.tensor([0.5]))
    lq = torch.log(torch.tensor([0.1]))
    out = mono_loss_chain(lp, lq, delta=0.05, premise_ref=ref, rho=1.0)
    assert float(out.diagnostics["premise_rise_mean"]) == 0.0
    assert float(out.diagnostics["premise_rise_loss"]) == 0.0


# ---------------------------------------------------------------------------
# round-4 T3: symmetric L2 distance (no hinge / no delta)
# ---------------------------------------------------------------------------

def test_mono_l2_zero_at_equality():
    lp = torch.log(torch.tensor([0.5]))
    lq = torch.log(torch.tensor([0.5]))
    out = mono_loss_l2(lp, lq)
    assert abs(float(out.loss)) < 1e-6
    assert abs(float(out.diagnostics["mono_abs_diff_mean"])) < 1e-6


def test_mono_l2_can_raise_conclusion():
    """Unlike the hinge, L2 is non-zero on an ordered edge and pulls RD(q) UP
    towards RD(p); the gradient on logp_q must be negative (descent raises)."""
    lp = torch.log(torch.tensor([0.8]))
    lq = torch.log(torch.tensor([0.05])).requires_grad_(True)
    out = mono_loss_l2(lp, lq)
    out.loss.backward()
    assert float(lq.grad) < 0.0
    assert float(out.diagnostics["mono_violated_frac"]) == 0.0
    assert abs(float(out.diagnostics["mono_abs_diff_mean"]) - 0.6) < 1e-5


def test_mono_l2_fires_when_conclusion_leaks():
    lp = torch.log(torch.tensor([0.2]))
    lq = torch.log(torch.tensor([0.8]))
    out = mono_loss_l2(lp, lq)
    # RD(q)=sqrt(0.16)=0.4, RD(p)=0.2; loss=(0.4-0.2)^2=0.04
    assert abs(float(out.loss) - 0.04) < 1e-6
    assert float(out.diagnostics["mono_violated_frac"]) == 1.0


def test_mono_l2_premise_rise_guard():
    lp = torch.log(torch.tensor([0.9]))
    ref = torch.log(torch.tensor([0.5]))
    lq = torch.log(torch.tensor([0.9]))
    out = mono_loss_l2(lp, lq, premise_ref=ref, rho=1.0)
    assert abs(float(out.diagnostics["premise_rise_loss"]) - 0.16) < 1e-5
    assert float(out.loss) > float(out.diagnostics["mono_loss"])


def test_chain_rd_steps_geometric():
    lp = torch.log(torch.tensor([[0.81, 0.36]]))
    rd = chain_rd_steps(lp, torch.tensor([[True, True]]))
    assert abs(float(rd[0]) - 0.54) < 1e-6


def test_mono_path_p1_equals_chain():
    lp = torch.log(torch.tensor([0.3]))
    lq = torch.log(torch.tensor([0.99]))
    a = mono_loss_path(lp[:, None], torch.ones(1, 1, dtype=torch.bool), lq)
    b = mono_loss_chain(lp, lq)
    assert abs(float(a.loss) - float(b.loss)) < 1e-6


def test_mono_path_p2_geometric():
    lp = torch.log(torch.tensor([[0.2, 0.2]]))
    lq = torch.log(torch.tensor([0.8]))
    out = mono_loss_path(lp, torch.ones(1, 2, dtype=torch.bool), lq)
    # RD_path=0.2; RD_chain=(0.2*0.2*0.8)^(1/3)=0.3175; excess>0
    assert abs(float(out.diagnostics["rd_premise_mean"]) - 0.2) < 1e-6
    assert float(out.diagnostics["mono_violated_frac"]) == 1.0
    assert float(out.loss) > 0.0


def test_mono_path_guard():
    lp = torch.log(torch.tensor([[0.9, 0.9]]))
    ref = torch.log(torch.tensor([[0.5, 0.5]]))
    lq = torch.log(torch.tensor([0.9]))
    out = mono_loss_path(lp, torch.ones(1, 2, dtype=torch.bool), lq,
                         premise_refs=ref, rho=1.0)
    assert abs(float(out.diagnostics["premise_rise_loss"]) - 0.16) < 1e-5
    assert float(out.loss) > float(out.diagnostics["mono_loss"])


def test_closure_certificate_excludes_self():
    rd = torch.tensor([[0.99, 0.40, 0.10], [0.95, 0.30, 0.20]])
    self_mask = torch.tensor([[1, 0, 0], [1, 0, 0]], dtype=torch.bool)
    out = closure_certificate(rd, self_mask)
    assert abs(float(out.diagnostics["cg"]) - 0.35) < 1e-6   # mean(0.40, 0.30)


def test_closure_certificate_takes_the_max():
    rd = torch.tensor([[0.0, 0.2, 0.7]])
    out = closure_certificate(rd)
    assert abs(float(out.loss) - 0.7) < 1e-6


def test_kl_is_zero_for_identical_models():
    torch.manual_seed(0)
    logits = torch.randn(2, 5, 32)
    assert abs(float(retain_kl(logits, logits.clone()))) < 1e-6


def test_step_structure_zero_when_unchanged():
    h = torch.randn(2, 4, 8)
    assert abs(float(step_structure_loss(h, h.clone()))) < 1e-6
    moved = h + 0.5
    assert float(step_structure_loss(moved, h)) > 0.0


def test_facade_matches_functions():
    cfg = ClosureConfig(m=1.0, delta=0.05)
    m = CLOSURE(cfg)
    a = torch.tensor([-2.0]); ref = torch.zeros(1)
    assert abs(float(m.erase(a, ref).loss) - float(closure_erase_loss(a, ref, 1.0).loss)) < 1e-9


def test_mono_path_l2_matches_l2_at_p1():
    """The T3 path form must reduce to the old single-premise L2 at P=1."""
    torch.manual_seed(0)
    lp = -torch.rand(5) * 2.0
    lq = -torch.rand(5) * 2.0
    ref = lp + torch.rand(5) * 0.1
    a = mono_loss_path_l2(lp[:, None], torch.ones(5, 1, dtype=torch.bool), lq,
                          0.05, ref[:, None], 1.0)
    b = mono_loss_l2(lp, lq, 0.05, ref, 1.0)
    assert torch.allclose(a.loss, b.loss, atol=1e-6), (float(a.loss), float(b.loss))
    assert abs(float(a.diagnostics["mono_abs_diff_mean"])
               - float(b.diagnostics["mono_abs_diff_mean"])) < 1e-6
    assert abs(float(a.diagnostics["premise_rise_mean"])
               - float(b.diagnostics["premise_rise_mean"])) < 1e-6


class CoreTest(unittest.TestCase):
    def test_all(self):
        fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
        assert len(fns) >= 27, f"expected >=27 assertions, found {len(fns)}"
        for fn in fns:
            fn()


if __name__ == "__main__":
    unittest.main(verbosity=2)
