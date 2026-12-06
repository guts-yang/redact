"""CPU invariants for the RCBF barrier and co-adaptation interface."""
import unittest

import torch

from upbd_impl.contracts import PrepareContext, StepContext
from upbd_impl.methods.rcbf.core import (
    RCBF, RCBFConfig, barrier_scores, invariance_violation, safety_loss,
)


class RCBFTest(unittest.TestCase):
    def test_barrier_score_gradient(self):
        hidden = torch.randn(2, 4, 8)
        weight = torch.zeros(8, requires_grad=True)
        loss = safety_loss(barrier_scores(hidden, weight), eta=1.0)
        loss.backward()
        self.assertTrue(torch.isfinite(weight.grad).all())
        self.assertGreater(weight.grad.abs().sum().item(), 0.0)

    def test_invariance_violation_direction(self):
        current = torch.tensor([1.0, 0.2])
        following = torch.tensor([1.0, 0.0])
        violation = invariance_violation(current, following, gamma=0.1)
        self.assertAlmostEqual(violation[0].item(), 0.0)
        self.assertGreater(violation[1].item(), 0.0)

    def test_barrier_parameter_group_is_isolated(self):
        method = RCBF()
        state = method.prepare(PrepareContext(extras={"hidden_dim": 8}))
        groups = method.parameter_groups(state)
        self.assertEqual(len(groups), 1)
        self.assertEqual(groups[0].name, "barrier")
        self.assertIs(groups[0].params[0], state.values["barrier_weight"])

    def test_barrier_ablation_returns_plain_nll_on_both_phases(self):
        method = RCBF(RCBFConfig(ablate="barrier"))
        state = method.prepare(PrepareContext(extras={"hidden_dim": 8}))
        hidden = torch.randn(2, 4, 8)
        nll = torch.tensor([1.5, 0.5])
        for step in (0, 1):  # policy and barrier phase
            out = method.compute_loss(
                StepContext(step=step, hidden=hidden, nll=nll), state)
            self.assertAlmostEqual(float(out.loss), 1.0, places=6)
            diagnostics = out.float_diagnostics()
            self.assertAlmostEqual(diagnostics["nll"], 1.0, places=6)
            self.assertEqual(diagnostics["rcbf_ablate"], 1.0)
            for key in ("rcbf_phase", "rcbf_violation", "rcbf_safety_loss",
                        "rcbf_min_score", "disclosure_risk", "collapse_rate"):
                self.assertEqual(diagnostics[key], 0.0)

    def test_barrier_ablation_keeps_barrier_weight_untouched(self):
        method = RCBF(RCBFConfig(ablate="barrier"))
        state = method.prepare(PrepareContext(extras={"hidden_dim": 8}))
        nll = torch.tensor([2.0, 1.0], requires_grad=True)
        out = method.compute_loss(
            StepContext(step=1, hidden=torch.randn(2, 4, 8), nll=nll), state)
        out.loss.backward()
        self.assertIsNone(state.values["barrier_weight"].grad)
        self.assertIsNotNone(nll.grad)

    def test_unknown_ablation_is_rejected(self):
        with self.assertRaises(ValueError):
            RCBFConfig(ablate="not-an-ablation")
        self.assertEqual(RCBF.supported_ablations, ("", "barrier"))


if __name__ == "__main__":
    unittest.main()
