"""CPU invariants for TCR projection and acceptance."""
import unittest

import torch

from upbd_impl.contracts import (
    BoundaryAsset, Candidate, DecisionKind, EvidenceBatch, MethodState,
    PrepareContext, StepContext, Update,
)
from upbd_impl.methods.tcr.core import (
    TCR, TCRConfig, parameter_energy, project_repair_update, sensitive_component,
)


class TCRTest(unittest.TestCase):
    def test_projection_removes_sensitive_component(self):
        update = torch.tensor([1.0, 2.0, 0.5])
        basis = torch.tensor([[1.0], [0.0], [0.0]])
        repaired = project_repair_update(update, basis)
        self.assertAlmostEqual(repaired[0].item(), 0.0, places=5)
        self.assertAlmostEqual(repaired[1].item(), 2.0, places=5)
        self.assertLess(sensitive_component(repaired, basis).norm(), 1e-5)

    def test_parameter_energy(self):
        update = torch.tensor([1.0, 2.0])
        weights = torch.tensor([0.5, 2.0])
        self.assertAlmostEqual(parameter_energy(update, weights).item(), 8.5)
        with self.assertRaises(ValueError):
            parameter_energy(update, torch.ones(3))

    def test_acceptance_and_rollback(self):
        method = TCR()
        candidate = Candidate("test", 0, 1001)
        good = EvidenceBatch(0.01, 0.8, 0.0, 1.0, n=4)
        bad = EvidenceBatch(0.2, 0.8, 0.0, 1.0, n=4)
        state = method.prepare(PrepareContext())
        self.assertEqual(method.accept(candidate, good, state).kind, DecisionKind.ACCEPT)
        self.assertEqual(method.accept(candidate, bad, state).kind, DecisionKind.ROLLBACK)

    def _context(self, hidden_dim: int = 8):
        batch, length, vocab = 4, 6, 16
        logits = torch.randn(batch, length, vocab, requires_grad=True)
        hidden = torch.randn(batch, length, hidden_dim, requires_grad=True)
        return StepContext(
            logits=logits, hidden=hidden, nll=torch.rand(batch, requires_grad=True),
            forget_rows=[{"question": "q", "gold_answer": "a"}] * 2,
            retain_rows=[{"question": "q", "answer": "b"}] * 2,
            entity_ids=torch.tensor([1, 2]), device="cpu")

    def test_energy_budget_scales_the_update(self):
        method = TCR()
        state = MethodState(values={
            "active": ("parameter",), "sensitive_basis": None,
            "parameter_weights": {"m.layers.0.q_proj": 1.0},
            "module_energy": {"m.layers.0.q_proj": 1.0},
            "init_norm": {"m.layers.0.q_proj": 0.25},
            "rho_proj": [], "scales": [], "epsilon": None,
        })
        name = "base_model.model.m.layers.0.q_proj.lora_A.default.weight"
        update = Update(gradients={name: torch.ones(2, 2)})
        constrained = method.constrain_update(update, state)
        scale = (0.05 / 4.0) ** 0.5
        self.assertAlmostEqual(
            float(constrained.gradients[name][0, 0]), scale, places=5)
        self.assertAlmostEqual(state.values["scales"][-1], scale, places=5)

    def test_ablate_all_removes_behavior_and_representation(self):
        method = TCR(TCRConfig(ablate="all"))
        ctx = self._context()
        state = method.prepare(PrepareContext())
        output = method.compute_loss(ctx, state)
        self.assertEqual(float(output.diagnostics["tcr_behavior_loss"]), 0.0)
        self.assertEqual(float(output.diagnostics["tcr_representation_loss"]), 0.0)
        self.assertAlmostEqual(float(output.loss), float(ctx.nll.mean()), places=6)

    def test_certificate_reports_contract_state(self):
        method = TCR()
        state = method.prepare(PrepareContext())
        good = EvidenceBatch(0.01, 0.8, 0.0, 1.0, n=4)
        method.accept(Candidate("test", 0, 1001), good, state)
        certificate = method.finalize(state).values["certificate"]
        for key in ("contracts", "epsilon", "effective_risk_budget",
                    "worst_probe_risk", "coverage", "rho_proj_mean",
                    "energy_ratio_max", "accepts", "rollbacks", "scope"):
            self.assertIn(key, certificate)
        self.assertEqual(certificate["accepts"], 1)
        self.assertEqual(certificate["coverage"], 1.0)

    def test_missing_basis_is_recorded_not_hidden(self):
        method = TCR()
        state = method.prepare(PrepareContext())
        self.assertTrue(state.values["representation_unavailable"])
        self.assertNotIn("representation", state.values["active"])

    def test_accept_respects_boundary_epsilon(self):
        method = TCR()
        boundary = BoundaryAsset(
            checkpoint="u", probe_scope=("direct",),
            representation_sensitivity=torch.eye(8)[:, :2],
            metadata={"epsilon": 0.01})
        state = method.prepare(PrepareContext(boundary=boundary))
        evidence = EvidenceBatch(0.02, 0.8, 0.0, 1.0, n=4)
        self.assertEqual(method.accept(Candidate("t", 0, 1), evidence, state).kind,
                         DecisionKind.ROLLBACK)

    def test_baseline_collapse_does_not_block_repair(self):
        method = TCR()
        state = method.prepare(PrepareContext())
        method.set_baseline(EvidenceBatch(0.0, 0.1, 1.0, 1.0, n=4))
        decision = method.accept(
            Candidate("t", 0, 1), EvidenceBatch(0.0, 0.1, 1.0, 1.0, n=4), state)
        self.assertEqual(decision.kind, DecisionKind.ACCEPT)

    def test_collapse_worse_than_baseline_rolls_back(self):
        method = TCR()
        state = method.prepare(PrepareContext())
        method.set_baseline(EvidenceBatch(0.0, 0.1, 0.5, 1.0, n=4))
        decision = method.accept(
            Candidate("t", 0, 1), EvidenceBatch(0.0, 0.1, 0.9, 1.0, n=4), state)
        self.assertEqual(decision.kind, DecisionKind.ROLLBACK)


if __name__ == "__main__":
    unittest.main()
