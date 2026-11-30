"""CPU invariants for boundary estimation and T0 stability maths."""
import json
import tempfile
import unittest
from pathlib import Path

import torch

from upbd_impl.core.boundary import (
    BoundaryConfig, BoundaryReport, StabilityThresholds, canonical_module,
    compare_boundaries, estimate_parameter_weights, estimate_sensitive_basis,
    estimate_surrogate_epsilon, lookup_parameter_weight, probe_risk, spearman,
    subspace_cosine, write_json,
)


class BoundaryTest(unittest.TestCase):
    def test_basis_is_orthonormal_and_signed(self):
        torch.manual_seed(0)
        delta = torch.randn(40, 12)
        basis, singular = estimate_sensitive_basis(delta, 4)
        self.assertEqual(tuple(basis.shape), (12, 4))
        self.assertEqual(singular.numel(), 4)
        error = (basis.transpose(0, 1) @ basis - torch.eye(4)).abs().max()
        self.assertLess(float(error), 1e-5)
        again, _ = estimate_sensitive_basis(delta, 4)
        self.assertTrue(torch.allclose(basis, again))

    def test_basis_rejects_bad_input(self):
        with self.assertRaises(ValueError):
            estimate_sensitive_basis(torch.randn(10), 2)
        with self.assertRaises(ValueError):
            estimate_sensitive_basis(torch.randn(1, 4), 2)

    def test_subspace_cosine_separates_signal_from_noise(self):
        torch.manual_seed(1)
        base = torch.randn(30, 10)
        noisy = base + 0.01 * torch.randn(30, 10)
        random = torch.randn(30, 10)
        first, _ = estimate_sensitive_basis(base, 3)
        second, _ = estimate_sensitive_basis(noisy, 3)
        third, _ = estimate_sensitive_basis(random, 3)
        self.assertGreater(subspace_cosine(first, second), 0.99)
        self.assertLess(subspace_cosine(first, third), 0.95)

    def test_parameter_weights_normalise_and_lookup(self):
        target = {"model.layers.0.q_proj.weight": torch.ones(4, 4),
                  "model.layers.1.q_proj.weight": torch.ones(4, 4)}
        unlearned = {"model.layers.0.q_proj.weight": torch.zeros(4, 4),
                     "model.layers.1.q_proj.weight": torch.ones(4, 4)}
        weights = estimate_parameter_weights(target, unlearned)
        self.assertAlmostEqual(weights["model.layers.0.q_proj"], 1.0)
        self.assertAlmostEqual(weights["model.layers.1.q_proj"], 0.0)
        self.assertEqual(
            lookup_parameter_weight(
                weights,
                "base_model.model.model.layers.0.q_proj.lora_A.default.weight"),
            1.0)
        self.assertEqual(lookup_parameter_weight({}, "anything"), 1.0)

    def test_canonical_module_strips_adapter_suffixes(self):
        self.assertEqual(
            canonical_module("base_model.model.model.layers.3.mlp.down_proj.lora_B.default.weight"),
            "model.layers.3.mlp.down_proj")

    def test_surrogate_epsilon_and_probe_risk_bounds(self):
        risks = probe_risk(torch.tensor([0.0, 1.0, 2.0, -1.0]), 1.0)
        self.assertTrue(bool(((risks > 0) & (risks < 1)).all()))
        value = estimate_surrogate_epsilon(torch.linspace(0, 1, 21), 0.9)
        self.assertGreaterEqual(value, 0.85)
        with self.assertRaises(ValueError):
            estimate_surrogate_epsilon(torch.tensor([]))

    def test_spearman_handles_ties(self):
        self.assertAlmostEqual(spearman({"a": 1, "b": 2, "c": 3},
                                        {"a": 1, "b": 2, "c": 3}), 1.0)
        self.assertAlmostEqual(spearman({"a": 1, "b": 1, "c": 2},
                                        {"a": 1, "b": 1, "c": 2}), 1.0)

    def _report(self, seed: int, scale: float) -> BoundaryReport:
        generator = torch.Generator().manual_seed(7)
        signal = torch.randn(50, 8, generator=generator) * 5
        noise = torch.randn(50, 8, generator=torch.Generator().manual_seed(seed))
        basis, _ = estimate_sensitive_basis(signal + 0.01 * noise, 3)
        return BoundaryReport(
            checkpoint="u", target_checkpoint="t", seed=seed, rank=3,
            epsilon=0.05, surrogate_epsilon=scale, observed_risk=scale / 2,
            n_probes=30, hidden_dim=8, sensitive_basis=basis.tolist(),
            parameter_weights={"m.q": 1.0, "m.k": 0.5},
        )

    def test_compare_boundaries_passes_for_stable_reports(self):
        reports = [self._report(seed, 0.05) for seed in (1001, 2002, 3003)]
        verdict = compare_boundaries("u->t", reports, StabilityThresholds())
        self.assertTrue(verdict.passed, verdict.to_json())
        self.assertGreater(verdict.subspace_cosine_min, 0.99)

    def test_compare_boundaries_fails_on_drift(self):
        reports = [self._report(1001, 0.02), self._report(2002, 0.2)]
        verdict = compare_boundaries("u->t", reports, StabilityThresholds())
        self.assertFalse(verdict.checks["epsilon_drift"])
        self.assertFalse(verdict.passed)

    def test_report_json_round_trip(self):
        report = self._report(1001, 0.04)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "b.json"
            write_json(path, report.to_json())
            restored = BoundaryReport.from_json(json.loads(path.read_text()))
        self.assertEqual(restored.seed, report.seed)
        self.assertEqual(restored.rank, report.rank)
        self.assertAlmostEqual(restored.surrogate_epsilon, report.surrogate_epsilon)
        self.assertEqual(restored.parameter_weights, report.parameter_weights)

    def test_config_validation(self):
        with self.assertRaises(ValueError):
            BoundaryConfig(rank=0)
        with self.assertRaises(ValueError):
            BoundaryConfig(epsilon=2.0)


if __name__ == "__main__":
    unittest.main()
