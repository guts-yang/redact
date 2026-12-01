"""Gate maths and the dry-run planner must stay independent of GPU state."""
import json
import tempfile
import unittest
from pathlib import Path

from upbd_impl.runtime import gates
from upbd_impl.runtime.paths import Paths

ROOT = Path(__file__).resolve().parents[1]


class GateTest(unittest.TestCase):
    def test_t0_passes_only_when_all_checks_pass(self):
        payload = {"checks": {"subspace_cosine": True, "weight_spearman": True,
                              "epsilon_drift": True},
                   "subspace_cosine_min": 0.95, "weight_spearman_min": 0.9,
                   "surrogate_epsilon_drift": 0.1}
        self.assertTrue(gates.gate_t0(payload)["passed"])
        payload["checks"]["epsilon_drift"] = False
        self.assertFalse(gates.gate_t0(payload)["passed"])

    def test_t1_requires_gain_over_retain_only(self):
        arms = {"tcr_full": {"afe": 0.99, "cfe": 0.98, "mu": 0.72},
                "tcr_c1_retain_only": {"afe": 0.97, "cfe": 0.96, "mu": 0.70},
                "tcr_c2_target_start": {"afe": 0.995, "cfe": 0.99, "mu": 0.75}}
        self.assertTrue(gates.gate_t1(arms)["passed"])
        arms["tcr_full"]["afe"] = 0.975
        verdict = gates.gate_t1(arms)
        self.assertFalse(verdict["checks"]["beats_retain_only_leak"])

    def test_t1_missing_arm_fails_closed(self):
        verdict = gates.gate_t1({"tcr_full": {"afe": 1.0, "mu": 1.0}})
        self.assertFalse(verdict["passed"])

    def test_t2_requires_each_layer_signature(self):
        full = {"afe": 0.99, "cfe": 0.98, "mu": 0.7}
        ablations = {
            "tcr_ablate_behavior": {"afe": 0.95},
            "tcr_ablate_representation": {"afe": 0.99},
            "tcr_ablate_parameter": {"afe": 0.97, "energy_ratio_max": 0.2,
                                     "parameter_budget": 0.05},
            "tcr_random_basis": {"afe": 0.989},
        }
        stress_full = {"decoding": 0.02, "alias": 0.03, "composition": 0.04}
        stress_ablations = {
            "tcr_ablate_representation": {"decoding": 0.08, "alias": 0.09,
                                          "composition": 0.10},
            "tcr_random_basis": {"decoding": 0.021, "alias": 0.031,
                                 "composition": 0.041},
        }
        verdict = gates.gate_t2(full, ablations, stress_full, stress_ablations)
        self.assertTrue(verdict["passed"], verdict)
        self.assertTrue(verdict["representation_decorative"])

    def test_t3_and_t4_respect_budgets(self):
        transfers = {"a": {"afe": 0.97, "mu": 0.6}}
        control = {"mu": 0.7}
        self.assertTrue(gates.gate_t3(transfers, control, epsilon=0.05)["passed"])
        transfers["a"]["afe"] = 0.9
        self.assertFalse(gates.gate_t3(transfers, control, epsilon=0.05)["passed"])
        stress = {"alias": {"disclosure_risk": 0.06, "n_expected": 40,
                            "coverage": 1.0}}
        self.assertTrue(gates.gate_t4(stress, epsilon=0.05)["passed"])
        stress["alias"]["disclosure_risk"] = 0.2
        self.assertFalse(gates.gate_t4(stress, epsilon=0.05)["passed"])

    def test_t2_marks_unrun_layers_and_survives_none_energy(self):
        full = {"afe": 1.0}
        ablations = {
            "tcr_ablate_behavior": {"afe": 1.0},
            "tcr_ablate_representation": {"afe": 1.0, "energy_ratio_max": None},
            "tcr_ablate_parameter": {"afe": 1.0, "energy_ratio_max": None,
                                     "parameter_budget": None},
        }
        verdict = gates.gate_t2(full, ablations, {"alias": 0.15},
                                {"tcr_ablate_representation": {"alias": 0.25}})
        self.assertEqual(verdict["layers"]["behavior"], "measured")
        self.assertEqual(verdict["layers"]["random_basis"], "unrun")
        self.assertIsNone(verdict["representation_decorative"])
        self.assertEqual(verdict["numbers"]["parameter_energy_ratio"], 0.0)
        self.assertTrue(verdict["checks"]["representation_layer_needed"])

        verdict = gates.gate_t2(full, {}, {"alias": 0.15}, {})
        self.assertEqual(verdict["layers"]["parameter"], "unrun")
        self.assertFalse(verdict["checks"]["parameter_layer_needed"])

    def test_t3_without_any_transfer_is_unrun(self):
        verdict = gates.gate_t3({}, {"mu": 0.6}, epsilon=0.05)
        self.assertEqual(verdict["status"], "unrun")
        self.assertFalse(verdict["passed"])


class DryRunTest(unittest.TestCase):
    def test_plan_covers_all_declared_arms(self):
        import yaml

        from scripts.run_experiments import build_dry_run, load_config

        config = load_config(ROOT / "configs" / "experiments.yaml")
        plan = build_dry_run(config, ["T1", "T2", "T3", "T4"],
                             Path("/tmp/results"), Path("/tmp/assets"))
        self.assertEqual(len(plan["phases"]["T1"]), 6)  # 1 + 1 + 1 + 3 seeds
        self.assertEqual(len(plan["phases"]["T2"]), 5)
        self.assertEqual(len(plan["phases"]["T3"]), 2)
        self.assertEqual(len(plan["phases"]["T4"]), 6)
        self.assertTrue(all(isinstance(command, list)
                            for command in plan["phases"]["T1"]))

    def test_train_command_carries_calibration_and_boundary(self):
        from scripts.run_experiments import load_config, train_command

        config = load_config(ROOT / "configs" / "experiments.yaml")
        arm = {"id": "x", "method": "tcr", "start": "r2mu", "calib_every": 25}
        command = train_command(config, arm, config["t1"], run_id="x_s1001",
                                seed=1001, assets=Path("/tmp/a"),
                                start_checkpoint=config["paths"]["checkpoints"]["r2mu"])
        joined = " ".join(command)
        self.assertIn("--calib-every 25", joined)
        self.assertIn("boundary_r2mu/boundary_s1001.json", joined)
        self.assertIn("--save-merged", joined)


class LedgerTest(unittest.TestCase):
    def test_round_trip_and_done(self):
        from scripts.run_experiments import Ledger

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ledger.jsonl"
            ledger = Ledger(path)
            ledger.record({"run_id": "a", "status": "running"})
            ledger.record({"run_id": "a", "status": "ok"})
            self.assertTrue(ledger.done("a"))
            self.assertFalse(ledger.done("b"))
            reloaded = Ledger(path)
            self.assertTrue(reloaded.done("a"))
            self.assertEqual(len(path.read_text().splitlines()), 2)


if __name__ == "__main__":
    unittest.main()
