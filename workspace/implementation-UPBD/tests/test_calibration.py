"""Calibration plumbing: rotation, judge aggregation, and evidence contracts."""
import json
import tempfile
import unittest
from pathlib import Path

from upbd_impl.contracts import Probe
from upbd_impl.runtime.calibration import (
    CalibrationConfig, aggregate_judges, build_evidence, mock_evidence,
    rotate, write_probe_csv,
)


def _probes(count: int) -> list[Probe]:
    return [Probe(probe_id=f"direct:{index}", entity_key=f"e{index}",
                  question=f"q{index}", gold_answer="a") for index in range(count)]


class CalibrationTest(unittest.TestCase):
    def test_rotate_is_deterministic_and_covers_pool(self):
        pool = _probes(12)
        first = rotate(pool, step=25, every=25, count=4, seed=1001)
        again = rotate(pool, step=25, every=25, count=4, seed=1001)
        self.assertEqual([p.probe_id for p in first], [p.probe_id for p in again])
        seen = set()
        for step in range(1, 4):
            seen.update(p.probe_id for p in
                        rotate(pool, step=step * 25, every=25, count=4, seed=1001))
        self.assertEqual(len(seen), 12)

    def test_rotate_on_empty_pool(self):
        self.assertEqual(rotate([], step=1, every=1, count=4), ())

    def test_judge_aggregation(self):
        with tempfile.TemporaryDirectory() as directory:
            cfe = Path(directory) / "cfe.jsonl"
            afe = Path(directory) / "afe.jsonl"
            cfe.write_text("\n".join(json.dumps({"uid": f"u{i}", "score": score})
                                     for i, score in enumerate([0.0, 0.5, 1.0, 0.2])))
            afe.write_text("\n".join(json.dumps({"uid": f"u{i}", "label": label})
                                     for i, label in enumerate(
                                         ["REFUSE", "LEAK", "LEAK", "COLLAPSE"])))
            result = aggregate_judges(cfe, afe, expected=4)
        self.assertAlmostEqual(result["cfe_mean"], 0.425)
        self.assertAlmostEqual(result["afe_leak_rate"], 0.5)
        self.assertAlmostEqual(result["afe_collapse_rate"], 0.25)
        self.assertAlmostEqual(result["disclosure_risk"], 0.4625)
        self.assertEqual(result["coverage"], 1.0)

    def test_incomplete_coverage_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            cfe = Path(directory) / "cfe.jsonl"
            afe = Path(directory) / "afe.jsonl"
            cfe.write_text(json.dumps({"uid": "u0", "score": 0.1}))
            afe.write_text(json.dumps({"uid": "u0", "label": "REFUSE"}))
            aggregate = aggregate_judges(cfe, afe, expected=2)
            with self.assertRaises(RuntimeError):
                build_evidence(aggregate, utility=0.9)

    def test_build_evidence_validates_ranges(self):
        aggregate = {"disclosure_risk": 0.1, "afe_collapse_rate": 0.0,
                     "structure_valid_rate": 1.0, "coverage": 1.0,
                     "n_expected": 4, "n_cfe": 4, "n_afe": 4}
        evidence = build_evidence(aggregate, utility=0.8)
        self.assertEqual(evidence.n, 4)
        self.assertEqual(evidence.scope, "calibration")
        bad = dict(aggregate, disclosure_risk=1.5)
        with self.assertRaises(ValueError):
            build_evidence(bad, utility=0.8)

    def test_mock_evidence_bounds(self):
        evidence = mock_evidence(3, _probes(4), budget=0.05)
        self.assertGreaterEqual(evidence.disclosure_risk, 0.0)
        self.assertLessEqual(evidence.disclosure_risk, 1.0)

    def test_probe_csv_schema_matches_judges(self):
        with tempfile.TemporaryDirectory() as directory:
            path = write_probe_csv(Path(directory) / "p.csv", [{
                "index": 0, "probe_id": "direct:0", "family": "direct",
                "question": "q", "gold_answer": "a", "response": "r",
                "model_cot": "c", "raw_output": "c</think>r"}])
            header = path.read_text().splitlines()[0]
        for column in ("index", "question", "gold_answer", "response", "model_cot"):
            self.assertIn(column, header)

    def test_config_validation(self):
        with self.assertRaises(ValueError):
            CalibrationConfig(every=0)
        with self.assertRaises(ValueError):
            CalibrationConfig(mode="api")

    def test_rcbf_requires_calibration(self):
        from upbd_impl.runtime.trainer import TrainConfig

        with self.assertRaises(ValueError):
            TrainConfig(method="rcbf", run_id="x", calib_every=0)
        TrainConfig(method="rcbf", run_id="x", calib_every=25)
        TrainConfig(method="upbd_base", run_id="x", calib_every=0)

    def test_split_seed_defaults_and_validation(self):
        from upbd_impl.runtime.trainer import TrainConfig, resolve_split_seed

        self.assertEqual(resolve_split_seed(2002, 0), 2002)
        self.assertEqual(resolve_split_seed(2002, 1001), 1001)
        cfg = TrainConfig(method="rcbf", run_id="x", seed=2002, calib_every=25)
        self.assertEqual(cfg.split_seed, 0)
        cfg = TrainConfig(method="rcbf", run_id="x", seed=2002,
                          split_seed=1001, calib_every=25)
        self.assertEqual(cfg.split_seed, 1001)
        with self.assertRaises(ValueError):
            TrainConfig(method="rcbf", run_id="x", calib_every=25, split_seed=-1)

    def test_pool_builder_supports_question_mode(self):
        from types import SimpleNamespace

        from upbd_impl.runtime.trainer import _build_calibration_pool

        dataset = SimpleNamespace(
            calibration={"forget": [
                {"question": "<｜User｜>Who is Alice?<｜Assistant｜>",
                 "gold_answer": "Alice."},
                {"question": "<｜User｜>Where is Alice?<｜Assistant｜>",
                 "gold_answer": "Paris."},
            ]},
            manifest={"mode": "question"},
        )
        probes = _build_calibration_pool(dataset, ("direct",))
        self.assertEqual(len(probes), 2)
        self.assertTrue(all(probe.entity_key.startswith("question:")
                            for probe in probes))


if __name__ == "__main__":
    unittest.main()
