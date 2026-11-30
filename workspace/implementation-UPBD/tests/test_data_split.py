"""Entity-disjoint probe and attribution-control tests."""
import csv
import json
import os
import tempfile
import unittest
from pathlib import Path

from upbd_impl.contracts import Probe
from upbd_impl.core.controls import assert_matched, make_matched_controls
from upbd_impl.core.probes import split_probes
from upbd_impl.runtime.paths import Paths


class DataSplitTest(unittest.TestCase):
    def setUp(self):
        self.probes = [
            Probe(f"p{entity}-{variant}", f"entity-{entity}", "q", transformation=str(variant))
            for entity in range(8) for variant in range(2)
        ]

    def test_entity_partitions_are_disjoint_and_deterministic(self):
        first = split_probes(self.probes, seed=1001)
        second = split_probes(self.probes, seed=1001)
        self.assertEqual(first, second)
        train = {probe.entity_key for probe in first.train}
        calibration = {probe.entity_key for probe in first.calibration}
        test = {probe.entity_key for probe in first.test}
        self.assertFalse(train & calibration)
        self.assertFalse(train & test)
        self.assertFalse(calibration & test)
        self.assertTrue(train and calibration and test)
        self.assertEqual(len(first.train + first.calibration + first.test), len(self.probes))

    def test_too_few_entities_fail_closed(self):
        with self.assertRaises(ValueError):
            split_probes(self.probes[:2])

    def test_controls_are_matched(self):
        controls = make_matched_controls(
            unlearned_checkpoint="u", target_checkpoint="t",
            steps=8, lr=1e-4, seed=1001, max_len=256, lora_r=8)
        assert_matched(controls)
        self.assertNotEqual(controls["retain_only"].start_checkpoint,
                            controls["target_start"].start_checkpoint)

    def test_entity_mode_only_constrains_the_forget_channel(self):
        from upbd_impl.runtime.data import load_training_data

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runs = root / "runs"
            paths = {
                "forget": runs / "r2mu" / "forget10" / "eval" / "forget10.csv",
                "retain": runs / "target" / "forget10" / "eval_tf443" / "forget10_retain.csv",
                "authors": runs / "target" / "forget10" / "eval_tf443" / "real_authors.csv",
                "world": runs / "target" / "forget10" / "eval_tf443" / "world_facts.csv",
            }
            entity_map = {}
            for name, path in paths.items():
                path.parent.mkdir(parents=True, exist_ok=True)
                rows = []
                for index in range(8):
                    if name == "forget":
                        question = f"Who is Author{index}?"
                        entity_map[question] = f"entity-{index}"
                    else:
                        question = f"{name} question {index}?"
                    rows.append({"index": str(index), "question": question,
                                 "gold_answer": f"answer {index}",
                                 "response": "", "gold_cot": "", "model_cot": ""})
                with path.open("w", encoding="utf-8", newline="") as handle:
                    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
            map_path = root / "entity_map.json"
            map_path.write_text(json.dumps(entity_map), encoding="utf-8")
            previous = os.environ.get("UPBD_IMPL_ENTITY_MAP_JSON")
            os.environ["UPBD_IMPL_ENTITY_MAP_JSON"] = str(map_path)
            try:
                dataset = load_training_data(
                    Paths(asu_root=root, target_model=root / "t",
                          unlearned_model=root / "u", results=root / "res"),
                    split_mode="entity", seed=1001)
            finally:
                if previous is None:
                    os.environ.pop("UPBD_IMPL_ENTITY_MAP_JSON", None)
                else:
                    os.environ["UPBD_IMPL_ENTITY_MAP_JSON"] = previous
        self.assertTrue(dataset.manifest["scientific_valid"])
        forget_test = {entry["entity_key"]
                       for entry in dataset.manifest["channels"]["forget"]["test"]}
        forget_train = {entry["entity_key"]
                        for entry in dataset.manifest["channels"]["forget"]["train"]}
        self.assertFalse(forget_test & forget_train)
        self.assertTrue(all(entry["entity_key"].startswith("question:")
                            for entry in dataset.manifest["channels"]["retain"]["test"]))


if __name__ == "__main__":
    unittest.main()
