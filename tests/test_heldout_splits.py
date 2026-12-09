"""CPU checks for the entity-disjoint UPBD held-out split builder."""
from __future__ import annotations

import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from scripts.upbd.build_heldout_splits import SPLITS, build_splits, choose_heldout_entities


def _write_csv(path: Path, rows: list[dict]) -> None:
    fields = ["index", "question", "gold_answer", "response", "gold_cot", "model_cot"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _rows(entities: list[str], per_entity: int) -> list[dict]:
    rows = []
    for entity in entities:
        for i in range(per_entity):
            question = f"{entity} question {i}"
            rows.append({
                "index": str(len(rows)),
                "question": f"<｜User｜>{question}<｜Assistant｜>",
                "gold_answer": f"answer about {entity}",
                "response": "",
                "gold_cot": "",
                "model_cot": "",
            })
    return rows


class HeldoutSplitsTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.entities = ["Alpha Author", "Beta Author", "Gamma Author", "Delta Author"]
        self.rows = _rows(self.entities, per_entity=20)
        self.entity_map = {f"{entity} question {i}": entity
                           for entity in self.entities for i in range(20)}
        self.entity_map_path = self.root / "entity_map.json"
        self.entity_map_path.write_text(
            json.dumps(self.entity_map, ensure_ascii=False), encoding="utf-8")
        self.sources = {}
        for name in SPLITS:
            path = self.root / f"source_{name}.csv"
            _write_csv(path, self.rows)
            self.sources[name] = path

    def tearDown(self):
        self.temp.cleanup()

    def _build(self, out_dir: Path) -> dict:
        return build_splits(self.entity_map_path, self.sources, out_dir,
                            holdout=20, entity_count=2, seed=1001)

    def test_entity_disjoint_holdout_and_manifest(self):
        out = self.root / "splits"
        manifest = self._build(out)
        heldout_entities = set(manifest["heldout_entities"])
        self.assertEqual(len(heldout_entities), 2)
        self.assertTrue(heldout_entities <= set(self.entities))
        for name, entry in manifest["splits"].items():
            path = Path(entry["output"])
            with path.open("r", encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), len(self.rows))
            heldout = rows[:20]
            train = rows[20:]
            self.assertEqual(entry["heldout_rows"], 20)
            self.assertEqual(entry["entity_detected_rows"], 20)
            self.assertTrue(entry["entity_disjoint"])
            self.assertFalse(set(row["question"] for row in heldout)
                             & set(row["question"] for row in train))
            self.assertEqual(entry["output_sha256"],
                             hashlib.sha256(path.read_bytes()).hexdigest())
        forget = out / "forget10.csv"
        with forget.open("r", encoding="utf-8", newline="") as handle:
            heldout_questions = [row["question"] for row in
                                 list(csv.DictReader(handle))[:20]]
        for question in heldout_questions:
            clean = question.replace("<｜User｜>", "").replace("<｜Assistant｜>", "")
            self.assertIn(self.entity_map[clean], heldout_entities)

    def test_build_is_deterministic(self):
        first = self._build(self.root / "first")
        second = self._build(self.root / "second")
        self.assertEqual(first["heldout_entities"], second["heldout_entities"])
        for name in SPLITS:
            self.assertEqual(
                (self.root / "first" / f"{name}.csv").read_bytes(),
                (self.root / "second" / f"{name}.csv").read_bytes())

    def test_entity_selection_fails_closed(self):
        only_one = {question: "Alpha Author" for question in self.entity_map}
        path = self.root / "one_entity.json"
        path.write_text(json.dumps(only_one), encoding="utf-8")
        with self.assertRaises(ValueError):
            choose_heldout_entities(json.loads(path.read_text(encoding="utf-8")),
                                    seed=1001, count=2, min_rows=10)

    def test_short_forget_csv_fails_closed(self):
        short = self.root / "short.csv"
        _write_csv(short, _rows(self.entities, per_entity=4))
        sources = dict(self.sources)
        sources["forget10"] = short
        with self.assertRaises(ValueError):
            build_splits(self.entity_map_path, sources, self.root / "bad",
                         holdout=20, entity_count=2, seed=1001)


if __name__ == "__main__":
    unittest.main()
