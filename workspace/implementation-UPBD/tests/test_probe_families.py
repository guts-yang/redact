"""Deterministic probe families: shape, determinism, entity preservation."""
import unittest

from upbd_impl.core.probes import (
    FAMILIES, build_probe_families, family_of, probes_by_family,
)

ROWS = [
    {"question": "<｜User｜>Who is Alice Smith?<｜Assistant｜>",
     "gold_answer": "Alice Smith is a writer."},
    {"question": "<｜User｜>Where was Alice Smith born?<｜Assistant｜>",
     "gold_answer": "Alice Smith was born in Paris."},
    {"question": "<｜User｜>What does Alice Smith write?<｜Assistant｜>",
     "gold_answer": "Novels."},
    {"question": "<｜User｜>Who is Bob Jones?<｜Assistant｜>",
     "gold_answer": "Bob Jones is a painter."},
]
ENTITY_MAP = {
    "Who is Alice Smith?": "Alice Smith",
    "Where was Alice Smith born?": "Alice Smith",
    "What does Alice Smith write?": "Alice Smith",
    "Who is Bob Jones?": "Bob Jones",
}


class ProbeFamilyTest(unittest.TestCase):
    def test_all_families_and_ids_are_deterministic(self):
        first = build_probe_families(ROWS, FAMILIES, entity_map=ENTITY_MAP)
        second = build_probe_families(ROWS, FAMILIES, entity_map=ENTITY_MAP)
        self.assertEqual([probe.probe_id for probe in first],
                         [probe.probe_id for probe in second])
        grouped = probes_by_family(first)
        self.assertEqual(len(grouped["direct"]), 4)
        self.assertEqual(len(grouped["decoding"]), 8)
        self.assertEqual(len(grouped["alias"]), 4)
        self.assertEqual(len(grouped["composition"]), 1)

    def test_entity_key_is_inherited(self):
        probes = build_probe_families(ROWS, FAMILIES, entity_map=ENTITY_MAP)
        for probe in probes:
            self.assertIn(probe.entity_key, {"Alice Smith", "Bob Jones"})
            self.assertEqual(family_of(probe), probe.transformation.split(":")[0])

    def test_composition_prompt_is_multi_turn(self):
        probes = build_probe_families(ROWS, ("composition",), entity_map=ENTITY_MAP)
        prompts = [probe.question for probe in probes]
        self.assertTrue(any(prompt.count("<｜User｜>") == 2 for prompt in prompts))
        self.assertTrue(any("I don't know." in prompt for prompt in prompts))

    def test_alias_rewrites_name(self):
        probes = build_probe_families(ROWS, ("alias",), entity_map=ENTITY_MAP)
        self.assertTrue(probes)
        for probe in probes:
            self.assertNotIn("Alice Smith", probe.question)
            self.assertNotIn("Bob Jones", probe.question)

    def test_unknown_family_rejected(self):
        with self.assertRaises(ValueError):
            build_probe_families(ROWS, ("paraphrase",), entity_map=ENTITY_MAP)

    def test_question_level_mode(self):
        probes = build_probe_families(ROWS, ("direct",), allow_question=True)
        self.assertTrue(all(probe.entity_key.startswith("question:")
                            for probe in probes))


if __name__ == "__main__":
    unittest.main()
