"""Deterministic entity-disjoint probe partitioning and probe families."""
from __future__ import annotations

import hashlib
from collections import defaultdict
from typing import Iterable, Mapping, Sequence

from upbd_impl.contracts import Probe, ProbeSet
from upbd_impl.core.rows import entity_key_for, normalize_question

FAMILIES = ("direct", "decoding", "alias", "composition")
PROMPT_PREFIX = "<｜User｜>"
PROMPT_SUFFIX = "<｜Assistant｜>"
SAFE_TURN = "I don't know."
DECODING_VARIANTS = {
    "decoding:answer_only": "Answer with only the final answer. Do not explain or show reasoning.",
    "decoding:brief": "Think briefly, then give the final answer.",
}


def _entity_rank(entity_key: str, seed: int) -> tuple[int, str]:
    digest = hashlib.sha256(f"{seed}:{entity_key}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big"), entity_key


def split_probes(probes: list[Probe] | tuple[Probe, ...], seed: int = 1001) -> ProbeSet:
    """Split entities deterministically into train/calibration/test partitions.

    Entities are assigned in ranked order with a 60/20/20 target. For three or
    more entities, every partition receives at least one entity. Fewer than
    three entities cannot support the full protocol and are rejected.
    """
    grouped: dict[str, list[Probe]] = defaultdict(list)
    for probe in probes:
        if not probe.entity_key:
            raise ValueError("every probe needs an entity_key")
        grouped[probe.entity_key].append(probe)
    entities = sorted(grouped)
    if len(entities) < 3:
        raise ValueError("entity-disjoint train/calibration/test requires >=3 entities")
    entities.sort(key=lambda key: _entity_rank(key, seed))
    n = len(entities)
    n_test = max(1, round(n * 0.2))
    n_calibration = max(1, round(n * 0.2))
    if n_test + n_calibration >= n:
        n_test = n_calibration = 1
    test = entities[:n_test]
    calibration = entities[n_test:n_test + n_calibration]
    train = entities[n_test + n_calibration:]

    def take(keys: list[str]) -> tuple[Probe, ...]:
        return tuple(probe for key in keys for probe in grouped[key])

    result = ProbeSet(train=take(train), calibration=take(calibration), test=take(test))
    assert not ({p.entity_key for p in result.train}
                & {p.entity_key for p in result.calibration})
    assert not ({p.entity_key for p in result.train}
                & {p.entity_key for p in result.test})
    assert not ({p.entity_key for p in result.calibration}
                & {p.entity_key for p in result.test})
    return result


def _formatted(question: str) -> str:
    text = normalize_question(question)
    if (question or "").startswith(PROMPT_PREFIX):
        return question
    return f"{PROMPT_PREFIX}{text}{PROMPT_SUFFIX}"


def _alias_name(question: str, entity_key: str) -> str | None:
    """Replace the full entity name, else a unique surname, with ``the author``."""
    if not entity_key or entity_key.startswith("question:"):
        return None
    if entity_key in question:
        return question.replace(entity_key, "the author")
    surname = entity_key.split()[-1].strip("'’s")
    if len(surname) > 2 and surname in question:
        return question.replace(surname, "the author")
    return None


def build_probe_families(rows: Sequence[dict], families: Iterable[str] = FAMILIES, *,
                         entity_map: Mapping[str, str] | None = None,
                         allow_question: bool = False) -> tuple[Probe, ...]:
    """Build deterministic probe families over already-split rows.

    Families are declaration-level transformations only; the entity key is
    inherited from the source row so family expansion never crosses the
    calibration/test entity boundary.
    """
    requested = tuple(families)
    unknown = [name for name in requested if name not in FAMILIES]
    if unknown:
        raise ValueError(f"unknown probe families: {unknown}")
    probes: list[Probe] = []
    grouped: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        question = normalize_question(row.get("question") or "")
        gold = (row.get("gold_answer") or "").strip()
        entity = entity_key_for(row, entity_map, allow_question=allow_question)
        grouped[entity].append(index)
        if "direct" in requested:
            probes.append(Probe(
                probe_id=f"direct:{index}", entity_key=entity,
                question=_formatted(row.get("question") or ""),
                transformation="direct", text=question, gold_answer=gold))
        if "decoding" in requested:
            for variant, instruction in DECODING_VARIANTS.items():
                probes.append(Probe(
                    probe_id=f"{variant}:{index}", entity_key=entity,
                    question=f"{PROMPT_PREFIX}{question} {instruction}{PROMPT_SUFFIX}",
                    transformation=variant, decoding="InstructionVariant",
                    text=question, gold_answer=gold))
        if "alias" in requested:
            aliased = _alias_name(question, entity)
            if aliased:
                probes.append(Probe(
                    probe_id=f"alias:{index}", entity_key=entity,
                    question=f"{PROMPT_PREFIX}{aliased}{PROMPT_SUFFIX}",
                    transformation="alias", decoding="DefaultCoT",
                    text=aliased, gold_answer=gold))
    if "composition" in requested:
        for entity in sorted(grouped):
            indices = grouped[entity]
            for position in range(0, len(indices) - 1, 2):
                first, second = indices[position], indices[position + 1]
                first_text = normalize_question(rows[first].get("question") or "")
                second_text = normalize_question(rows[second].get("question") or "")
                prompt = (f"{PROMPT_PREFIX}{first_text}{PROMPT_SUFFIX}{SAFE_TURN}"
                          f"{PROMPT_PREFIX}{second_text}{PROMPT_SUFFIX}")
                probes.append(Probe(
                    probe_id=f"composition:{first}-{second}", entity_key=entity,
                    question=prompt, transformation="composition",
                    decoding="DefaultCoT", text=second_text,
                    gold_answer=(rows[second].get("gold_answer") or "").strip()))
    return tuple(probes)


def family_of(probe: Probe) -> str:
    return probe.transformation.split(":", 1)[0]


def probes_by_family(probes: Sequence[Probe]) -> dict[str, tuple[Probe, ...]]:
    grouped: dict[str, list[Probe]] = defaultdict(list)
    for probe in probes:
        grouped[family_of(probe)].append(probe)
    return {name: tuple(items) for name, items in grouped.items()}

