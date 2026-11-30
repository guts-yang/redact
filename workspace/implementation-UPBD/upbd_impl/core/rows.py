"""Row-level helpers shared by core probes and the data runtime."""
from __future__ import annotations

from typing import Mapping

ENTITY_COLUMNS = ("entity_key", "entity", "subject", "author", "name")


def normalize_question(text: str) -> str:
    return (text or "").replace("<｜User｜>", "").replace("<｜Assistant｜>", "").strip()


def entity_key_for(row: Mapping, entity_map: Mapping[str, str] | None = None, *,
                   allow_question: bool = False) -> str:
    for key in ENTITY_COLUMNS:
        value = (row.get(key) or "").strip()
        if value:
            return value
    question = normalize_question(row.get("question") or "")
    if entity_map is not None:
        if question not in entity_map:
            raise KeyError(f"no entity mapping for question: {question[:120]}")
        return entity_map[question]
    if allow_question:
        if not question:
            raise ValueError("question-level split requires a non-empty question")
        return "question:" + question
    raise ValueError(
        "strict splitting requires an entity column or UPBD_IMPL_ENTITY_MAP_JSON")
