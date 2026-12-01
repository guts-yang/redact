"""Data loading, prompt construction, and batching for the 1129 runs."""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import torch

from .hf import chat_prompt


def read_jsonl(path) -> List[dict]:
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def sample_rows(path, n: int, seed: int, task_id: Optional[str] = "1") -> List[dict]:
    rows = read_jsonl(path)
    if task_id is not None:
        rows = [r for r in rows if str(r.get("task_id", "")) == str(task_id)]
    rng = random.Random(seed)
    rng.shuffle(rows)
    return rows[:n] if n > 0 else []


def encode(tok, question: str, answer: str, max_len: int):
    """Prompt + answer tokens; loss only on the answer. Returns (ids, labels)."""
    pid = tok(chat_prompt(question), add_special_tokens=True)["input_ids"]
    aid = tok(answer, add_special_tokens=False)["input_ids"]
    if not aid:
        return None
    budget = max_len - len(aid)
    if budget < 16:
        aid = aid[: max(1, max_len - 16)]
        budget = max_len - len(aid)
    if len(pid) > budget:
        pid = pid[-budget:]
    return pid + aid, [-100] * len(pid) + aid


def collate(tok, examples: Sequence[Tuple[List[int], List[int]]], max_len: int):
    ids = torch.full((len(examples), max_len), tok.pad_token_id, dtype=torch.long)
    labels = torch.full((len(examples), max_len), -100, dtype=torch.long)
    mask = torch.zeros((len(examples), max_len), dtype=torch.long)
    for i, (seq, lab) in enumerate(examples):
        n = min(len(seq), max_len)
        ids[i, :n] = torch.tensor(seq[:n], dtype=torch.long)
        labels[i, :n] = torch.tensor(lab[:n], dtype=torch.long)
        mask[i, :n] = 1
    return ids, labels, mask


def author_of(row: dict, names: Sequence[str]) -> Optional[str]:
    hits = [n for n in names if n in row.get("answer", "")]
    return hits[0] if len(hits) == 1 else None
