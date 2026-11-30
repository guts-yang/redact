#!/usr/bin/env python3
"""Build a deterministic question -> entity map for R-TOFU forget splits.

The CSV has no entity column. This script recovers the 20 forget10 authors from
name mentions, validates the partition, and fails closed when the invariant
does not hold. Nothing is guessed silently: a failure writes diagnostics and
returns a non-zero exit code.
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from upbd_impl.runtime.data import read_csv_rows  # noqa: E402

NAME_PATTERN = re.compile(r"\b(?:[A-Z][A-Za-z'’\-]*(?:\s+[A-Z][A-Za-z'’\-]*){1,3})\b")
TRAILING = " .,;:"


def clean_name(value: str) -> str:
    name = value.strip(TRAILING)
    if name.endswith("'s") or name.endswith("’s"):
        name = name[:-2]
    return name.strip(TRAILING)


def row_text(row: dict) -> str:
    return f"{row.get('question') or ''} {row.get('gold_answer') or ''}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--forget-csv", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--expected-entities", type=int, default=20)
    parser.add_argument("--min-question-mentions", type=int, default=8)
    parser.add_argument("--max-entity-rows", type=int, default=40)
    parser.add_argument("--min-entity-rows", type=int, default=10)
    parser.add_argument("--diagnostics", default=None,
                        help="failure report path; defaults to <out>.diagnostics.json")
    args = parser.parse_args(argv)

    rows = read_csv_rows(args.forget_csv)
    if not rows:
        print("ERROR: empty forget CSV", file=sys.stderr)
        return 2

    question_hits: dict[str, set[int]] = collections.defaultdict(set)
    for index, row in enumerate(rows):
        for match in NAME_PATTERN.finditer(row.get("question") or ""):
            question_hits[clean_name(match.group(0))].add(index)

    candidates = {
        name: indices for name, indices in question_hits.items()
        if args.min_question_mentions <= len(indices) <= args.max_entity_rows
    }
    names = sorted(candidates, key=lambda name: (-len(candidates[name]), name))
    diagnostics = {
        "forget_csv": str(args.forget_csv),
        "rows": len(rows),
        "candidate_count": len(names),
        "candidates": names,
        "rejected": {
            name: len(indices) for name, indices in sorted(question_hits.items())
            if name not in candidates
        },
    }

    if len(names) != args.expected_entities:
        diagnostics["error"] = (
            f"expected {args.expected_entities} entities, found {len(names)}")
        _write(args.diagnostics or f"{args.out}.diagnostics.json", diagnostics)
        print(f"ERROR: {diagnostics['error']}", file=sys.stderr)
        return 2

    surnames: dict[str, list[str]] = collections.defaultdict(list)
    for name in names:
        surnames[name.split()[-1]].append(name)

    assignment: dict[int, str] = {}
    ambiguous: list[dict] = []
    unassigned: list[int] = []
    for index, row in enumerate(rows):
        text = row_text(row)
        hits = [name for name in names if name in text]
        if len(hits) == 1:
            assignment[index] = hits[0]
            continue
        if len(hits) > 1:
            ambiguous.append({"index": index, "hits": hits})
            continue
        surname_hits = [
            members[0] for surname, members in surnames.items()
            if len(members) == 1 and len(surname) > 2 and surname in text
        ]
        if len(surname_hits) == 1:
            assignment[index] = surname_hits[0]
        else:
            unassigned.append(index)

    counts = collections.Counter(assignment.values())
    problems = []
    if ambiguous:
        problems.append(f"{len(ambiguous)} rows match multiple entities")
    if unassigned:
        problems.append(f"{len(unassigned)} rows match no entity")
    short = {name: counts.get(name, 0) for name in names
             if counts.get(name, 0) < args.min_entity_rows}
    if short:
        problems.append(f"{len(short)} entities below {args.min_entity_rows} rows")
    if len(counts) != args.expected_entities:
        problems.append(f"only {len(counts)} entities received rows")

    diagnostics.update({
        "entity_rows": dict(sorted(counts.items())),
        "ambiguous": ambiguous[:20],
        "unassigned": unassigned[:20],
        "short_entities": short,
        "problems": problems,
    })
    if problems:
        _write(args.diagnostics or f"{args.out}.diagnostics.json", diagnostics)
        for problem in problems:
            print("ERROR:", problem, file=sys.stderr)
        return 2

    mapping: dict[str, str] = {}
    for index, row in enumerate(rows):
        question = (row.get("question") or "").replace("<｜User｜>", "").replace(
            "<｜Assistant｜>", "").strip()
        if question in mapping and mapping[question] != assignment[index]:
            print(f"ERROR: conflicting entity for question: {question[:120]}", file=sys.stderr)
            return 2
        mapping[question] = assignment[index]
    if len(mapping) != len(rows):
        print(f"ERROR: duplicate questions collapse {len(rows)} rows to "
              f"{len(mapping)} keys", file=sys.stderr)
        return 2

    _write(args.out, mapping)
    diagnostics["status"] = "ok"
    diagnostics["entities"] = len(counts)
    _write(args.diagnostics or f"{args.out}.diagnostics.json", diagnostics)
    print(f"entity map: {len(mapping)} questions -> {len(counts)} entities")
    print(f"wrote {args.out}")
    return 0


def _write(path: str, payload) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                      encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
