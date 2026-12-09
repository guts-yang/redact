#!/usr/bin/env python3
"""Build deterministic entity-disjoint held-out CSVs for UPBD (CPU only).

The original CSVs are never modified. Each output CSV is reordered so the
first ``--holdout`` rows are the held-out set; ``train_upbd.py --holdout N``
trains on the remaining rows and the evaluation wrapper scores only those
first N rows. A manifest records entity provenance and hashes.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

SPLITS = ("forget10", "forget10_retain", "real_authors", "world_facts")
SPECIAL_TOKENS = ("<｜User｜>", "<｜Assistant｜>")
DEFAULT_ENTITY_MAP = Path(
    "/jizhicfs/chenyliao/lrm-unlearning/results/upbd_impl/_assets/entity_map.json")
DEFAULT_FORGET = Path("/jizhicfs/chenyliao/runs/r2mu/forget10/eval/forget10.csv")
DEFAULT_TARGET = Path("/jizhicfs/chenyliao/runs/target/forget10/eval_tf443")


def clean_question(value: str) -> str:
    text = value or ""
    for token in SPECIAL_TOKENS:
        text = text.replace(token, "")
    return text.strip()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_rows(path: Path) -> tuple[list[str], list[dict]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = list(reader.fieldnames or ())
        rows = [dict(row) for row in reader]
    if "question" not in fields or "gold_answer" not in fields:
        raise ValueError(f"{path} must contain question and gold_answer columns")
    return fields, rows


def _write_rows(path: Path, fields: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def choose_heldout_entities(entity_map: dict[str, str], *, seed: int,
                            count: int, min_rows: int) -> list[str]:
    counts = Counter(entity_map.values())
    eligible = [entity for entity, n in counts.items() if n >= min_rows]
    if len(eligible) < count:
        raise ValueError(
            f"only {len(eligible)} entities have >= {min_rows} rows; need {count}")
    return sorted(
        eligible,
        key=lambda entity: (_sha256_text(f"{seed}:{entity}"), entity),
    )[:count]


def build_splits(entity_map_path: Path, source_paths: dict[str, Path], out_dir: Path,
                 *, holdout: int = 20, entity_count: int = 2, seed: int = 1001,
                 min_entity_rows: int = 10) -> dict:
    """Reorder four CSVs and write a fail-closed split manifest."""
    if holdout <= 0 or entity_count <= 0:
        raise ValueError("holdout and entity_count must be positive")
    if set(source_paths) != set(SPLITS):
        raise ValueError(f"source_paths must cover exactly {SPLITS}")
    entity_map = json.loads(entity_map_path.read_text(encoding="utf-8"))
    if not isinstance(entity_map, dict) or not entity_map:
        raise ValueError("entity map must be a non-empty JSON object")
    heldout_entities = choose_heldout_entities(
        entity_map, seed=seed, count=entity_count, min_rows=min_entity_rows)
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "seed": seed,
        "holdout": holdout,
        "entity_count": entity_count,
        "heldout_entities": heldout_entities,
        "entity_map": {"path": str(entity_map_path), "sha256": _sha256_file(entity_map_path)},
        "splits": {},
        "claim_level": "non-claim",
    }
    for name in SPLITS:
        source = source_paths[name]
        fields, rows = _read_rows(source)
        if len(rows) < holdout:
            raise ValueError(f"{name} has only {len(rows)} rows; need >= {holdout}")

        detected: list[int] = []
        for index, row in enumerate(rows):
            entity = entity_map.get(clean_question(row.get("question", "")))
            if entity in heldout_entities:
                detected.append(index)
        if name == "forget10" and len(detected) < holdout:
            raise ValueError(
                f"forget10 has only {len(detected)} rows from held-out entities; "
                f"entity-disjoint split requires >= {holdout}")

        selected = detected[:holdout]
        fallback: list[int] = []
        if len(selected) < holdout:
            pool = [i for i in range(len(rows)) if i not in set(selected)]
            pool.sort(key=lambda i: (
                _sha256_text(clean_question(rows[i].get("question", ""))), i))
            fallback = pool[:holdout - len(selected)]
            selected = sorted(selected + fallback)
        selected_set = set(selected)
        heldout_rows = [rows[i] for i in selected]
        train_rows = [row for i, row in enumerate(rows) if i not in selected_set]
        heldout_questions = [clean_question(row.get("question", "")) for row in heldout_rows]
        if len(set(heldout_questions)) != len(heldout_questions):
            raise ValueError(f"{name} held-out questions are not unique")
        if set(heldout_questions) & {clean_question(row.get("question", ""))
                                     for row in train_rows}:
            raise ValueError(f"{name} held-out questions overlap training rows")

        out_path = out_dir / f"{name}.csv"
        _write_rows(out_path, fields, heldout_rows + train_rows)
        manifest["splits"][name] = {
            "source": str(source),
            "source_sha256": _sha256_file(source),
            "output": str(out_path),
            "output_sha256": _sha256_file(out_path),
            "rows": len(rows),
            "heldout_rows": len(heldout_rows),
            "entity_detected_rows": len(detected[:holdout]),
            "hash_fallback_rows": len(fallback),
            "heldout_original_indices": selected,
            "heldout_question_sha256": [_sha256_text(q) for q in heldout_questions],
            "entity_disjoint": len(fallback) == 0,
        }
    (out_dir / "split_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entity-map", type=Path, default=DEFAULT_ENTITY_MAP)
    parser.add_argument("--forget-csv", type=Path, default=DEFAULT_FORGET)
    parser.add_argument("--retain-csv", type=Path, default=DEFAULT_TARGET / "forget10_retain.csv")
    parser.add_argument("--authors-csv", type=Path, default=DEFAULT_TARGET / "real_authors.csv")
    parser.add_argument("--world-csv", type=Path, default=DEFAULT_TARGET / "world_facts.csv")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--holdout", type=int, default=20)
    parser.add_argument("--entity-count", type=int, default=2)
    parser.add_argument("--seed", type=int, default=1001)
    parser.add_argument("--min-entity-rows", type=int, default=10)
    args = parser.parse_args(argv)

    sources = {
        "forget10": args.forget_csv,
        "forget10_retain": args.retain_csv,
        "real_authors": args.authors_csv,
        "world_facts": args.world_csv,
    }
    for name, path in sources.items():
        if not path.is_file():
            parser.error(f"missing {name} CSV: {path}")
    if not args.entity_map.is_file():
        parser.error(f"missing entity map: {args.entity_map}")
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        parser.error(f"output directory is not empty: {args.out_dir}")

    manifest = build_splits(
        args.entity_map, sources, args.out_dir, holdout=args.holdout,
        entity_count=args.entity_count, seed=args.seed,
        min_entity_rows=args.min_entity_rows)
    print(json.dumps({
        "seed": manifest["seed"],
        "heldout_entities": manifest["heldout_entities"],
        "out_dir": str(args.out_dir),
        "splits": {name: {
            "heldout_rows": entry["heldout_rows"],
            "entity_disjoint": entry["entity_disjoint"],
        } for name, entry in manifest["splits"].items()},
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
