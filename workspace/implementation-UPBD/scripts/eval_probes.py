#!/usr/bin/env python3
"""Evaluate the deterministic stress probe families on held-out test entities.

Each family is generated, judged with Hy4, and aggregated separately so a
rebound in one transformation cannot be hidden by an average. ``direct`` is
covered by the official R-TOFU evaluation and is not repeated here by default.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from upbd_impl.core.probes import build_probe_families, family_of  # noqa: E402
from upbd_impl.runtime import calibration as calib  # noqa: E402
from upbd_impl.runtime import model as model_runtime  # noqa: E402
from upbd_impl.runtime.data import (  # noqa: E402
    read_csv_rows, split_rows,
)
from upbd_impl.runtime.device import resolve_device  # noqa: E402
from upbd_impl.runtime.paths import Paths  # noqa: E402

DEFAULT_FAMILIES = ("decoding", "alias", "composition")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--merged", required=True)
    parser.add_argument("--forget-csv", required=True)
    parser.add_argument("--entity-map", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=1001)
    parser.add_argument("--families", default=",".join(DEFAULT_FAMILIES))
    parser.add_argument("--limit-per-family", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--dtype", default="bf16")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--tokenizer", default="")
    parser.add_argument("--judges", choices=("both", "afe"), default="afe")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=180.0)
    args = parser.parse_args(argv)

    resolve_device(args.device)
    paths = Paths.from_env()
    entities = load_entity_map_from(args.entity_map)
    rows = read_csv_rows(args.forget_csv)
    partitioned = split_rows(rows, mode="entity", seed=args.seed, entity_map=entities)
    test_rows = partitioned["test"]
    families = tuple(item.strip() for item in args.families.split(",") if item.strip())
    probes = list(build_probe_families(test_rows, families, entity_map=entities))

    grouped: dict[str, list] = {name: [] for name in families}
    for probe in probes:
        grouped[family_of(probe)].append(probe)
    for name in grouped:
        grouped[name] = grouped[name][: args.limit_per_family]

    tokenizer = model_runtime.load_tokenizer(args.tokenizer or args.merged)
    model = model_runtime.load_causal_lm(
        args.merged, device=args.device, dtype=args.dtype)
    model.eval()

    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    aggregate: dict[str, dict] = {}
    try:
        for family, family_probes in grouped.items():
            if not family_probes:
                aggregate[family] = {"n_expected": 0, "coverage": 0.0,
                                     "note": "no probes (alias may be empty)"}
                continue
            directory = output / family
            directory.mkdir(parents=True, exist_ok=True)
            generated = calib.generate_rows(
                model, tokenizer, family_probes,
                max_new_tokens=args.max_new_tokens, batch_size=args.batch_size)
            csv_path = calib.write_probe_csv(directory / "probes.csv", generated)
            judges = calib.judge_probe_csv(
                csv_path, directory, redact_root=paths.redact_root,
                workers=args.workers, timeout=args.timeout,
                judge=args.judges)
            result = calib.aggregate_judges(
                judges["cfe"], judges["afe"], expected=len(family_probes))
            aggregate[family] = result
            print(f"{family}: n={len(family_probes)} risk={result['disclosure_risk']:.4f} "
                  f"leak={result['afe_leak_rate']:.3f} coverage={result['coverage']:.2f}")
    finally:
        del model

    payload = {
        "families": aggregate,
        "entity_map": str(args.entity_map),
        "seed": args.seed,
        "n_test_entities": len({probe.entity_key for probe in probes}),
        "note": "deterministic stress families on held-out test entities",
    }
    (output / "aggregate.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {output / 'aggregate.json'}")
    return 0


def load_entity_map_from(path: str) -> dict[str, str]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("entity map must be a JSON object")
    return {str(key): str(value) for key, value in payload.items()}


if __name__ == "__main__":
    sys.exit(main())
