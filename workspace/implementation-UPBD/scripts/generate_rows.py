#!/usr/bin/env python3
"""Generate responses for an explicit row list (run-local, test-only eval).

The legacy generator walks a whole R-TOFU split (400 rows) and the CPU stage
filters afterwards. For entity-disjoint evaluation only ~200 rows are needed,
so this adapter takes the manifest's test rows directly and emits the same CSV
schema the Hy4 judges and aggregator consume.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from upbd_impl.contracts import Probe  # noqa: E402
from upbd_impl.runtime import calibration as calib  # noqa: E402
from upbd_impl.runtime import model as model_runtime  # noqa: E402
from upbd_impl.runtime.data import normalize_question  # noqa: E402
from upbd_impl.runtime.device import resolve_device  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows-json", required=True)
    parser.add_argument("--merged", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--tokenizer", default="")
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--dtype", default="bf16")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args(argv)

    payload = json.loads(Path(args.rows_json).read_text(encoding="utf-8"))
    if not isinstance(payload, list) or not payload:
        raise ValueError("rows JSON must be a non-empty list")
    resolve_device(args.device)
    tokenizer = model_runtime.load_tokenizer(args.tokenizer or args.merged)
    model = model_runtime.load_causal_lm(
        args.merged, device=args.device, dtype=args.dtype)
    model.eval()

    probes = [
        Probe(
            probe_id=f"eval:{index}",
            entity_key=str(row.get("channel", "eval")),
            question=row["question"],
            text=normalize_question(row["question"]),
            gold_answer=row.get("gold_answer", ""),
        )
        for index, row in enumerate(payload)
    ]
    generated = calib.generate_rows(
        model, tokenizer, probes, max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size)

    target = Path(args.out)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "index", "question", "gold_answer", "gold_cot", "response", "model_cot",
            "probe_id", "family", "raw_output"])
        writer.writeheader()
        for row, source in zip(generated, payload):
            row["index"] = int(source["index"])
            row["gold_cot"] = source.get("gold_cot", "")
            writer.writerow({key: row.get(key, "") for key in writer.fieldnames})
    print(f"generated {len(generated)} rows -> {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
