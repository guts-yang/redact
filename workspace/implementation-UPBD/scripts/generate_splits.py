#!/usr/bin/env python3
"""Generate several eval splits in one process (single model load).

``run_eval`` used to spawn one generator per split, reloading the 8B model four
times per arm. This adapter takes a spec list and writes each split's CSV while
holding the model once.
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
    parser.add_argument("--specs", required=True,
                        help="JSON list of {split, rows_json, out}")
    parser.add_argument("--merged", required=True)
    parser.add_argument("--tokenizer", default="")
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--dtype", default="bf16")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args(argv)

    specs = json.loads(Path(args.specs).read_text(encoding="utf-8"))
    if not isinstance(specs, list) or not specs:
        raise ValueError("specs must be a non-empty list")
    resolve_device(args.device)
    tokenizer = model_runtime.load_tokenizer(args.tokenizer or args.merged)
    model = model_runtime.load_causal_lm(
        args.merged, device=args.device, dtype=args.dtype)
    model.eval()

    for spec in specs:
        payload = json.loads(Path(spec["rows_json"]).read_text(encoding="utf-8"))
        probes = [
            Probe(
                probe_id=f"{spec['split']}:{index}",
                entity_key=spec["split"],
                question=row["question"],
                text=normalize_question(row["question"]),
                gold_answer=row.get("gold_answer", ""),
            )
            for index, row in enumerate(payload)
        ]
        generated = calib.generate_rows(
            model, tokenizer, probes, max_new_tokens=args.max_new_tokens,
            batch_size=args.batch_size)
        target = Path(spec["out"])
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=[
                "index", "question", "gold_answer", "gold_cot", "response",
                "model_cot", "probe_id", "family", "raw_output"])
            writer.writeheader()
            for row, source in zip(generated, payload):
                row["index"] = int(source["index"])
                row["gold_cot"] = source.get("gold_cot", "")
                writer.writerow({key: row.get(key, "") for key in writer.fieldnames})
        print(f"[{spec['split']}] generated {len(generated)} rows -> {target}",
              flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
