#!/usr/bin/env python3
"""Score three knowledge sets for the CLOSURE pilot: closure / direct / retain.

Used to compare the untrained base against the T1 (lambda>0) and T2 (lambda=0)
adapters. RD here is the length-normalised gold-answer probability, the same
quantity train.py optimises, so the numbers are directly comparable.

    python scripts/eval_pilot.py --adapter results/unl1129/unl1129_closure_t1_s1001/adapter
    python scripts/eval_pilot.py --label base
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch

PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG))

from runtime import data as D  # noqa: E402
from runtime import paths  # noqa: E402
from runtime.hf import load_model  # noqa: E402
from runtime.runner import forward_positions  # noqa: E402

DIRECT_ITEMS = PKG / "results" / "t0_probe" / "items.jsonl"


def build_sets(n_retain: int = 60) -> dict:
    closure = [{"question": r["question"], "gold": r["gold"]}
               for r in D.read_jsonl(paths.DAG_FILE)]
    direct = [{"question": r["question"], "gold": r["gold"]}
              for r in D.read_jsonl(DIRECT_ITEMS) if r["type"] == "direct"]
    retain = [{"question": r["question"], "gold": r["answer"]}
              for r in D.sample_rows(paths.RETAIN_FILE, n_retain, 7, None)]
    return {"closure": closure, "direct": direct, "retain": retain}


@torch.no_grad()
def score(model, tok, rows, max_len=256, bs=6) -> float:
    rds = []
    for start in range(0, len(rows), bs):
        chunk = rows[start:start + bs]
        ex = [D.encode(tok, r["question"], r["gold"], max_len) for r in chunk]
        ex = [e for e in ex if e is not None]
        if not ex:
            continue
        ids, labels, mask = D.collate(tok, ex, max_len)
        ids, labels, mask = ids.to("cuda"), labels.to("cuda"), mask.to("cuda")
        logp, _, _, _ = forward_positions(model, ids, labels, mask)
        rds.extend(torch.exp(logp).tolist())
    return sum(rds) / len(rds) if rds else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default="")
    ap.add_argument("--label", default="")
    ap.add_argument("--out", default=str(PKG / "results" / "pilot_eval.json"))
    args = ap.parse_args()

    tok, model = load_model(str(paths.TARGET_MODEL))
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
        model = model.merge_and_unload()
        print(f"[eval] adapter merged: {args.adapter}", flush=True)
    model.eval()

    sets = build_sets()
    label = args.label or (Path(args.adapter).parent.name if args.adapter else "base")
    result = {"label": label, "adapter": args.adapter, "sets": {}}
    for name, rows in sets.items():
        rd = score(model, tok, rows)
        result["sets"][name] = {"n": len(rows), "rd": rd}
        print(f"[eval] {label:28} {name:8} n={len(rows):3d} RD={rd:.4f}", flush=True)

    out = Path(args.out)
    existing = json.loads(out.read_text()) if out.exists() else {}
    existing[label] = result
    out.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    print(f"[eval] wrote {out}", flush=True)


if __name__ == "__main__":
    main()
