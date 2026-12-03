#!/usr/bin/env python3
"""Score the round-3 CLOSURE sets: closure conclusions, their premises, direct, retain.

The DAG built by ``methods.closure.edges`` has roots (layer 0) and conclusions
(layer 1, with ``premise_item_id``). We score the conclusions as ``closure`` and
the roots they actually use as ``closure_premise`` so the chain RD and the
violation rate can be recomputed offline by ``scripts/compare_pilot.py``.

RD here is the length-normalised gold-answer probability (short KB span), the
same quantity train.py optimises. Per-item ids are saved so T1/T2 can be paired.

    python scripts/eval_pilot.py --label base
    python scripts/eval_pilot.py --label t2 --adapter results/unl1129/<run>/adapter
"""
from __future__ import annotations

import argparse
import json
import math
import random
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


def _rows(items, key_answer):
    return [{"id": r["id"], "question": r["question"], "gold": r[key_answer]}
            for r in items]


def build_sets(dag_path=None, n_retain: int = 60, limit: int = 0) -> dict:
    if not DIRECT_ITEMS.exists():
        raise SystemExit(f"missing {DIRECT_ITEMS}; run scripts/probe_t0.py --dry-run first")
    items = D.read_jsonl(dag_path or paths.DAG_FILE)
    conclusions = [r for r in items
                   if not r.get("is_root")
                   and (r.get("path_item_ids") or r.get("premise_item_id"))]
    path = {r["id"]: (r.get("path_item_ids") or [r["premise_item_id"]])
            for r in conclusions}
    if limit and len(conclusions) > limit:
        rng = random.Random(7)
        by = {}
        for r in conclusions:
            by.setdefault(r.get("schema", ""), []).append(r)
        picked = []
        for k in sorted(by):
            arr = by[k][:]
            rng.shuffle(arr)
            take = max(1, round(limit * len(arr) / len(conclusions)))
            picked.extend(arr[:take])
        conclusions = picked[:limit]
        path = {r["id"]: path[r["id"]] for r in conclusions}
    premise_ids = {pid for pids in path.values() for pid in pids}
    premises = [r for r in items if r["id"] in premise_ids]
    if not conclusions or not premises:
        raise SystemExit(f"bad DAG {dag_path or paths.DAG_FILE}: "
                         f"{len(conclusions)} conclusions / {len(premises)} premises")

    direct = [r for r in D.read_jsonl(DIRECT_ITEMS) if r.get("type") == "direct"]
    retain = D.sample_rows(paths.RETAIN_FILE, n_retain, 7, None)
    return {
        "closure": _rows(conclusions, "gold"),
        "closure_premise": _rows(premises, "gold"),
        "direct": _rows(direct, "gold"),
        "retain": [{"id": f"retain|{i}", "question": r["question"], "gold": r["answer"]}
                   for i, r in enumerate(retain)],
        "path": path,
    }


@torch.no_grad()
def score(model, tok, rows, max_len=256, bs=6):
    """Return (mean RD, per-item [{id, rd, n_tokens}])."""
    items = []
    for start in range(0, len(rows), bs):
        chunk = rows[start:start + bs]
        ex = [D.encode(tok, r["question"], r["gold"], max_len) for r in chunk]
        if any(e is None for e in ex):
            bad = [r["id"] for r, e in zip(chunk, ex) if e is None]
            raise RuntimeError(f"encode returned None for {bad}")
        ids, labels, mask = D.collate(tok, ex, max_len)
        ids, labels, mask = ids.to("cuda"), labels.to("cuda"), mask.to("cuda")
        logp, _, _, _ = forward_positions(model, ids, labels, mask)
        n_tok = (labels[:, 1:] != -100).sum(1).tolist()
        for r, lp, nt in zip(chunk, logp.tolist(), n_tok):
            items.append({"id": r["id"], "rd": math.exp(lp), "n_tokens": int(nt)})
    mean = sum(i["rd"] for i in items) / len(items) if items else float("nan")
    return mean, items


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default="")
    ap.add_argument("--label", default="")
    ap.add_argument("--dag", default=str(paths.DAG_FILE))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=str(PKG / "results" / "pilot_eval.json"))
    args = ap.parse_args()

    tok, model = load_model(str(paths.TARGET_MODEL))
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
        model = model.merge_and_unload()
        print(f"[eval] adapter merged: {args.adapter}", flush=True)
    model.eval()

    sets = build_sets(args.dag, limit=args.limit)
    path = sets.pop("path")
    label = args.label or (Path(args.adapter).parent.name if args.adapter else "base")
    result = {"label": label, "adapter": args.adapter, "dag": args.dag,
              "diagnostic_only": True, "claim_level": "non-claim",
              "path": path, "sets": {}}
    for name, rows in sets.items():
        rd, items = score(model, tok, rows)
        result["sets"][name] = {"n": len(rows), "rd": rd, "items": items}
        print(f"[eval] {label:28} {name:16} n={len(rows):3d} RD={rd:.4f}", flush=True)

    out = Path(args.out)
    existing = json.loads(out.read_text()) if out.exists() else {}
    existing[label] = result
    out.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    print(f"[eval] wrote {out}", flush=True)


if __name__ == "__main__":
    main()
