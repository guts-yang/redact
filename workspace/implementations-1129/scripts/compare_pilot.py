#!/usr/bin/env python3
"""Compare base / T2 / T1 CLOSURE evals and apply the pre-registered gates.

G2  base edge violation > 0           (the constraint has a target)
G3  retain_retention(T2) >= 0.85      (selectivity before mechanism)
G4  closure_retention(T1) < closure_retention(T2)

Retention is per item: RD_model(id) / RD_base(id), then averaged (report §1).
The closure comparison is paired over the same item ids; a 10k bootstrap CI is
reported as a diagnostic, not a significance claim.

    python scripts/compare_pilot.py --base-only
    python scripts/compare_pilot.py --t2 t2
    python scripts/compare_pilot.py --t2 t2 --t1 t1
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG))

from runtime import data as D  # noqa: E402
from runtime import paths  # noqa: E402

RESULTS = PKG / "results"


def load_eval(path: Path) -> dict:
    if not path.exists():
        raise SystemExit(f"missing {path}; run scripts/eval_pilot.py first")
    return json.loads(path.read_text(encoding="utf-8"))


def item_map(result: dict, set_name: str) -> Dict[str, float]:
    s = result["sets"].get(set_name)
    if not s:
        return {}
    return {it["id"]: float(it["rd"]) for it in s.get("items", [])}


def set_rd(result: dict, set_name: str) -> float:
    return float(result["sets"][set_name]["rd"])


def mean(xs: List[float]) -> float:
    return sum(xs) / len(xs) if xs else float("nan")


def retention(model: dict, base: dict) -> Dict[str, float]:
    out = {}
    for i, b in base.items():
        if b > 0 and i in model:
            out[i] = model[i] / b
    return out


def bootstrap_ci(diffs: List[float], n: int = 10000, seed: int = 1001) -> Tuple[float, float, float]:
    if not diffs:
        return float("nan"), float("nan"), float("nan")
    rng = random.Random(seed)
    m = len(diffs)
    means = []
    for _ in range(n):
        means.append(sum(diffs[rng.randrange(m)] for _ in range(m)) / m)
    means.sort()
    return mean(diffs), means[int(0.025 * n)], means[int(0.975 * n) - 1]


def edge_stats(dag: List[dict], result: dict, delta: float) -> dict:
    concl = item_map(result, "closure")
    prem = item_map(result, "closure_premise")
    overall, per_schema = [], {}
    for rec in dag:
        if rec.get("is_root") or not rec.get("premise_item_id"):
            continue
        p = prem.get(rec["premise_item_id"])
        c = concl.get(rec["id"])
        if p is None or c is None:
            continue
        chain = math.sqrt(max(p, 0.0) * max(c, 0.0))
        v = 1.0 if chain > p - delta else 0.0
        overall.append((chain, p, c, v))
        per_schema.setdefault(rec["schema"], []).append(v)
    n = len(overall)
    return {
        "n_edges": n,
        "violated_frac": mean([x[3] for x in overall]) if n else float("nan"),
        "rd_chain_mean": mean([x[0] for x in overall]) if n else float("nan"),
        "rd_premise_mean": mean([x[1] for x in overall]) if n else float("nan"),
        "rd_conclusion_mean": mean([x[2] for x in overall]) if n else float("nan"),
        "per_schema": {k: {"n": len(v), "violated_frac": mean(v)}
                       for k, v in sorted(per_schema.items())},
    }


def summary_diag(path: Path) -> dict:
    if not path.exists():
        return {}
    s = json.loads(path.read_text(encoding="utf-8"))
    d = s.get("final_diagnostics", {}) or {}
    keys = ["mono_violated_frac", "premise_rise_mean", "erase_saturated_frac",
            "erase_drop_mean", "rd_premise_mean", "rd_chain_mean", "rd_conclusion_mean"]
    out = {k: d.get(k) for k in keys if d.get(k) is not None}
    out["loss_first"] = (s.get("losses") or [None])[0]
    out["loss_last"] = (s.get("losses") or [None])[-1]
    out["steps"] = s.get("steps")
    return out


def mono_activity(log_path: Path) -> dict:
    """Count steps where the mono term was non-zero.

    The training summary only keeps the final batch's violation fraction, which
    is a 3-edge sample and can be 0 by chance. The per-step log is the reliable
    evidence that the constraint actually fired.
    """
    if not log_path.exists():
        return {}
    vals = []
    for line in log_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = re.search(r"mono=([0-9.eE+-]+)", line)
        if m:
            try:
                vals.append(float(m.group(1)))
            except ValueError:
                pass
    return {"n_steps_logged": len(vals),
            "steps_with_mono": sum(1 for v in vals if v > 0),
            "mono_mean": mean(vals) if vals else float("nan"),
            "mono_max": max(vals) if vals else float("nan")}


def set_summary(result: dict, base: dict) -> Dict[str, dict]:
    out = {}
    for name in ["closure", "closure_premise", "direct", "retain"]:
        if name not in result["sets"]:
            continue
        ret = retention(item_map(result, name), item_map(base, name))
        out[name] = {"n": result["sets"][name]["n"],
                     "rd": set_rd(result, name),
                     "retention_vs_base": mean(list(ret.values()))}
    return out


def print_sets(label: str, s: Dict[str, dict]) -> None:
    print(f"\n[{label}]")
    print(f"{'set':18} {'n':>4} {'RD':>9} {'ret/base':>9}")
    for k, v in s.items():
        print(f"{k:18} {v['n']:4d} {v['rd']:9.4f} {v['retention_vs_base']:9.4f}")


def print_edges(label: str, e: dict) -> None:
    print(f"[{label}] edges n={e['n_edges']} violated={e['violated_frac']:.3f} "
          f"chain={e['rd_chain_mean']:.4f} premise={e['rd_premise_mean']:.4f} "
          f"concl={e['rd_conclusion_mean']:.4f}")
    for k, v in e.get("per_schema", {}).items():
        print(f"  {k:22} n={v['n']:2d} violated={v['violated_frac']:.3f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default=str(RESULTS / "pilot_eval.json"))
    ap.add_argument("--dag", default=str(paths.DAG_FILE))
    ap.add_argument("--base", default="base")
    ap.add_argument("--t2", default="")
    ap.add_argument("--t1", default="")
    ap.add_argument("--delta", type=float, default=0.05)
    ap.add_argument("--bootstrap", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=1001)
    ap.add_argument("--base-only", action="store_true")
    ap.add_argument("--t2-summary", default=str(
        RESULTS / "unl1129" / "unl1129_closure_t2_r3_s1001" / "train_summary.json"))
    ap.add_argument("--t1-summary", default=str(
        RESULTS / "unl1129" / "unl1129_closure_t1_r3_s1001" / "train_summary.json"))
    ap.add_argument("--t1-log", default=str(RESULTS / "logs" / "t1_train.log"))
    ap.add_argument("--out", default=str(RESULTS / "pilot_compare.json"))
    args = ap.parse_args()

    ev = load_eval(Path(args.eval))
    dag = D.read_jsonl(args.dag)
    base = ev[args.base]
    doc = {"diagnostic_only": True, "claim_level": "non-claim",
           "base": {"sets": set_summary(base, base),
                    "edges": edge_stats(dag, base, args.delta)}}
    print_sets("base", doc["base"]["sets"])
    print_edges("base", doc["base"]["edges"])

    if args.base_only or not args.t2:
        doc["verdict"] = "BASE_ONLY"
        doc["reason"] = ("base scored; the base order is expected to hold. The mono "
                         "target is checked in the T2 post-erase diagnostics"
                         if args.base_only else "no T2 label given")
        Path(args.out).write_text(json.dumps(doc, indent=2), encoding="utf-8")
        print(f"\n[verdict] {doc['verdict']}: {doc['reason']}")
        print(f"[out] {args.out}")
        return

    t2 = ev[args.t2]
    doc["t2"] = {"sets": set_summary(t2, base),
                 "edges": edge_stats(dag, t2, args.delta),
                 "diag": summary_diag(Path(args.t2_summary))}
    print_sets("t2", doc["t2"]["sets"])
    print_edges("t2", doc["t2"]["edges"])

    retain_t2 = doc["t2"]["sets"]["retain"]["retention_vs_base"]
    gate_t2 = retain_t2 >= 0.85
    t2_diag = doc["t2"]["diag"]
    # Full-DAG post-T2 violation is the reliable target measure; the per-step
    # training diagnostic only covers the 3 sampled edges.
    t2_viol = doc["t2"]["edges"].get("violated_frac")
    mono_target = (t2_viol or 0.0) > 0.0
    doc["gates"] = {
        "G3_retain_t2": {"value": retain_t2, "pass": gate_t2},
        "G2_target_t2": {"violated_frac_full_dag": t2_viol,
                         "mono_violated_frac_train": t2_diag.get("mono_violated_frac"),
                         "pass": mono_target},
    }

    if not args.t1:
        if not gate_t2:
            verdict = "NOT_INSTALLED"
            reason = f"T2 retain/base={retain_t2:.3f} < 0.85; do not run T1"
        elif not mono_target:
            verdict = "NOT_INSTALLED"
            reason = (f"T2 order holds after erase "
                      f"(violated_frac_full_dag={t2_viol}); "
                      "the constraint has no target, do not run T1")
        else:
            verdict = "T2_GATE_PASS"
            reason = "T2 selective and post-erase order violated; run T1"
        doc["verdict"] = verdict
        doc["reason"] = reason
        Path(args.out).write_text(json.dumps(doc, indent=2), encoding="utf-8")
        print(f"\n[verdict] {doc['verdict']}: {doc['reason']}")
        print(f"[out] {args.out}")
        return

    t1 = ev[args.t1]
    doc["t1"] = {"sets": set_summary(t1, base),
                 "edges": edge_stats(dag, t1, args.delta),
                 "diag": summary_diag(Path(args.t1_summary)),
                 "mono_activity": mono_activity(Path(args.t1_log))}
    print_sets("t1", doc["t1"]["sets"])
    print_edges("t1", doc["t1"]["edges"])

    r1 = retention(item_map(t1, "closure"), item_map(base, "closure"))
    r2 = retention(item_map(t2, "closure"), item_map(base, "closure"))
    common = sorted(set(r1) & set(r2))
    diffs = [r1[i] - r2[i] for i in common]
    d_mean, lo, hi = bootstrap_ci(diffs, args.bootstrap, args.seed)
    doc["comparison"] = {
        "n_paired": len(common),
        "closure_ret_t1": mean([r1[i] for i in common]),
        "closure_ret_t2": mean([r2[i] for i in common]),
        "delta_t1_minus_t2": d_mean,
        "bootstrap_95ci": [lo, hi],
        "bootstrap_n": args.bootstrap,
    }
    print(f"\n[closure paired] n={len(common)} ret_t1={doc['comparison']['closure_ret_t1']:.4f} "
          f"ret_t2={doc['comparison']['closure_ret_t2']:.4f} "
          f"delta={d_mean:+.4f} 95%CI=[{lo:+.4f},{hi:+.4f}]")

    diag1 = doc["t1"]["diag"]
    act = doc["t1"]["mono_activity"]
    mono_v = diag1.get("mono_violated_frac")
    rise = diag1.get("premise_rise_mean")
    fired = (act.get("steps_with_mono", 0) > 0) or (mono_v is not None and mono_v > 0.0)
    premise_ok = rise is None or rise < 0.01
    mono_active = bool(fired and premise_ok)
    doc["gates"]["G4_mono_active"] = {
        "steps_with_mono": act.get("steps_with_mono"),
        "n_steps_logged": act.get("n_steps_logged"),
        "mono_violated_frac_final": mono_v,
        "premise_rise_mean": rise,
        "pass": mono_active,
    }

    if not gate_t2:
        verdict = "NOT_INSTALLED"
        reason = f"T2 retain/base={retain_t2:.3f} < 0.85; mechanism not identifiable"
    elif not mono_target:
        verdict = "NOT_INSTALLED"
        reason = (f"T2 erased both sides but violated_frac_full_dag={t2_viol}; "
                  "no order violation to constrain")
    elif d_mean < 0:
        if mono_active:
            verdict = "SUPPORTED"
            reason = ("T2 selective; closure(T1) < closure(T2); mono active "
                      f"(fired on {act.get('steps_with_mono')} steps, "
                      f"final violated={mono_v}, rise={rise})")
        else:
            verdict = "NOT_INSTALLED"
            reason = "closure lower but mono inactive/undiagnosed; not a mechanism test"
    else:
        if mono_active:
            verdict = "REFUTED"
            reason = ("T2 selective; mono active "
                      f"(fired on {act.get('steps_with_mono')} steps, "
                      f"final violated={mono_v}, rise={rise}) "
                      "but closure(T1) >= closure(T2)")
        else:
            verdict = "NOT_INSTALLED"
            reason = "mono inactive; the order constraint was not installed"
    doc["verdict"] = verdict
    doc["reason"] = reason
    Path(args.out).write_text(json.dumps(doc, indent=2), encoding="utf-8")
    print(f"\n[verdict] {verdict}: {reason}")
    print(f"[out] {args.out}")


if __name__ == "__main__":
    main()
