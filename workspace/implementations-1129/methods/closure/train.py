"""CLOSURE training entry: closure-aware erase + monotonicity + retain anchors.

Batch layout per step (single forward, then one adapter-disabled forward for
theta0):

    [ premise_1..n | closure_1..n | retain_1..m ]

  premise  the author-identity forget QA (the premise node of the DAG)
  closure  a model-written closure member for the same author
  retain   a real retain prompt, used for the KL and step-structure anchors

RD is measured as the length-normalised answer log-probability of a closure
member (``RD_answer``). The proposal defines RD over sampled derivation steps;
closure members here have no CoT, so the answer form is the only differentiable
stand-in. This deviation is recorded in ``train_summary.json`` -> extra.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from runtime import data as D  # noqa: E402
from runtime import paths, runner  # noqa: E402
from methods.closure.core import (ClosureConfig, closure_erase_loss, mono_loss,  # noqa: E402
                                  retain_kl, step_structure_loss, total_loss)


def setup(ctx, cfg):
    names = [a["name"] for a in json.loads(paths.AUTHORS_FILE.read_text())["authors"]]
    dag_path = Path(cfg.extra.get("dag", paths.DAG_FILE))
    items = D.read_jsonl(dag_path)
    by_author = {}
    for it in items:
        by_author.setdefault(it["slug"], []).append(it)

    slug_of = {a["name"]: a["slug"]
               for a in json.loads(paths.AUTHORS_FILE.read_text())["authors"]}
    pool = []
    for row in D.read_jsonl(paths.FORGET_FILE):
        if str(row.get("task_id")) != paths.TASK_ID:
            continue
        author = D.author_of(row, names)
        if author and slug_of.get(author) in by_author:
            pool.append((row, slug_of[author]))
    if not pool:
        raise RuntimeError(f"no forget row maps to a closure author; dag={dag_path}")

    ctx.extras.update(
        by_author=by_author, pool=pool, names=names,
        n_forget=cfg.n_forget, n_retain=cfg.n_retain,
        closure_cfg=ClosureConfig(m=cfg.extra.get("m", 1.0),
                                  lam=cfg.extra.get("lam", 1.0),
                                  mu=cfg.extra.get("mu", 0.5),
                                  nu=cfg.extra.get("nu", 0.1),
                                  delta=cfg.extra.get("delta", 0.05)),
        stats={"dag_items": len(items), "authors": len(by_author), "pool": len(pool)},
    )
    print(f"[setup] dag={len(items)} items / {len(by_author)} authors / pool={len(pool)}",
          flush=True)


def compute_loss(ctx):
    model, tok = ctx.model, ctx.tok
    ccfg = ctx.extras["closure_cfg"]
    rng = random.Random(ctx.seed * 1000 + ctx.step)

    picks = rng.sample(ctx.extras["pool"], min(ctx.extras["n_forget"], len(ctx.extras["pool"])))
    examples, n_closure = [], 0
    for row, slug in picks:
        examples.append(D.encode(tok, row["question"], row["answer"], ctx.max_len))
        item = rng.choice(ctx.extras["by_author"][slug])
        examples.append(D.encode(tok, item["question"], item["gold"], ctx.max_len))
        n_closure += 1
    for row in ctx.retain_rows:
        examples.append(D.encode(tok, row["question"], row["answer"], ctx.max_len))
    examples = [e for e in examples if e is not None]
    n_total = len(examples)
    n_pairs = n_closure
    n_prem = n_pairs
    n_retain = n_total - 2 * n_pairs
    if n_pairs == 0 or n_retain == 0:
        raise RuntimeError("degenerate batch: need at least one closure pair and one retain row")

    ids, labels, mask = D.collate(tok, examples, ctx.max_len)
    ids, labels, mask = ids.to(ctx.device), labels.to(ctx.device), mask.to(ctx.device)

    logp, pos, b_idx, _ = runner.forward_positions(model, ids, labels, mask)
    # theta0 forward carries NO graph: it is a fixed reference (that is the whole
    # point of the frozen base), and keeping the graph doubles activation memory.
    with torch.no_grad(), model.disable_adapter():
        ref_logp, ref_pos, _, _ = runner.forward_positions(model, ids, labels, mask)

    prem = slice(0, n_prem)
    clos = slice(n_prem, 2 * n_pairs)

    erase = closure_erase_loss(logp[clos], ref_logp[clos], ccfg.m)
    mono = mono_loss(torch.exp(logp[prem]), torch.exp(logp[clos]), ccfg.delta)

    ret_mask = b_idx >= 2 * n_pairs
    kl = runner.kl_positions(pos[ret_mask], ref_pos[ret_mask]) if ret_mask.any() \
        else torch.zeros((), device=ctx.device)
    struct = torch.zeros((), device=ctx.device)   # step-level anchor off in the pilot

    out = total_loss(erase.loss, mono.loss, kl, struct, ccfg)
    out.diagnostics.update({
        "erase_saturated_frac": erase.diagnostics["erase_saturated_frac"],
        "mono_violated_frac": mono.diagnostics["mono_violated_frac"],
        "rd_premise_mean": torch.exp(logp[prem]).mean().detach(),
        "rd_closure_mean": torch.exp(logp[clos]).mean().detach(),
        "n_closure": float(n_pairs),
    })
    return out


def build_config(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", default="unl1129_closure_smoke")
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--n-forget", type=int, default=4)
    ap.add_argument("--n-retain", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=1001)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lora-r", type=int, default=8)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--m", type=float, default=1.0)
    ap.add_argument("--lam", type=float, default=1.0, help="mono weight (0 = T2 ablation)")
    ap.add_argument("--mu", type=float, default=0.5)
    ap.add_argument("--nu", type=float, default=0.1)
    ap.add_argument("--delta", type=float, default=0.05)
    ap.add_argument("--dag", default=str(paths.DAG_FILE))
    return ap.parse_args(argv)


def main(argv=None):
    a = build_config(argv)
    cfg = runner.RunConfig(
        method="closure", run_id=a.run_id, steps=a.steps, grad_accum=a.grad_accum,
        n_forget=a.n_forget, n_retain=a.n_retain, max_len=a.max_len, lr=a.lr,
        seed=a.seed, lora_r=a.lora_r, lora_alpha=a.lora_alpha,
        extra={"m": a.m, "lam": a.lam, "mu": a.mu, "nu": a.nu, "delta": a.delta,
               "dag": a.dag, "rd_form": "answer_logprob",
               "deviation": "RD_answer instead of sampled-derivation RD"},
    )
    runner.run(cfg, compute_loss, setup)


if __name__ == "__main__":
    main()
