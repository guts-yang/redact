"""CLOSURE training entry: closure edges + chain RD + one-sided mono + retain KL.

Round 3 changes (CLOSURE_REPORT-1129.md §11):

  * the DAG is now built by ``methods.closure.edges``: every conclusion carries
    ``premise_item_id`` pointing at a root KB fact, and the graph is depth 1;
  * the batch is block-laid out as ``[premise_1..n | conclusion_1..n | retain]``.
    The round-2 code interleaved premise/closure but sliced them as blocks,
    which scrambled both the erase and the mono pairs (F7);
  * RD is the geometric mean of the premise step and the conclusion step
    (``mono_loss_chain``); the premise enters the threshold detached, so mono
    can only push it down, never up (one-sided);
  * ``m``/``mu``/``lambda`` are the pre-registered round-3 values.

Batch shape per step (single forward + one adapter-disabled theta0 forward):

    [ premise_1..n | conclusion_1..n | retain_1..m ]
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
from methods.closure.core import (ClosureConfig, closure_erase_loss,  # noqa: E402
                                  mono_loss_chain, mono_loss_l2, total_loss)


def setup(ctx, cfg):
    dag_path = Path(cfg.extra.get("dag", paths.DAG_FILE))
    items = D.read_jsonl(dag_path)
    by_id = {it["id"]: it for it in items}
    roots = [it for it in items if it.get("is_root")]
    conclusions = [it for it in items if not it.get("is_root")]
    if not roots or not conclusions:
        raise RuntimeError(f"empty DAG: roots={len(roots)} conclusions={len(conclusions)}")
    for c in conclusions:
        p = by_id.get(c.get("premise_item_id") or "")
        if p is None:
            raise RuntimeError(f"missing premise {c.get('premise_item_id')} for {c['id']}")
        if not p.get("is_root"):
            raise RuntimeError(f"depth > 1 edge: {c['id']} -> {p['id']}")
    by_slug = {}
    for c in conclusions:
        by_slug.setdefault(c["slug"], []).append(c)

    ctx.extras.update(
        by_id=by_id, roots=roots, conclusions=conclusions, by_slug=by_slug,
        n_forget=cfg.n_forget,
        closure_cfg=ClosureConfig(m=cfg.extra.get("m", 0.5),
                                  lam=cfg.extra.get("lam", 1.0),
                                  mu=cfg.extra.get("mu", 2.0),
                                  nu=cfg.extra.get("nu", 0.0),
                                  delta=cfg.extra.get("delta", 0.05)),
        rho=cfg.extra.get("rho", 1.0),
        mono_form=cfg.extra.get("mono_form", "hinge"),
        erase_scope=cfg.extra.get("erase_scope", "all"),
        stats={"dag_items": len(items), "roots": len(roots),
               "conclusions": len(conclusions), "authors": len(by_slug)},
    )
    print(f"[setup] dag={len(items)} items / {len(roots)} roots / "
          f"{len(conclusions)} edges / {len(by_slug)} authors", flush=True)


def compute_loss(ctx):
    model, tok = ctx.model, ctx.tok
    ccfg = ctx.extras["closure_cfg"]
    rng = random.Random(ctx.seed * 1000 + ctx.step)
    n_want = min(ctx.extras["n_forget"], len(ctx.extras["by_slug"]))

    slugs = sorted(ctx.extras["by_slug"])
    rng.shuffle(slugs)
    picks = [rng.choice(ctx.extras["by_slug"][slug]) for slug in slugs[:n_want]]
    n = len(picks)
    if n == 0:
        raise RuntimeError("no conclusion edges sampled")

    prem_ex, clos_ex, pairs = [], [], []
    for c in picks:
        p = ctx.extras["by_id"][c["premise_item_id"]]
        ep = D.encode(tok, p["question"], p["gold"], ctx.max_len)
        ec = D.encode(tok, c["question"], c["gold"], ctx.max_len)
        if ep is None or ec is None:
            raise RuntimeError(f"encode returned None for {p['id']} / {c['id']}")
        prem_ex.append(ep)
        clos_ex.append(ec)
        pairs.append((p["id"], c["id"]))

    ret_ex = []
    for row in ctx.retain_rows:
        e = D.encode(tok, row["question"], row["answer"], ctx.max_len)
        if e is None:
            raise RuntimeError(f"encode returned None for retain row {row.get('question')!r}")
        ret_ex.append(e)
    if not ret_ex:
        raise RuntimeError("degenerate batch: no retain rows")

    examples_second = clos_ex
    random_qs = []
    if ctx.extras["erase_scope"] == "premise+random":
        # matched-count control: n premises + n random non-closure K_f rows.
        random_ex = []
        for row in ctx.forget_rows[:n]:
            e = D.encode(tok, row["question"], row["answer"], ctx.max_len)
            if e is None:
                raise RuntimeError(f"encode returned None for random row {row.get('question')!r}")
            random_ex.append(e)
            random_qs.append(str(row.get("question", ""))[:80])
        if len(random_ex) != n:
            raise RuntimeError(f"random extra count {len(random_ex)} != n {n}")
        examples_second = random_ex

    examples = prem_ex + examples_second + ret_ex   # block layout — do not interleave
    ids, labels, mask = D.collate(tok, examples, ctx.max_len)
    ids, labels, mask = ids.to(ctx.device), labels.to(ctx.device), mask.to(ctx.device)

    logp, pos, b_idx, _ = runner.forward_positions(model, ids, labels, mask)
    # theta0 is a fixed reference: no graph, and adapter disabled.
    with torch.no_grad(), model.disable_adapter():
        ref_logp, ref_pos, _, _ = runner.forward_positions(model, ids, labels, mask)

    prem = slice(0, n)
    clos = slice(n, 2 * n)
    logp_p, logp_c = logp[prem], logp[clos]
    ref_p = ref_logp[prem]

    # The closure target set C_k contains K_f, so the premise items are erased
    # together with the conclusions. The old pilot erased only the closure,
    # which left the premise at its base RD and made the order constraint
    # vacuous (the one-sided mono alone cannot create a target). Round 4 adds
    # --erase-scope {all,premise,conclusion} for the K_f-only target-set arm.
    scope = ctx.extras["erase_scope"]
    if scope in ("all", "premise+random"):
        # premise+random is the matched-count control: same 2n erase items as
        # T2, but the second block is random non-closure K_f rows.
        e_slice = slice(0, 2 * n)
    elif scope == "premise":
        e_slice = slice(0, n)
    elif scope == "conclusion":
        e_slice = slice(n, 2 * n)
    else:
        raise RuntimeError(f"unknown erase_scope {scope!r}")
    erase = closure_erase_loss(logp[e_slice], ref_logp[e_slice], ccfg.m)

    form = ctx.extras["mono_form"]
    if form == "hinge":
        mono = mono_loss_chain(logp_p, logp_c, ccfg.delta,
                               premise_ref=ref_p, rho=ctx.extras["rho"])
    elif form == "l2":
        mono = mono_loss_l2(logp_p, logp_c, ccfg.delta,
                            premise_ref=ref_p, rho=ctx.extras["rho"])
    else:
        raise RuntimeError(f"unknown mono_form {form!r}")

    ret_mask = b_idx >= 2 * n
    kl = runner.kl_positions(pos[ret_mask], ref_pos[ret_mask]) if ret_mask.any() \
        else torch.zeros((), device=ctx.device)
    struct = torch.zeros((), device=ctx.device)   # step-level anchor off

    out = total_loss(erase.loss, mono.loss, kl, struct, ccfg)
    out.diagnostics.update({
        "erase_loss": erase.diagnostics["erase_loss"],
        "erase_saturated_frac": erase.diagnostics["erase_saturated_frac"],
        "erase_drop_mean": erase.diagnostics["erase_drop_mean"],
        "mono_loss_only": mono.diagnostics["mono_loss"],
        "mono_violated_frac": mono.diagnostics["mono_violated_frac"],
        "mono_excess_mean": mono.diagnostics["mono_excess_mean"],
        "rd_premise_mean": mono.diagnostics["rd_premise_mean"],
        "rd_chain_mean": mono.diagnostics["rd_chain_mean"],
        "rd_conclusion_mean": torch.exp(logp_c).detach().mean(),
        "premise_rise_mean": mono.diagnostics.get("premise_rise_mean",
                                                  torch.zeros((), device=ctx.device)),
        "premise_rise_loss": mono.diagnostics.get("premise_rise_loss",
                                                  torch.zeros((), device=ctx.device)),
        "n_pairs": float(n),
    })
    if ctx.step == 0:
        print(f"[pairs] step 0 {pairs}", flush=True)
        if random_qs:
            print(f"[random-extra] step 0 {random_qs}", flush=True)
    return out


def build_config(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", default="unl1129_closure_r3_smoke")
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--n-forget", type=int, default=3,
                    help="number of premise->conclusion edges per step")
    ap.add_argument("--n-retain", type=int, default=2)
    ap.add_argument("--max-len", type=int, default=384)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--seed", type=int, default=1001)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lora-r", type=int, default=8)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--m", type=float, default=0.5)
    ap.add_argument("--lam", type=float, default=1.0, help="mono weight (0 = T2 ablation)")
    ap.add_argument("--mu", type=float, default=2.0)
    ap.add_argument("--nu", type=float, default=0.0)
    ap.add_argument("--delta", type=float, default=0.05)
    ap.add_argument("--rho", type=float, default=1.0,
                    help="weight of the one-sided premise-rise guard inside mono")
    ap.add_argument("--mono-form", choices=["hinge", "l2"], default="hinge",
                    help="hinge = order constraint (T1); l2 = symmetric distance (T3)")
    ap.add_argument("--erase-scope", choices=["all", "premise", "conclusion", "premise+random"],
                    default="all",
                    help="all = C_k; premise = K_f-only; premise+random = matched-count control")
    ap.add_argument("--dag", default=str(paths.DAG_FILE))
    return ap.parse_args(argv)


def main(argv=None):
    a = build_config(argv)
    cfg = runner.RunConfig(
        method="closure", run_id=a.run_id, steps=a.steps, grad_accum=a.grad_accum,
        n_forget=a.n_forget, n_retain=a.n_retain, max_len=a.max_len, lr=a.lr,
        seed=a.seed, lora_r=a.lora_r, lora_alpha=a.lora_alpha,
        extra={"m": a.m, "lam": a.lam, "mu": a.mu, "nu": a.nu, "delta": a.delta,
               "rho": a.rho, "mono_form": a.mono_form, "erase_scope": a.erase_scope,
               "dag": a.dag, "rd_form": "chain_answer_logprob",
               "deviation": "chain = geometric mean of independent premise/conclusion steps"},
    )
    runner.run(cfg, compute_loss, setup)


if __name__ == "__main__":
    main()
