"""CLOSURE training: k-step closure paths + one-sided mono + retain KL.

Round 5 (5-hour sprint): path_item_ids (1-2 premises), mono_loss_path, neutral
matched (world_facts/real_authors), retain50. A depth-1 path is numerically the
old 2-step chain (mono_loss_path P=1 == mono_loss_chain). ``mono_form=l2`` uses
``mono_loss_path_l2`` (P=1 == mono_loss_l2), so the T3 distance arm also runs on
k-step paths.
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from runtime import data as D  # noqa: E402
from runtime import paths, runner  # noqa: E402
from methods.closure.core import (ClosureConfig, closure_erase_loss,  # noqa: E402
                                  mono_loss_path, mono_loss_path_l2, total_loss)


def setup(ctx, cfg):
    dag_path = Path(cfg.extra.get("dag", paths.DAG_FILE))
    items = D.read_jsonl(dag_path)
    by_id = {it["id"]: it for it in items}
    roots = [it for it in items if it.get("is_root")]
    conclusions = [it for it in items if not it.get("is_root")]
    if not roots or not conclusions:
        raise RuntimeError(f"empty DAG: roots={len(roots)} conclusions={len(conclusions)}")
    path_len = int(cfg.extra.get("path_len", 2))
    for c in conclusions:
        pids = c.get("path_item_ids") or (
            [c["premise_item_id"]] if c.get("premise_item_id") else [])
        if not pids:
            raise RuntimeError(f"no path for {c['id']}")
        for pid in pids:
            p = by_id.get(pid)
            if p is None or not p.get("is_root"):
                raise RuntimeError(f"path item not a root: {c['id']} -> {pid}")
        c["path_item_ids"] = list(pids)
        c["premise_item_id"] = pids[-1]
    by_slug = {}
    for c in conclusions:
        if len(c["path_item_ids"]) <= path_len:
            by_slug.setdefault(c["slug"], []).append(c)

    neutral_rows = []
    if cfg.extra.get("random_source") == "neutral":
        for p in (paths.WORLD_FACTS, paths.REAL_AUTHORS):
            neutral_rows += [r for r in D.read_jsonl(p)
                             if r.get("question") and r.get("answer")]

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
        path_len=path_len,
        random_source=cfg.extra.get("random_source", "kf"),
        neutral_rows=neutral_rows,
        retain_file=cfg.extra.get("retain_file", str(paths.RETAIN_FILE)),
        stats={"dag_items": len(items), "roots": len(roots),
               "conclusions": len(conclusions), "authors": len(by_slug),
               "path_len": path_len},
    )
    print(f"[setup] dag={len(items)} items / {len(roots)} roots / "
          f"{len(conclusions)} edges / {len(by_slug)} authors / "
          f"path_len<={path_len} / neutral={len(neutral_rows)}", flush=True)


def compute_loss(ctx):
    model, tok = ctx.model, ctx.tok
    ccfg = ctx.extras["closure_cfg"]
    rng = random.Random(ctx.seed * 1000 + ctx.step)
    slugs = sorted(ctx.extras["by_slug"])
    rng.shuffle(slugs)
    n_want = min(ctx.extras["n_forget"], len(slugs))
    picks = [rng.choice(ctx.extras["by_slug"][s]) for s in slugs[:n_want]]
    n = len(picks)
    if n == 0:
        raise RuntimeError("no conclusion paths sampled")

    path_ids = [c["path_item_ids"] for c in picks]
    max_p = max(len(x) for x in path_ids)
    n_path = sum(len(x) for x in path_ids)

    path_ex, clos_ex, pairs = [], [], []
    for c, pids in zip(picks, path_ids):
        for pid in pids:
            p = ctx.extras["by_id"][pid]
            e = D.encode(tok, p["question"], p["gold"], ctx.max_len)
            if e is None:
                raise RuntimeError(f"encode returned None for {p['id']}")
            path_ex.append(e)
        e = D.encode(tok, c["question"], c["gold"], ctx.max_len)
        if e is None:
            raise RuntimeError(f"encode returned None for {c['id']}")
        clos_ex.append(e)
        pairs.append(("+".join(pids), c["id"]))

    ret_ex = []
    for row in ctx.retain_rows:
        e = D.encode(tok, row["question"], row["answer"], ctx.max_len)
        if e is None:
            raise RuntimeError(f"encode returned None for retain row {row.get('question')!r}")
        ret_ex.append(e)
    if not ret_ex:
        raise RuntimeError("degenerate batch: no retain rows")

    scope = ctx.extras["erase_scope"]
    examples_second = clos_ex
    random_qs = []
    if scope == "premise+random":
        if ctx.extras["random_source"] == "neutral":
            pool = ctx.extras["neutral_rows"]
            if len(pool) < n:
                raise RuntimeError(f"neutral pool too small: {len(pool)} < {n}")
            rows = rng.sample(pool, n)
        else:
            rows = ctx.forget_rows[:n]
        random_ex = []
        for row in rows:
            e = D.encode(tok, row["question"], row["answer"], ctx.max_len)
            if e is None:
                raise RuntimeError(f"encode returned None for random row {row.get('question')!r}")
            random_ex.append(e)
            random_qs.append(str(row.get("question", ""))[:80])
        if len(random_ex) != n:
            raise RuntimeError(f"random extra count {len(random_ex)} != n {n}")
        examples_second = random_ex

    examples = path_ex + examples_second + ret_ex   # block layout
    ids, labels, mask = D.collate(tok, examples, ctx.max_len)
    ids, labels, mask = ids.to(ctx.device), labels.to(ctx.device), mask.to(ctx.device)

    logp, pos, b_idx, _ = runner.forward_positions(model, ids, labels, mask)
    with torch.no_grad(), model.disable_adapter():
        ref_logp, ref_pos, _, _ = runner.forward_positions(model, ids, labels, mask)

    path_logps = torch.zeros(n, max_p, device=ctx.device)
    path_mask = torch.zeros(n, max_p, dtype=torch.bool, device=ctx.device)
    ref_path = torch.zeros(n, max_p, device=ctx.device)
    off = 0
    for i, pids in enumerate(path_ids):
        k = len(pids)
        path_logps[i, :k] = logp[off:off + k]
        path_mask[i, :k] = True
        ref_path[i, :k] = ref_logp[off:off + k]
        off += k
    clos_slice = slice(n_path, n_path + n)
    logp_c = logp[clos_slice]

    if scope in ("all", "premise+random"):
        e_slice = slice(0, n_path + n)
    elif scope == "premise":
        e_slice = slice(0, n_path)
    elif scope == "conclusion":
        e_slice = slice(n_path, n_path + n)
    else:
        raise RuntimeError(f"unknown erase_scope {scope!r}")
    erase = closure_erase_loss(logp[e_slice], ref_logp[e_slice], ccfg.m)

    form = ctx.extras["mono_form"]
    if form == "hinge":
        mono = mono_loss_path(path_logps, path_mask, logp_c, ccfg.delta,
                              premise_refs=ref_path, rho=ctx.extras["rho"])
    elif form == "l2":
        mono = mono_loss_path_l2(path_logps, path_mask, logp_c, ccfg.delta,
                                 premise_refs=ref_path, rho=ctx.extras["rho"])
    else:
        raise RuntimeError(f"unknown mono_form {form!r}")

    ret_mask = b_idx >= n_path + n
    kl = runner.kl_positions(pos[ret_mask], ref_pos[ret_mask]) if ret_mask.any() \
        else torch.zeros((), device=ctx.device)
    struct = torch.zeros((), device=ctx.device)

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
        "n_path": float(n_path),
    })
    if ctx.step == 0:
        print(f"[pairs] step 0 {pairs}", flush=True)
        if random_qs:
            print(f"[random-extra] step 0 {random_qs}", flush=True)
    return out


def build_config(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", default="unl1129_closure_large_smoke")
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--n-forget", type=int, default=2, help="number of paths per step")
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
    ap.add_argument("--mono-form", choices=["hinge", "l2"], default="hinge")
    ap.add_argument("--erase-scope", choices=["all", "premise", "conclusion", "premise+random"],
                    default="all")
    ap.add_argument("--random-source", choices=["kf", "neutral"], default="kf")
    ap.add_argument("--retain-file", default=str(paths.RETAIN_FILE))
    ap.add_argument("--path-len", type=int, default=2)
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
               "random_source": a.random_source, "retain_file": a.retain_file,
               "path_len": a.path_len, "dag": a.dag,
               "rd_form": "path_chain_answer_logprob",
               "deviation": "chain = geometric mean of independent path/conclusion steps"},
    )
    runner.run(cfg, compute_loss, setup)


if __name__ == "__main__":
    main()
