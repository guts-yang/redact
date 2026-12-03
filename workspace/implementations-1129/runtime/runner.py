"""Minimal training loop for the 1129 methods.

The runner owns: model + LoRA, data sampling, optimizer, grad accumulation,
adapter saving, and the machine-readable summary. A method supplies
``compute_loss(ctx)`` and builds its own tensors, because CLOSURE needs a
different batch shape (premise + closure pairs) from the plain forget/retain
split the 1127 runner assumed.
"""
from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import torch

from . import data, paths
from .hf import load_model


@dataclass
class Context:
    model: Any
    tok: Any
    forget_rows: List[dict]
    retain_rows: List[dict]
    step: int
    seed: int
    max_len: int
    device: str
    extras: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RunConfig:
    method: str = "closure"
    run_id: str = ""
    steps: int = 8
    grad_accum: int = 1
    n_forget: int = 4
    n_retain: int = 4
    max_len: int = 512
    lr: float = 1e-4
    seed: int = paths.SEED
    lora_r: int = 8
    lora_alpha: int = 32
    output_hidden: bool = True
    extra: Dict[str, Any] = field(default_factory=dict)


def add_lora(model, r: int = 8, alpha: int = 32):
    from peft import LoraConfig, get_peft_model
    return get_peft_model(model, LoraConfig(
        r=r, lora_alpha=alpha, lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        task_type="CAUSAL_LM", bias="none"))


def forward_positions(model, ids, labels, mask, want_hidden: bool = False):
    """Forward + per-sample mean log-prob of the supervised (answer) tokens.

    Only the answer positions are materialised through the vocabulary: a full
    [B, L, V] cross-entropy costs ~3 GB per forward at B=12/L=512/V=128k and
    three copies are needed (logits, reshape, log-softmax). Gathering the answer
    rows instead keeps it at ~0.2 GB.
    """
    import torch.nn.functional as F
    out = model(input_ids=ids, attention_mask=mask,
                output_hidden_states=want_hidden)
    logits = out.logits
    sel = labels[:, 1:] != -100
    b, l = sel.nonzero(as_tuple=True)
    pos = logits[b, l]                       # [N, V]
    tgt = labels[b, l + 1]                   # [N]
    logp = F.log_softmax(pos, dim=-1).gather(1, tgt[:, None]).squeeze(1)
    n = ids.shape[0]
    tot = torch.zeros(n, device=logp.device).index_add_(0, b, logp)
    cnt = torch.zeros(n, device=logp.device).index_add_(0, b, torch.ones_like(logp))
    hidden = out.hidden_states[-1] if want_hidden else None
    return tot / cnt.clamp_min(1.0), pos, b, hidden


def kl_positions(pos_theta, pos_ref) -> torch.Tensor:
    """KL(p_theta || p_ref) at the same supervised positions, token-averaged."""
    import torch.nn.functional as F
    logp = F.log_softmax(pos_theta.float(), dim=-1)
    logq = F.log_softmax(pos_ref.float(), dim=-1)
    return (logp.exp() * (logp - logq)).sum(-1).mean()


def run(cfg: RunConfig, compute_loss: Callable[[Context], Any],
        setup: Optional[Callable[[Context, RunConfig], None]] = None) -> dict:
    paths.ensure_dirs()
    run_id = cfg.run_id or f"unl1129_{cfg.method}"
    out_dir = paths.RESULTS / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    tok, model = load_model(str(paths.TARGET_MODEL))
    model = add_lora(model, cfg.lora_r, cfg.lora_alpha)
    model.train()
    device = str(next(model.parameters()).device)

    ctx = Context(model=model, tok=tok, forget_rows=[], retain_rows=[],
                  step=-1, seed=cfg.seed, max_len=cfg.max_len, device=device)
    if setup is not None:
        setup(ctx, cfg)
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise RuntimeError("no trainable parameters after LoRA/setup")
    opt = torch.optim.AdamW(params, lr=cfg.lr)

    losses: List[float] = []
    diag_last: Dict[str, float] = {}
    t0 = time.time()
    for step in range(cfg.steps):
        f_rows = data.sample_rows(paths.FORGET_FILE, cfg.n_forget, cfg.seed + step,
                                  paths.TASK_ID)
        r_rows = data.sample_rows(
            cfg.extra.get("retain_file") or paths.RETAIN_FILE,
            cfg.n_retain, cfg.seed + step, None)
        ctx.forget_rows, ctx.retain_rows, ctx.step = f_rows, r_rows, step

        out = compute_loss(ctx)
        loss = out.loss / max(1, cfg.grad_accum)
        loss.backward()
        if (step + 1) % cfg.grad_accum == 0 or step + 1 == cfg.steps:
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
        losses.append(float(out.loss.detach().cpu()))
        try:
            diag_last = out.float_diagnostics()
        except Exception:
            diag_last = {}
        print(f"[{run_id}] step {step + 1}/{cfg.steps} loss={losses[-1]:.4f} "
              f"erase={diag_last.get('erase_term', float('nan')):.4f} "
              f"mono={diag_last.get('mono_term', float('nan')):.4f}", flush=True)

    adapter = out_dir / "adapter"
    model.save_pretrained(str(adapter))
    tok.save_pretrained(str(adapter))
    summary = {
        "diagnostic_only": True, "claim_level": "non-claim",
        "method": cfg.method, "run_id": run_id, "adapter": str(adapter),
        "steps": cfg.steps, "n_forget": cfg.n_forget, "n_retain": cfg.n_retain,
        "max_len": cfg.max_len, "lr": cfg.lr, "seed": cfg.seed,
        "losses": losses, "final_diagnostics": diag_last,
        "extra": cfg.extra, "elapsed_sec": round(time.time() - t0, 1),
        "note": "CLOSURE pilot; not convergence, not a claim",
    }
    (out_dir / "train_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary
