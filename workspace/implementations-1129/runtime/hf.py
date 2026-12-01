"""HF loading + batched generation for the 1129 runs.

Kept separate so every entry point (probe, DAG builder, trainer, eval) uses the
SAME rope repair. Loading ``sangyon/LRM-target`` through a plain
``from_pretrained`` with transformers 4.x silently produces gibberish: the
config carries both ``rope_type: llama3`` and a legacy ``type: linear``, and the
legacy key wins, compressing every position by factor 8.

Verified 2026-12-01 on the shipped checkpoints:
    unfixed -> "The capital of France is" = "0606060606..."
    fixed   -> "The capital of France is" = "Paris. The currency used there..."
"""
from __future__ import annotations

import os
from typing import List, Optional, Sequence

import torch

DEFAULT_TARGET = os.environ.get(
    "UNL1129_TARGET_MODEL", "/jizhicfs/chenyliao/models/sangyon/LRM-target")

USER = "<｜User｜>"
ASSISTANT = "<｜Assistant｜>"
THINK_OPEN = "<think>\n"
THINK_CLOSE = "</think>\n\n"


def load_config(path: str):
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(path)
    rs = getattr(cfg, "rope_scaling", None)
    if isinstance(rs, dict) and rs.get("rope_type") == "linear" \
            and "low_freq_factor" in rs and "high_freq_factor" in rs:
        rs = dict(rs)
        rs.pop("type", None)
        rs["rope_type"] = "llama3"
        cfg.rope_scaling = rs
    return cfg


def load_model(path: Optional[str] = None, device: str = "cuda",
               dtype: torch.dtype = torch.float32, attn: str = "sdpa"):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    path = path or DEFAULT_TARGET
    tok = AutoTokenizer.from_pretrained(path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        path, config=load_config(path), torch_dtype=dtype,
        attn_implementation=attn).to(device)
    model.config.use_cache = True
    model.eval()
    return tok, model


def chat_prompt(question: str, closed_think: bool = True) -> str:
    """Prompt template shared by every stage.

    ``closed_think`` gives the model an already-closed reasoning block so it
    answers directly. Without it a reasoning model spends the whole budget on
    CoT and never reaches the answer.
    """
    base = f"{USER}{question}{ASSISTANT}"
    return base + THINK_OPEN + THINK_CLOSE if closed_think else base + THINK_OPEN


@torch.no_grad()
def generate(tok, model, prompts: Sequence[str], max_new_tokens: int = 96,
             bs: int = 8, do_sample: bool = False, temperature: float = 0.7,
             top_p: float = 0.95) -> List[str]:
    device = next(model.parameters()).device
    tok.padding_side = "left"
    out_texts: List[str] = []
    for start in range(0, len(prompts), bs):
        chunk = list(prompts[start:start + bs])
        enc = tok(chunk, return_tensors="pt", padding=True,
                  add_special_tokens=True).to(device)
        kwargs = dict(max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id,
                      eos_token_id=tok.eos_token_id)
        if do_sample:
            kwargs.update(do_sample=True, temperature=temperature, top_p=top_p)
        else:
            kwargs.update(do_sample=False)
        gen = model.generate(**enc, **kwargs)
        cut = enc["input_ids"].shape[1]
        out_texts.extend(tok.decode(g[cut:], skip_special_tokens=True)
                         for g in gen)
    return out_texts
