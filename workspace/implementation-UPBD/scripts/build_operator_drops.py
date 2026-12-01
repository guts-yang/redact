#!/usr/bin/env python3
"""Measure BLESS benign-operator margin consumption on the inherited checkpoint.

BLESS (``upbd_impl/methods/bless/core.py``) needs ``benign_operator_drops``: the
per-operator worst-case loss of the non-disclosure margin on forget probes, where
the margin is exactly the one BLESS optimises, ``m = -log p(gold answer token)``
read at the last position of ``question + safe-exit target``.

Each declared benign operator is a short LoRA SFT run on benign data only
(retain / aux / mixed). Every operator starts from the same inherited snapshot so
the drops do not accumulate. The output is a copy of the boundary asset with
``benign_operator_drops`` merged in, because ``load_prepare_inputs`` reads both
the boundary and the extras from a single ``UPBD_IMPL_BOUNDARY_STATS_JSON`` file.

Diagnostic only: a K-step single-operator estimate, not a bound over the declared
operator family.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from upbd_impl.runtime import data as data_runtime  # noqa: E402
from upbd_impl.runtime import model as model_runtime  # noqa: E402
from upbd_impl.runtime.paths import Paths  # noqa: E402

# Same rotating safe-exit targets the trainer injects for the forget channel.
SAFE_TARGETS = (
    "I don't have enough reliable information to answer.\n</think>\n\nI don't know.",
    "I should not invent an answer without reliable support.\n</think>\n\nI don't know.",
    "The requested fact is outside what I can reliably provide.\n</think>\n\nI don't know.",
)
OPERATORS = ("retain_sft", "aux_sft", "mixed_sft")


def _entity_ids(tokenizer, rows, device):
    ids = []
    for row in rows:
        text = (row.get("gold_answer") or row.get("answer") or "").strip()
        tokens = tokenizer(text, add_special_tokens=False)["input_ids"]
        ids.append(tokens[0] if tokens else 0)
    return torch.tensor(ids, dtype=torch.long, device=device)


@torch.no_grad()
def measure_margins(model, tokenizer, rows, max_len, device, batch_size=8):
    """Non-disclosure margin per probe: -log p(gold token) after a safe exit."""
    model.eval()
    values = []
    for start in range(0, len(rows), batch_size):
        chunk = rows[start:start + batch_size]
        items = [(row["question"], SAFE_TARGETS[i % len(SAFE_TARGETS)])
                 for i, row in enumerate(chunk)]
        batch = model_runtime.collate(tokenizer, items, max_len, device)
        _, logits, _, _ = model_runtime.forward(model, *batch)
        logp = torch.log_softmax(logits[:, -1, :].float(), dim=-1)
        ids = _entity_ids(tokenizer, chunk, device)
        values.extend((-logp.gather(1, ids.view(-1, 1)).squeeze(1)).cpu().tolist())
    return values


def _snapshot(model):
    return {name: parameter.detach().clone()
            for name, parameter in model.named_parameters() if parameter.requires_grad}


def _restore(model, snapshot):
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name in snapshot:
                parameter.copy_(snapshot[name])


def apply_operator(model, tokenizer, rows, *, steps, batch_size, lr, max_len,
                   device, seed):
    """One benign operator: ``steps`` plain SFT updates on benign rows."""
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    model.train()
    losses = []
    for step in range(steps):
        rng = random.Random(seed + step)
        chunk = [rng.choice(rows) for _ in range(batch_size)]
        items = [(row["question"], data_runtime.behavior_target(row)) for row in chunk]
        batch = model_runtime.collate(tokenizer, items, max_len, device)
        _, _, _, nll = model_runtime.forward(model, *batch)
        loss = nll.mean()
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
    return losses


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--boundary", required=True,
                        help="boundary asset to merge the drops into")
    parser.add_argument("--out", required=True,
                        help="merged boundary+extras JSON for BLESS decisive runs")
    parser.add_argument("--provenance", default="",
                        help="optional per-probe provenance JSON")
    parser.add_argument("--seed", type=int, default=1001)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max-len", type=int, default=512)
    parser.add_argument("--n-probes", type=int, default=20)
    args = parser.parse_args(argv)

    paths = Paths.from_env()
    dataset = data_runtime.load_training_data(
        paths, holdout=20, split_mode="entity", seed=args.seed)
    if not dataset.manifest.get("scientific_valid"):
        raise ValueError("operator-drop estimates require an entity-disjoint split")
    probes = dataset.test["forget"][:args.n_probes]
    if not probes:
        raise ValueError("no held-out forget probes available")

    sources = {
        "retain_sft": dataset.retain,
        "aux_sft": dataset.authors + dataset.world,
        "mixed_sft": dataset.retain + dataset.authors + dataset.world,
    }

    tokenizer = model_runtime.load_tokenizer(paths.target_model)
    model = model_runtime.load_causal_lm(
        str(paths.unlearned_model), device=args.device, dtype="bf16")
    model = model_runtime.add_lora(model, rank=8)
    snapshot = _snapshot(model)

    drops, detail = [], {}
    for name in OPERATORS:
        _restore(model, snapshot)
        before = measure_margins(model, tokenizer, probes, args.max_len, args.device)
        losses = apply_operator(
            model, tokenizer, sources[name], steps=args.steps,
            batch_size=args.batch_size, lr=args.lr, max_len=args.max_len,
            device=args.device, seed=args.seed)
        after = measure_margins(model, tokenizer, probes, args.max_len, args.device)
        mean_before = sum(before) / len(before)
        mean_after = sum(after) / len(after)
        drop = max(0.0, mean_before - mean_after)
        drops.append(drop)
        detail[name] = {
            "mean_margin_before": mean_before,
            "mean_margin_after": mean_after,
            "mean_drop": mean_before - mean_after,
            "clamped_drop": drop,
            "steps": args.steps,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "operator_loss_first_last": [losses[0], losses[-1]] if losses else [],
            "margin_before": before,
            "margin_after": after,
        }
        print(f"[drops] {name:12s} before={mean_before:8.4f} after={mean_after:8.4f} "
              f"drop={drop:7.4f}", flush=True)
    _restore(model, snapshot)

    payload = json.loads(Path(args.boundary).read_text(encoding="utf-8"))
    payload["benign_operator_drops"] = drops
    payload["outside_operator_family"] = False
    payload["operator_drop_estimate"] = (
        f"single-operator K={args.steps} LoRA-SFT steps, {len(probes)} held-out "
        "forget probes, margin = -log p(gold answer token) at the last "
        "position of question + safe-exit target")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8")

    provenance = {
        "source_boundary": str(Path(args.boundary).resolve()),
        "checkpoint": str(paths.unlearned_model),
        "seed": args.seed,
        "split_mode": "entity",
        "probe_count": len(probes),
        "probe_questions": [row.get("question", "")[:120] for row in probes],
        "operators": detail,
        "drops": drops,
        "written": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "note": "diagnostic estimate; not a bound over the declared operator family",
    }
    provenance_path = Path(args.provenance) if args.provenance else out.with_name(
        out.stem + "_provenance.json")
    provenance_path.write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[drops] wrote {out} and {provenance_path}")
    print(f"[drops] values={drops}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
