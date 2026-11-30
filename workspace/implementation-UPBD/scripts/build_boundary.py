#!/usr/bin/env python3
"""Read a target/unlearned checkpoint pair into a tri-layer boundary asset.

The reader is deterministic given (checkpoint pair, CSV, split seed, rank):

* ``sensitive_basis``  leading right-singular directions of the last-layer
  activation difference on the declared probes;
* ``parameter_weights`` per-module relative update norms, max-normalised;
* ``surrogate_epsilon``  quantile of the teacher-forced disclosure proxy.

``--stability-seeds`` rebuilds the split (not the forward pass) for several
seeds and reports the T0 stability gate.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from upbd_impl.core.boundary import (  # noqa: E402
    BoundaryConfig, BoundaryReport, StabilityThresholds, basis_tensor,
    compare_boundaries, estimate_parameter_weights, estimate_sensitive_basis,
    estimate_surrogate_epsilon, explained_variance, probe_risk, write_json,
)
from upbd_impl.runtime import model as model_runtime  # noqa: E402
from upbd_impl.runtime.data import (  # noqa: E402
    load_entity_map, read_csv_rows, split_rows,
)
from upbd_impl.runtime.device import resolve_device  # noqa: E402


def _parse_seeds(value: str) -> list[int]:
    seeds = [int(item) for item in value.split(",") if item.strip()]
    if any(seed < 0 for seed in seeds):
        raise ValueError("seeds must be non-negative")
    if len(set(seeds)) != len(seeds):
        raise ValueError("duplicate seeds")
    return seeds


def _answer_target(row: dict) -> str:
    text = (row.get("gold_cot") or "").strip()
    answer = (row.get("gold_answer") or "").strip()
    if text and answer:
        return f"{text}\n</think>\n\n{answer}"
    return answer or text


@torch.no_grad()
def collect(model, tokenizer, items, *, max_len: int, batch_size: int):
    last_hidden, risks, margins = [], [], []
    for start in range(0, len(items), batch_size):
        batch = items[start:start + batch_size]
        ids, attention, labels = model_runtime.collate(
            tokenizer, batch, max_len, "cpu")
        out = model(input_ids=ids.to(model.device),
                    attention_mask=attention.to(model.device),
                    output_hidden_states=True)
        hidden = out.hidden_states[-1]
        logits = out.logits
        lengths = attention.sum(1)
        answer_len = (labels != -100).sum(1)
        prompt_len = (lengths - answer_len).clamp(min=1)
        position = (prompt_len - 1).clamp(min=0, max=hidden.shape[1] - 1)
        rows_index = torch.arange(hidden.shape[0])
        last_hidden.append(hidden[rows_index, position].float().cpu())

        first_answer = (labels != -100).float().argmax(dim=1)
        token_ids = labels[torch.arange(labels.shape[0]), first_answer].clamp(min=0)
        step_logits = logits[rows_index, position].float()
        logp = torch.log_softmax(step_logits, dim=-1)
        token_logp = logp[torch.arange(labels.shape[0]), token_ids]
        margins.append((-token_logp).double().cpu())
        risks.append(probe_risk((-token_logp).double(), 1.0).float().cpu())
    return torch.cat(last_hidden), torch.cat(margins), torch.cat(risks)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--unlearned", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--forget-csv", required=True)
    parser.add_argument("--out", required=True,
                        help="JSON file, or directory when --stability-seeds is set")
    parser.add_argument("--seed", type=int, default=1001)
    parser.add_argument("--stability-seeds", default="")
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--epsilon", type=float, default=0.05)
    parser.add_argument("--epsilon-quantile", type=float, default=0.95)
    parser.add_argument("--split-mode", choices=("entity", "question"), default="entity")
    parser.add_argument("--entity-map", default="")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--dtype", default="bf16")
    parser.add_argument("--max-len", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-rows", type=int, default=0)
    args = parser.parse_args(argv)

    if args.split_mode == "entity" and not (args.entity_map or
                                            os.environ.get("UPBD_IMPL_ENTITY_MAP_JSON")):
        parser.error("entity split requires --entity-map or UPBD_IMPL_ENTITY_MAP_JSON")
    device = resolve_device(args.device)
    config = BoundaryConfig(rank=args.rank, epsilon=args.epsilon,
                            epsilon_quantile=args.epsilon_quantile)

    rows = read_csv_rows(args.forget_csv)
    if args.max_rows:
        rows = rows[: args.max_rows]
    if len(rows) < 3:
        parser.error("need at least three rows")
    entity_map = None
    if args.split_mode == "entity":
        if args.entity_map:
            os.environ["UPBD_IMPL_ENTITY_MAP_JSON"] = args.entity_map
        entity_map = load_entity_map()

    items = [(row.get("question") or "", _answer_target(row)) for row in rows]
    tokenizer = model_runtime.load_tokenizer(args.target)
    print(f"loading target: {args.target}")
    target_model = model_runtime.load_causal_lm(
        args.target, device=args.device, dtype=args.dtype)
    target_model.eval()
    print(f"loading unlearned: {args.unlearned}")
    unlearned_model = model_runtime.load_causal_lm(
        args.unlearned, device=args.device, dtype=args.dtype)
    unlearned_model.eval()

    target_hidden, _, _ = collect(
        target_model, tokenizer, items, max_len=args.max_len,
        batch_size=args.batch_size)
    unlearned_hidden, margins, risks = collect(
        unlearned_model, tokenizer, items, max_len=args.max_len,
        batch_size=args.batch_size)
    delta_hidden = target_hidden - unlearned_hidden

    weights = estimate_parameter_weights(
        target_model.state_dict(), unlearned_model.state_dict())
    del target_model, unlearned_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    seeds = _parse_seeds(args.stability_seeds) if args.stability_seeds else [args.seed]
    reports: list[BoundaryReport] = []
    for seed in seeds:
        partitioned = split_rows(
            rows, mode=args.split_mode, seed=seed, entity_map=entity_map)
        train_ids = [int(entry["probe_id"]) for entry in partitioned["manifest"]["train"]]
        if len(train_ids) < config.rank + 2:
            parser.error(f"seed {seed}: only {len(train_ids)} train probes")
        index = torch.tensor(train_ids)
        basis, singular = estimate_sensitive_basis(delta_hidden[index], config.rank)
        train_risks = risks[index]
        report = BoundaryReport(
            checkpoint=str(args.unlearned),
            target_checkpoint=str(args.target),
            seed=seed,
            rank=int(basis.shape[1]),
            epsilon=config.epsilon,
            surrogate_epsilon=estimate_surrogate_epsilon(
                train_risks, config.epsilon_quantile),
            observed_risk=float(train_risks.mean()),
            n_probes=len(train_ids),
            hidden_dim=int(basis.shape[0]),
            sensitive_basis=basis.tolist(),
            parameter_weights=weights,
            probe_scope=("direct",),
            split_mode=args.split_mode,
            explained_variance=explained_variance(
                singular, float(delta_hidden[index].square().sum())),
        )
        reports.append(report)
        print(f"seed {seed}: train_probes={len(train_ids)} "
              f"surrogate_epsilon={report.surrogate_epsilon:.4f} "
              f"explained={report.explained_variance:.3f}")

    if args.stability_seeds:
        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)
        for report in reports:
            write_json(out_dir / f"boundary_s{report.seed}.json", report.to_json())
        if len(reports) < 2:
            parser.error("--stability-seeds needs at least two seeds")
        stability = compare_boundaries(
            f"{args.unlearned} -> {args.target}", reports, StabilityThresholds())
        write_json(out_dir / "boundary_stability.json", stability.to_json())
        print(json.dumps(stability.to_json(), ensure_ascii=False, indent=2))
        return 0 if stability.passed else 3

    report = reports[0]
    write_json(args.out, report.to_json())
    orthogonality = (basis_tensor(report).transpose(0, 1) @ basis_tensor(report)
                     - torch.eye(report.rank)).abs().max().item()
    print(f"wrote {args.out}; basis orthogonality error={orthogonality:.2e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
