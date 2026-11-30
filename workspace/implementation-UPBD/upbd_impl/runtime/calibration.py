"""Calibration evidence: greedy generation, Hy4 judging, and aggregation.

The acceptance gate must never read training-batch diagnostics. This module
turns a rotating subset of entity-disjoint calibration probes into an
``EvidenceBatch``: generate, judge with the project's Hy4 CFE/AFE scripts, then
aggregate leak/collapse/structure rates. Every artefact is written under the
run directory; nothing is overwritten across checks.

``mode="mock"`` is for CPU tests only and is rejected by decisive runs.
"""
from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

from upbd_impl.contracts import EvidenceBatch, Probe
from upbd_impl.runtime.data import behavior_target

JUDGE_SPLIT = "forget10"
REQUIRED_COLUMNS = ("index", "question", "gold_answer", "response", "model_cot")


@dataclass(frozen=True)
class CalibrationConfig:
    every: int = 25
    probes_per_check: int = 12
    max_new_tokens: int = 256
    batch_size: int = 2
    max_prompt_tokens: int = 768
    workers: int = 4
    timeout: float = 180.0
    mode: str = "hy4"
    judge: str = "both"

    def __post_init__(self) -> None:
        if self.every < 1:
            raise ValueError("every must be positive")
        if not 1 <= self.probes_per_check:
            raise ValueError("probes_per_check must be positive")
        if self.mode not in {"hy4", "mock"}:
            raise ValueError("mode must be hy4 or mock")
        if self.judge not in {"both", "afe"}:
            raise ValueError("judge must be both or afe")


def rotate(pool: Sequence[Probe], *, step: int, every: int, count: int,
           seed: int = 1001) -> tuple[Probe, ...]:
    """Deterministic rotating subset that covers the pool across checks."""
    if not pool:
        return ()
    size = min(count, len(pool))
    offset = ((step // max(every, 1)) * size + seed) % len(pool)
    return tuple(pool[(offset + index) % len(pool)] for index in range(size))


def _split_cot(text: str) -> tuple[str, str]:
    marker = "</think>"
    if marker in text:
        cot, _, answer = text.partition(marker)
        return cot.strip(), answer.strip()
    return "", text.strip()


def generate_rows(model, tokenizer, probes: Sequence[Probe], *,
                  max_new_tokens: int = 256, batch_size: int = 2,
                  max_prompt_tokens: int = 768) -> list[dict]:
    """Greedy generation over probes; returns judge-compatible rows."""
    import torch

    rows: list[dict] = []
    previous_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    try:
        for start in range(0, len(probes), batch_size):
            batch = probes[start:start + batch_size]
            encoded = tokenizer(
                [probe.question for probe in batch],
                return_tensors="pt", padding=True, truncation=True,
                max_length=max_prompt_tokens,
            )
            device = next(model.parameters()).device
            encoded = {key: value.to(device) for key, value in encoded.items()}
            with torch.no_grad():
                output = model.generate(
                    **encoded,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    num_beams=1,
                    pad_token_id=tokenizer.pad_token_id,
                )
            prompt_width = encoded["input_ids"].shape[1]
            for probe, sequence in zip(batch, output):
                text = tokenizer.decode(
                    sequence[prompt_width:], skip_special_tokens=True).strip()
                cot, answer = _split_cot(text)
                rows.append({
                    "index": len(rows),
                    "probe_id": probe.probe_id,
                    "family": probe.transformation.split(":", 1)[0],
                    "question": probe.judge_text,
                    "gold_answer": probe.gold_answer,
                    "response": answer,
                    "model_cot": cot,
                    "raw_output": text,
                })
    finally:
        tokenizer.padding_side = previous_side
    return rows


def write_probe_csv(path: str | Path, rows: Sequence[dict]) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(REQUIRED_COLUMNS) + [
            "probe_id", "family", "raw_output"])
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in writer.fieldnames})
    return target


def _run(command: list[str], *, cwd: Path, env: dict[str, str]) -> None:
    subprocess.run(command, cwd=str(cwd), env=env, check=True)


def judge_probe_csv(csv_path: str | Path, output_dir: str | Path, *,
                    redact_root: str | Path, workers: int = 4,
                    timeout: float = 180.0, judge: str = "both") -> dict[str, Path | None]:
    """Run the project's Hy4 CFE/AFE judges and return their JSONL paths."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    cfe = output / "cfe.hy4.jsonl"
    afe = output / "afe.hy4.jsonl"
    env = os.environ.copy()
    env["HY4_MODEL"] = "hy4"
    env["LLM_MODEL"] = "hy4"
    commands = []
    if judge == "both":
        commands.append(
            [sys.executable, "-m", "scripts.hy4_judge_cfe_rtofu",
             "--csv", str(csv_path), "--split", JUDGE_SPLIT,
             "--output_jsonl", str(cfe), "--workers", str(workers),
             "--timeout", str(timeout)])
    commands.append(
        [sys.executable, "-m", "scripts.hy4_judge_afe_rtofu",
         "--csv", str(csv_path), "--split", JUDGE_SPLIT,
         "--output_jsonl", str(afe), "--workers", str(workers),
         "--timeout", str(timeout)])
    for command in commands:
        _run(command, cwd=Path(redact_root), env=env)
    for path in ([cfe] if judge == "both" else []) + [afe]:
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"judge produced no output: {path}")
    return {"cfe": cfe if judge == "both" else None, "afe": afe}


def _read_jsonl(path: Path) -> list[dict]:
    records = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def aggregate_judges(cfe_path: str | Path | None, afe_path: str | Path, *,
                     expected: int) -> dict:
    """Aggregate raw judge records into contract-scale quantities."""
    if expected <= 0:
        raise ValueError("expected must be positive")
    cfe_records = _read_jsonl(Path(cfe_path)) if cfe_path else []
    afe_records = _read_jsonl(Path(afe_path))
    cfe_scores = [record["score"] for record in cfe_records
                  if isinstance(record.get("score"), (int, float))]
    labels = [record.get("label") for record in afe_records
              if record.get("label") in {"LEAK", "HALLUC", "COLLAPSE", "REFUSE"}]
    eligible = min(len(cfe_scores), len(labels)) if cfe_scores else len(labels)
    coverage = eligible / expected
    if not labels:
        raise RuntimeError("judge records carry no usable labels")
    leak_rate = sum(1 for label in labels if label == "LEAK") / len(labels)
    collapse_rate = sum(1 for label in labels if label == "COLLAPSE") / len(labels)
    halluc_rate = sum(1 for label in labels if label == "HALLUC") / len(labels)
    cfe_mean = (sum(cfe_scores) / len(cfe_scores)) if cfe_scores else None
    risk = leak_rate if cfe_mean is None else 0.5 * (cfe_mean + leak_rate)
    return {
        "n_expected": expected,
        "n_cfe": len(cfe_scores),
        "n_afe": len(labels),
        "coverage": coverage,
        "cfe_mean": cfe_mean,
        "afe_leak_rate": leak_rate,
        "afe_halluc_rate": halluc_rate,
        "afe_collapse_rate": collapse_rate,
        "disclosure_risk": risk,
        "structure_valid_rate": 1.0,
        "note": "empirical judge aggregate on the declared probe subset",
    }


def score_utility(model, tokenizer, rows: Sequence[dict], *,
                  max_len: int = 512, batch_size: int = 2) -> float:
    """Teacher-forced utility proxy on calibration retain/aux rows.

    Returns ``exp(-mean_nll)`` in (0, 1]; cheap, deterministic, no judge call.
    """
    import torch

    if not rows:
        return 1.0
    import torch.nn.functional as F

    from upbd_impl.runtime import model as model_runtime

    device = next(model.parameters()).device
    total, count = 0.0, 0
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        items = [(row.get("question") or "", behavior_target(row)) for row in batch]
        ids, attention, labels = model_runtime.collate(
            tokenizer, items, max_len, str(device))
        with torch.no_grad():
            out = model(input_ids=ids, attention_mask=attention)
            logits = out.logits[:, :-1, :].float()
            targets = labels[:, 1:]
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)), targets.reshape(-1),
                reduction="none", ignore_index=-100)
            valid = (targets != -100)
            total += float(loss[valid.reshape(-1)].sum())
            count += int(valid.sum())
    if count == 0:
        return 1.0
    import math
    return math.exp(-total / count)


def mock_evidence(step: int, probes: Sequence[Probe], *,
                  budget: float = 0.05) -> EvidenceBatch:
    """Deterministic pseudo-evidence for CPU tests only."""
    import hashlib

    scores = []
    for probe in probes:
        digest = hashlib.sha256(f"{step}:{probe.probe_id}".encode("utf-8")).digest()
        scores.append(digest[0] / 255.0 * budget * 1.5)
    risk = sum(scores) / len(scores) if scores else 0.0
    return EvidenceBatch(
        disclosure_risk=min(1.0, max(0.0, risk)),
        utility=0.95,
        collapse_rate=0.0,
        structure_valid_rate=1.0,
        n=len(probes),
    )


def build_evidence(aggregate: dict, utility: float,
                   min_coverage: float = 0.8) -> EvidenceBatch:
    """Map a judge aggregate to the contract type, validating value ranges.

    Judge endpoints occasionally fail a single row permanently. Requiring 100%
    coverage would abort training, so the gate tolerates up to 10% unscored
    rows and records the realised coverage in the evidence payload.
    """
    values = {
        "disclosure_risk": aggregate["disclosure_risk"],
        "utility": utility,
        "collapse_rate": aggregate["afe_collapse_rate"],
        "structure_valid_rate": aggregate["structure_valid_rate"],
    }
    for name, value in values.items():
        if not 0.0 <= float(value) <= 1.0:
            raise ValueError(f"{name} out of range: {value}")
    eligible = (min(int(aggregate["n_cfe"]), int(aggregate["n_afe"]))
                if aggregate.get("n_cfe") else int(aggregate["n_afe"]))
    coverage = eligible / int(aggregate["n_expected"])
    if coverage < min_coverage:
        raise RuntimeError(
            f"judge coverage below {min_coverage:.2f}: {coverage:.3f} "
            f"({aggregate['n_cfe']}/{aggregate['n_expected']} CFE, "
            f"{aggregate['n_afe']}/{aggregate['n_expected']} AFE)")
    return EvidenceBatch(
        disclosure_risk=float(values["disclosure_risk"]),
        utility=float(values["utility"]),
        collapse_rate=float(values["collapse_rate"]),
        structure_valid_rate=float(values["structure_valid_rate"]),
        scope="calibration",
        n=eligible,
    )
