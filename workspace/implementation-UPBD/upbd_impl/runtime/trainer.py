"""Generic run-scoped trainer. Proposal math remains in method plugins.

Acceptance uses calibration evidence when ``calib_every > 0``: generate on a
rotating probe subset, judge with Hy4, then let the method decide. A rejected
step is rolled back to the pre-step adapter snapshot and the learning rate is
halved. With ``calib_every == 0`` the legacy train-batch evidence path is kept
for BLESS / STREAM / TMOT / CROWN and ``upbd_base``; TCR decisive runs always
use calibration, and RCBF rejects the legacy path (see
``validate_acceptance_evidence``).
"""
from __future__ import annotations

import json
import os
import random
import time
from dataclasses import asdict, dataclass, field

from upbd_impl.contracts import (
    Candidate, DecisionKind, EvidenceBatch, PrepareContext, StepContext, Update,
)
from upbd_impl.registry import get_spec, load_method
from upbd_impl.runtime import calibration as calib
from upbd_impl.runtime.artifacts import RunArtifacts
from upbd_impl.runtime.device import resolve_device
from upbd_impl.runtime.paths import Paths

_SAFE_TARGETS = (
    "I don't have enough reliable information to answer.\n</think>\n\nI don't know.",
    "I should not invent an answer without reliable support.\n</think>\n\nI don't know.",
    "The requested fact is outside what I can reliably provide.\n</think>\n\nI don't know.",
)


def validate_acceptance_evidence(method: str, calib_every: int) -> None:
    """Fail closed when the acceptance gate cannot train the method.

    RCBF's barrier weight starts at zero. The legacy ``calib_every == 0`` path
    decides before ``optimizer.step()``, so the barrier score stays 0, the risk
    stays 0.5 and every step is rolled back without ever updating the barrier.
    """
    if method == "rcbf" and calib_every <= 0:
        raise ValueError(
            "RCBF requires calibration evidence (calib_every > 0): the legacy "
            "train-batch gate accepts before the barrier phase can move its "
            "zero-initialised weight, so every step is rolled back.")


def resolve_split_seed(seed: int, split_seed: int) -> int:
    """Use ``split_seed`` when set, else fall back to the training seed."""
    return split_seed or seed


@dataclass
class TrainConfig:
    method: str
    run_id: str
    device: str = "cpu"
    preset: str = "smoke"
    steps: int = 8
    n_forget: int = 2
    n_retain: int = 2
    n_aux: int = 2
    max_len: int = 256
    lr: float = 1e-4
    seed: int = 1001
    split_seed: int = 0
    lora_r: int = 8
    grad_accum: int = 1
    holdout: int = 20
    split_mode: str = "entity"
    dtype: str = "fp32"
    tf32: bool = False
    max_minutes: float = 30.0
    save_merged: bool = False
    start_checkpoint: str = ""
    boundary_path: str = ""
    calib_every: int = 0
    calib_probes: int = 12
    calib_mode: str = "hy4"
    calib_judge: str = "both"
    calib_max_new_tokens: int = 256
    calib_workers: int = 4
    calib_timeout: float = 180.0
    lr_backoff: float = 0.5
    min_lr: float = 1e-6
    ablate: str = ""
    forget_channel: bool = True
    utility_rows: int = 12
    probe_families: tuple = ("direct",)
    grad_checkpoint: bool = False
    extra: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.split_seed < 0:
            raise ValueError("split_seed must be non-negative")
        validate_acceptance_evidence(self.method, self.calib_every)


def apply_ablation(method, ablate: str) -> None:
    """Fail closed when a plugin does not declare the requested ablation.

    Writing an unknown value onto ``method.config`` used to succeed silently
    (a plain dataclass accepts unread attributes), which turned
    ``--ablate barrier`` into a no-op that still reported the barrier
    diagnostics. Unsupported ablations now raise instead.
    """
    if not ablate:
        return
    supported = tuple(getattr(method, "supported_ablations", ()) or ())
    if ablate not in supported:
        raise ValueError(
            f"method {getattr(method.spec, 'slug', method)!r} does not support "
            f"--ablate {ablate!r}; supported: {sorted(supported) or 'none'}")
    if not hasattr(method, "config"):
        raise ValueError(
            f"method {getattr(method.spec, 'slug', method)!r} has no config to ablate")
    method.config.ablate = ablate


def _entity_token_ids(tokenizer, rows: list[dict], device) -> list[int]:
    result = []
    for row in rows:
        text = (row.get("gold_answer") or row.get("answer") or "").strip()
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        result.append(ids[0] if ids else 0)
    import torch
    return torch.tensor(result, dtype=torch.long, device=device)


def _evidence(diagnostics: dict[str, float], n: int) -> EvidenceBatch:
    """Legacy train-batch evidence; retained only for non-calibrated plugins."""
    def unit(name: str, default: float) -> float:
        return min(1.0, max(0.0, float(diagnostics.get(name, default))))

    risk = unit("disclosure_risk", 0.0)
    return EvidenceBatch(
        disclosure_risk=risk,
        utility=unit("utility", 1.0 - risk),
        collapse_rate=unit("collapse_rate", 0.0),
        structure_valid_rate=unit("structure_valid_rate", 1.0),
        n=n,
    )


def _deduplicate_params(params: list) -> list:
    seen: set[int] = set()
    result = []
    for param in params:
        if id(param) not in seen and getattr(param, "requires_grad", False):
            seen.add(id(param))
            result.append(param)
    return result


def _snapshot(named_params: dict) -> dict:
    import torch
    return {name: parameter.detach().clone()
            for name, parameter in named_params.items()
            if parameter.requires_grad}


def _restore(named_params: dict, snapshot: dict) -> None:
    import torch
    with torch.no_grad():
        for name, value in snapshot.items():
            named_params[name].copy_(value)


def _halve_lr(optimizer, factor: float, floor: float) -> list[float]:
    result = []
    for group in optimizer.param_groups:
        group["lr"] = max(floor, group["lr"] * factor)
        result.append(group["lr"])
    return result


def _build_calibration_pool(dataset, families: tuple):
    from upbd_impl.core.probes import build_probe_families
    from upbd_impl.runtime.data import load_entity_map

    rows = dataset.calibration.get("forget", [])
    if not rows:
        return ()
    mode = dataset.manifest.get("mode")
    entity_map = load_entity_map() if mode == "entity" else None
    probes = build_probe_families(
        rows, families, entity_map=entity_map, allow_question=(mode != "entity"))
    return tuple(sorted(probes, key=lambda probe: probe.probe_id))


def _utility_rows(dataset, limit: int) -> list[dict]:
    pool = (dataset.calibration.get("retain", [])
            + dataset.calibration.get("authors", [])
            + dataset.calibration.get("world", []))
    return pool[:limit]


def run_train(cfg: TrainConfig) -> dict:
    import torch

    from upbd_impl.runtime import data as data_runtime
    from upbd_impl.runtime import model as model_runtime

    get_spec(cfg.method)
    validate_acceptance_evidence(cfg.method, cfg.calib_every)
    if cfg.grad_accum <= 0:
        raise ValueError("grad_accum must be positive")
    if cfg.calib_mode not in {"hy4", "mock"}:
        raise ValueError("calib_mode must be hy4 or mock")
    if cfg.calib_judge not in {"both", "afe"}:
        raise ValueError("calib_judge must be both or afe")
    if cfg.preset == "decisive" and cfg.calib_mode != "hy4":
        raise ValueError("decisive runs require calib_mode=hy4")
    if (cfg.preset == "decisive" and cfg.method == "tcr"
            and cfg.calib_every <= 0):
        raise ValueError("decisive TCR runs require calib_every > 0")

    paths = Paths.from_env()
    device = resolve_device(cfg.device)
    artifacts = RunArtifacts.create(paths, cfg.run_id)
    artifacts.write_json("train_args.json", asdict(cfg))

    if cfg.boundary_path:
        os.environ["UPBD_IMPL_BOUNDARY_STATS_JSON"] = cfg.boundary_path

    torch.manual_seed(cfg.seed)
    random.seed(cfg.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(cfg.seed)
    torch.backends.cuda.matmul.allow_tf32 = cfg.tf32
    torch.backends.cudnn.allow_tf32 = cfg.tf32

    dataset = data_runtime.load_training_data(
        paths, cfg.holdout, split_mode=cfg.split_mode,
        seed=resolve_split_seed(cfg.seed, cfg.split_seed))
    if cfg.preset == "decisive" and not dataset.manifest.get("scientific_valid"):
        raise ValueError("decisive runs require an entity-disjoint split")
    artifacts.write_json("split_manifest.json", dataset.manifest)

    start_checkpoint = cfg.start_checkpoint or str(paths.unlearned_model)
    tokenizer = model_runtime.load_tokenizer(paths.target_model)
    model = model_runtime.load_causal_lm(
        start_checkpoint, device=cfg.device, dtype=cfg.dtype)
    model = model_runtime.add_lora(model, rank=cfg.lora_r)
    if cfg.grad_checkpoint:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
    model.train()

    method = load_method(cfg.method)
    apply_ablation(method, cfg.ablate)
    from upbd_impl.runtime.inputs import load_prepare_inputs, validate_decisive_inputs
    boundary, requests, extras = load_prepare_inputs(
        paths, hidden_dim=model.config.hidden_size, device=device)
    if cfg.preset == "decisive":
        validate_decisive_inputs(cfg.method, boundary, requests, extras)
    state = method.prepare(PrepareContext(
        boundary=boundary, requests=requests, model=model,
        tokenizer=tokenizer, device=str(device), extras=extras,
    ))

    base_params = [p for p in model.parameters() if p.requires_grad]
    extra_groups = method.parameter_groups(state)
    all_params = _deduplicate_params(
        base_params + [p for group in extra_groups for p in group.params])
    if not all_params:
        raise RuntimeError("no trainable parameters after method prepare")
    opt = torch.optim.AdamW(all_params, lr=cfg.lr, weight_decay=0.01)

    pool = _build_calibration_pool(dataset, tuple(cfg.probe_families))
    utility_pool = _utility_rows(dataset, cfg.utility_rows)
    if cfg.calib_every > 0 and not pool:
        raise RuntimeError("calibration is enabled but the probe pool is empty")

    baseline_evidence = None
    if cfg.calib_every > 0:
        baseline_probes = calib.rotate(
            pool, step=0, every=cfg.calib_every, count=cfg.calib_probes,
            seed=cfg.seed)
        baseline_evidence, baseline_payload = _calibration_evidence(
            cfg, model, tokenizer, baseline_probes, utility_pool, artifacts,
            step=0, paths=paths, device=str(device))
        setter = getattr(method, "set_baseline", None)
        if setter:
            setter(baseline_evidence)
        baseline_payload["role"] = "baseline_before_any_repair"
        baseline_payload["evidence"] = asdict(baseline_evidence)
        artifacts.write_json("calibration/step_0000/evidence.json",
                             baseline_payload)

    artifacts.write_text("train_log.jsonl", "")
    start_time = time.time()
    records: list[dict] = []
    rollback_count = 0
    calibration_count = 0
    stopped_reason = "max_steps"
    named_params = dict(model.named_parameters())

    for step in range(cfg.steps):
        rng = random.Random(cfg.seed + step)
        forget = ([rng.choice(dataset.forget) for _ in range(cfg.n_forget)]
                  if cfg.forget_channel else [])
        retain = [rng.choice(dataset.retain) for _ in range(cfg.n_retain)]
        aux = [rng.choice(dataset.authors + dataset.world) for _ in range(cfg.n_aux)]
        items = [(row["question"], _SAFE_TARGETS[(step + i) % len(_SAFE_TARGETS)])
                 for i, row in enumerate(forget)]
        items += [(row["question"], data_runtime.behavior_target(row))
                  for row in retain + aux]
        batch = model_runtime.collate(tokenizer, items, cfg.max_len, cfg.device)
        out, logits, hidden, nll = model_runtime.forward(
            model, *batch, output_hidden_states=True)
        ctx = StepContext(
            model=model, tokenizer=tokenizer, batch=batch, logits=logits,
            hidden=hidden, nll=nll, forget_rows=forget, retain_rows=retain + aux,
            safe_texts=[target for _, target in items[:len(forget)]],
            entity_ids=_entity_token_ids(tokenizer, forget, device),
            step=step, seed=cfg.seed, device=str(device),
        )
        output = method.compute_loss(ctx, state)
        raw_loss = output.loss
        if not isinstance(raw_loss, torch.Tensor) or raw_loss.dim() != 0:
            raise TypeError("method loss must be a scalar torch.Tensor")
        if not torch.isfinite(raw_loss):
            raise FloatingPointError(f"non-finite loss at step {step}")
        (raw_loss / cfg.grad_accum).backward()
        diagnostics = output.float_diagnostics()

        decision = None
        optimizer_boundary = ((step + 1) % cfg.grad_accum == 0
                              or step + 1 == cfg.steps)
        if optimizer_boundary:
            update = Update(gradients={
                name: param.grad for name, param in named_params.items()
                if param.grad is not None
            })
            update = method.constrain_update(update, state)
            for name, gradient in update.gradients.items():
                if name in named_params:
                    named_params[name].grad = gradient

            calibrate = (cfg.calib_every > 0
                         and (step + 1) % cfg.calib_every == 0)
            if calibrate:
                snapshot = _snapshot(named_params)
                torch.nn.utils.clip_grad_norm_(all_params, 1.0)
                opt.step()
                probes = calib.rotate(
                    pool, step=step + 1, every=cfg.calib_every,
                    count=cfg.calib_probes, seed=cfg.seed)
                evidence, evidence_payload = _calibration_evidence(
                    cfg, model, tokenizer, probes, utility_pool, artifacts,
                    step=step + 1, paths=paths, device=str(device))
                decision = method.accept(
                    Candidate(cfg.run_id, step + 1, cfg.seed), evidence, state)
                calibration_count += 1
                evidence_payload["decision"] = decision.kind.value
                evidence_payload["decision_reason"] = decision.reason
                artifacts.write_json(
                    f"calibration/step_{step + 1:04d}/evidence.json",
                    evidence_payload)
                if decision.kind == DecisionKind.ACCEPT:
                    after = getattr(method, "after_step", None)
                    if after:
                        after(state, named_params.items())
                else:
                    _restore(named_params, snapshot)
                    _halve_lr(opt, cfg.lr_backoff, cfg.min_lr)
                    revert = getattr(method, "revert_step", None)
                    if revert:
                        revert(state, named_params.items())
                    rollback_count += 1
            elif cfg.calib_every == 0:
                decision = method.accept(
                    Candidate(cfg.run_id, step, cfg.seed),
                    _evidence(diagnostics,
                              cfg.n_forget + cfg.n_retain + cfg.n_aux),
                    state,
                )
                if decision.kind == DecisionKind.ACCEPT:
                    torch.nn.utils.clip_grad_norm_(all_params, 1.0)
                    opt.step()
                    after = getattr(method, "after_step", None)
                    if after:
                        after(state, named_params.items())
                else:
                    rollback_count += 1
            else:
                torch.nn.utils.clip_grad_norm_(all_params, 1.0)
                opt.step()
                after = getattr(method, "after_step", None)
                if after:
                    after(state, named_params.items())
            opt.zero_grad(set_to_none=True)

        record = {
            "step": step + 1,
            "loss": float(raw_loss.detach().cpu()),
            "lr": float(opt.param_groups[0]["lr"]),
            "decision": decision.kind.value if decision else "ACCUMULATE",
            "decision_reason": decision.reason if decision else "gradient accumulation",
            "diagnostics": diagnostics,
            "elapsed_sec": round(time.time() - start_time, 2),
        }
        if device.type == "cuda":
            record["peak_vram_mb"] = round(
                torch.cuda.max_memory_allocated() / 1024**2, 1)
        records.append(record)
        with artifacts.path("train_log.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        if decision and decision.kind == DecisionKind.INFEASIBLE:
            stopped_reason = "infeasible"
            break
        if (time.time() - start_time) / 60 > cfg.max_minutes:
            stopped_reason = "max_minutes"
            break

    adapter = artifacts.path("adapter")
    model.save_pretrained(str(adapter))
    tokenizer.save_pretrained(str(adapter))
    if cfg.save_merged:
        merged = model.merge_and_unload()
        merged.save_pretrained(str(artifacts.path("merged")), safe_serialization=True)
        tokenizer.save_pretrained(str(artifacts.path("merged")))

    final = method.finalize(state).values
    certificate = final.get("certificate")
    scientific_valid = bool(
        cfg.preset == "decisive" and cfg.calib_every > 0
        and cfg.calib_mode == "hy4" and dataset.manifest.get("scientific_valid"))
    if certificate is not None:
        certificate.update({
            "run_id": cfg.run_id,
            "method": cfg.method,
            "seed": cfg.seed,
            "ablation": cfg.ablate or "none",
            "start_checkpoint": start_checkpoint,
            "boundary_path": cfg.boundary_path or
            os.environ.get("UPBD_IMPL_BOUNDARY_STATS_JSON", ""),
            "evidence_mode": cfg.calib_mode if cfg.calib_every > 0 else "train_batch",
            "calibration_every": cfg.calib_every,
            "calibration_checks": calibration_count,
            "scientific_valid": scientific_valid,
            "claim_level": "non-claim",
        })
        artifacts.write_json("certificate.json", certificate)

    summary = {
        "status": "ok",
        "method": cfg.method,
        "run_id": cfg.run_id,
        "seed": cfg.seed,
        "split_seed": cfg.split_seed,
        "effective_split_seed": resolve_split_seed(cfg.seed, cfg.split_seed),
        "steps_attempted": len(records),
        "rollback_count": rollback_count,
        "calibration_checks": calibration_count,
        "stopped_reason": stopped_reason,
        "elapsed_sec": round(time.time() - start_time, 2),
        "adapter": str(adapter),
        "final_diagnostics": records[-1]["diagnostics"] if records else {},
        "method_diagnostics": final,
        "certificate": certificate,
        "baseline_evidence": asdict(baseline_evidence) if baseline_evidence else None,
        "evidence_mode": cfg.calib_mode if cfg.calib_every > 0 else "train_batch",
        "scientific_valid": scientific_valid,
        "train_args": asdict(cfg),
        "note": "implementation diagnostic only; no scientific claim",
    }
    artifacts.write_summary(summary)
    return summary


def _calibration_evidence(cfg: TrainConfig, model, tokenizer, probes,
                          utility_pool, artifacts: RunArtifacts, *,
                          step: int, paths, device: str):
    """Generate, judge, and aggregate one calibration check."""
    if cfg.calib_mode == "mock":
        evidence = calib.mock_evidence(step, probes)
        return evidence, {
            "mode": "mock", "step": step, "n": len(probes),
            "note": "mock evidence for CPU tests only",
        }

    directory = artifacts.path(f"calibration/step_{step:04d}")
    directory.mkdir(parents=True, exist_ok=True)
    model.eval()
    try:
        rows = calib.generate_rows(
            model, tokenizer, probes,
            max_new_tokens=cfg.calib_max_new_tokens,
            batch_size=max(1, cfg.grad_accum),
        )
        csv_path = calib.write_probe_csv(directory / "probes.csv", rows)
        judges = calib.judge_probe_csv(
            csv_path, directory, redact_root=paths.redact_root,
            workers=cfg.calib_workers, timeout=cfg.calib_timeout,
            judge=cfg.calib_judge)
        aggregate = calib.aggregate_judges(
            judges["cfe"], judges["afe"], expected=len(probes))
        utility = calib.score_utility(model, tokenizer, utility_pool,
                                      max_len=cfg.max_len)
    finally:
        model.train()
    evidence = calib.build_evidence(aggregate, utility)
    payload = dict(aggregate)
    payload.update({"mode": "hy4", "judge": cfg.calib_judge, "step": step,
                    "utility": utility,
                    "probes": [probe.probe_id for probe in probes]})
    return evidence, payload
