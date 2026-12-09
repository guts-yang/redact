"""Build fail-closed decisive JSON inputs for STREAM / CROWN / TMOT.

``requests`` is CPU-only. ``reference`` loads the frozen target model and must
be run on the same GPU used by the decisive training queue.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from upbd_impl.contracts import RequestSpec
from upbd_impl.methods.crown.core import find_conflicts
from upbd_impl.methods.stream.core import direct_request_conflict
from upbd_impl.runtime import data as data_runtime
from upbd_impl.runtime import model as model_runtime
from upbd_impl.runtime.paths import Paths, env
from upbd_impl.runtime.trainer import _SAFE_TARGETS, resolve_split_seed

SEED = 1001
SPLIT_SEED = 1001
N_FORGET = 2
N_RETAIN = 2
N_AUX = 2
MAX_LEN = 256
BATCHES = {
    "smoke": (1, 1, 1),
    "decisive": (N_FORGET, N_RETAIN, N_AUX),
}
DEFAULT_OUT = Path(
    "/jizhicfs/chenyliao/lrm-unlearning/results/upbd_impl/_assets/decisive_inputs_s1001")
DEFAULT_ENTITY_MAP = Path(
    "/jizhicfs/chenyliao/lrm-unlearning/results/upbd_impl/_assets/entity_map.json")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _request_specs(payload: list[dict]) -> tuple[RequestSpec, ...]:
    return tuple(RequestSpec(
        request_id=str(item["request_id"]),
        forget=tuple(item.get("forget", ())),
        protect=tuple(item.get("protect", ())),
        aux=tuple(item.get("aux", ())),
        risk_budget=float(item.get("risk_budget", 0.05)),
        min_utility=float(item.get("min_utility", 0.0)),
    ) for item in payload)


def build_requests(out: Path, *, conflict: bool = False) -> dict:
    entity_map_path = Path(env("ENTITY_MAP_JSON") or str(DEFAULT_ENTITY_MAP))
    entity_map = json.loads(entity_map_path.read_text(encoding="utf-8"))
    entities = sorted({str(value).strip() for value in entity_map.values() if str(value).strip()})
    if len(entities) < 9:
        raise ValueError(f"entity map has only {len(entities)} entities; need >= 9")
    chosen = entities[:9]
    if conflict:
        requests = [
            {
                "request_id": "r1",
                "forget": [chosen[0]],
                "protect": [chosen[1]],
                "aux": [chosen[2]],
                "risk_budget": 0.05,
                "min_utility": 0.0,
            },
            {
                "request_id": "r2",
                "forget": [chosen[3]],
                "protect": [chosen[0]],
                "aux": [chosen[4]],
                "risk_budget": 0.05,
                "min_utility": 0.0,
            },
            {
                "request_id": "r3",
                "forget": [chosen[5]],
                "protect": [chosen[6]],
                "aux": [chosen[7]],
                "risk_budget": 0.05,
                "min_utility": 0.0,
            },
        ]
    else:
        requests = [
            {
                "request_id": f"r{i + 1}",
                "forget": [chosen[i * 3]],
                "protect": [chosen[i * 3 + 1]],
                "aux": [chosen[i * 3 + 2]],
                "risk_budget": 0.05,
                "min_utility": 0.0,
            }
            for i in range(3)
        ]
    specs = _request_specs(requests)
    found = find_conflicts(specs)
    if conflict:
        if len(found) != 1:
            raise ValueError(f"conflict request set must have exactly one conflict, got {found}")
    elif found or direct_request_conflict(specs):
        raise ValueError("generated requests are not feasible")
    path = out / ("requests_conflict.json" if conflict else "requests.json")
    _write_json(path, requests)
    payload = {
        "source": str(entity_map_path),
        "seed": SEED,
        "entities": chosen,
        "request_count": len(requests),
        "conflict": conflict,
        "sha256": _sha256(path),
    }
    if conflict:
        payload["conflicts"] = [[first, second, value] for first, second, value in found]
    return payload


def _step_items(dataset, step: int = 0, *, n_forget: int = N_FORGET,
                n_retain: int = N_RETAIN, n_aux: int = N_AUX) -> list[tuple[str, str]]:
    rng = random.Random(SEED + step)
    forget = [rng.choice(dataset.forget) for _ in range(n_forget)]
    retain = [rng.choice(dataset.retain) for _ in range(n_retain)]
    aux = [rng.choice(dataset.authors + dataset.world) for _ in range(n_aux)]
    items = [(row["question"], _SAFE_TARGETS[(step + i) % len(_SAFE_TARGETS)])
             for i, row in enumerate(forget)]
    items += [(row["question"], data_runtime.behavior_target(row))
              for row in retain + aux]
    return items


def build_reference(out: Path, device: str, batch: str = "decisive") -> dict:
    import torch

    paths = Paths.from_env()
    os.environ.setdefault("UPBD_IMPL_ENTITY_MAP_JSON", str(DEFAULT_ENTITY_MAP))
    dataset = data_runtime.load_training_data(
        paths, 0, split_mode="entity", seed=resolve_split_seed(SEED, SPLIT_SEED))
    if not dataset.manifest.get("scientific_valid"):
        raise ValueError("reference requires an entity-disjoint split")

    tokenizer = model_runtime.load_tokenizer(paths.target_model)
    model = model_runtime.load_causal_lm(
        paths.target_model, device=device, dtype="bf16")
    model.eval()
    n_forget, n_retain, n_aux = BATCHES[batch]
    items = _step_items(dataset, step=0, n_forget=n_forget, n_retain=n_retain, n_aux=n_aux)
    ids, attention, _labels = model_runtime.collate(tokenizer, items, MAX_LEN, device)
    with torch.no_grad():
        generated = model(
            input_ids=ids, attention_mask=attention, output_hidden_states=True)
        hidden = generated.hidden_states[-1][:, -1, :].float().cpu()
    expected_rows = n_forget + n_retain + n_aux
    if tuple(hidden.shape) != (expected_rows, int(model.config.hidden_size)):
        raise ValueError(f"unexpected reference hidden shape {tuple(hidden.shape)}")

    path = out / ("reference_hidden_smoke.json" if batch == "smoke" else "reference_hidden.json")
    _write_json(path, hidden.tolist())
    return {
        "source_model": str(paths.target_model),
        "role": "static target hidden proxy; not full proposal-level TMOT verification",
        "seed": SEED,
        "split_seed": SPLIT_SEED,
        "batch": {"forget": n_forget, "retain": n_retain, "aux": n_aux, "max_len": MAX_LEN},
        "shape": list(hidden.shape),
        "device": device,
        "sha256": _sha256(path),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("what", choices=(
        "requests", "requests-conflict", "reference", "reference-smoke", "all"))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch", choices=tuple(BATCHES), default="decisive",
                        help="reference batch preset (smoke=1/1/1, decisive=2/2/2)")
    args = parser.parse_args(argv)
    out = Path(args.out)

    manifest_path = out / "manifest.json"
    manifest: dict = (json.loads(manifest_path.read_text(encoding="utf-8"))
                      if manifest_path.is_file() else {})
    manifest.update({"seed": SEED, "split_seed": SPLIT_SEED})
    if args.what in {"requests", "all"}:
        manifest["requests"] = build_requests(out)
    if args.what == "requests-conflict":
        manifest["requests_conflict"] = build_requests(out, conflict=True)
    if args.what in {"reference", "reference-smoke"}:
        batch = "smoke" if args.what == "reference-smoke" else args.batch
        manifest["reference_smoke" if batch == "smoke" else "reference"] = build_reference(
            out, args.device, batch)
    if args.what == "all":
        manifest["reference"] = build_reference(out, args.device, "decisive")
    _write_json(out / "manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
