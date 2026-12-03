"""Filesystem paths for the 1129 CLOSURE runs (UNL1129_* env overrides)."""
from __future__ import annotations

import os
from pathlib import Path


def env(name: str, default: str) -> str:
    return os.environ.get("UNL1129_" + name, default)


PKG_ROOT = Path(__file__).resolve().parents[1]
REDACT_ROOT = Path(env("REDACT_ROOT", "/usr/local/workspace/tracks/lrm-unlearning/redact"))
ASU_ROOT = Path(env("ASU_ROOT", "/jizhicfs/chenyliao"))

DATA = Path(env("DATA", str(ASU_ROOT / "data" / "rtofu")))
MODELS = Path(env("MODELS", str(ASU_ROOT / "models")))
RESULTS = Path(env("RESULTS", str(PKG_ROOT / "results" / "unl1129")))

TARGET_MODEL = Path(env("TARGET_MODEL", str(MODELS / "sangyon" / "LRM-target")))
FORGET_FILE = Path(env("FORGET_FILE", str(DATA / "forget10.json")))
RETAIN_FILE = Path(env("RETAIN_FILE", str(DATA / "retain10.json")))
DAG_FILE = Path(env("DAG_FILE", str(PKG_ROOT / "results" / "closure_dag" / "forget10.jsonl")))
DAG_LARGE_TRAIN = Path(env("DAG_LARGE_TRAIN",
                           str(PKG_ROOT / "results" / "closure_dag" / "forget10_large_train.jsonl")))
DAG_LARGE_T4 = Path(env("DAG_LARGE_T4",
                        str(PKG_ROOT / "results" / "closure_dag" / "forget10_large_t4.jsonl")))
RETAIN50 = Path(env("RETAIN50", str(DATA / "retain50.json")))
WORLD_FACTS = Path(env("WORLD_FACTS", str(DATA / "world_facts_perturbed.json")))
REAL_AUTHORS = Path(env("REAL_AUTHORS", str(DATA / "real_authors_perturbed.json")))
CLAIMS_FILE = Path(env("CLAIMS_FILE", str(REDACT_ROOT / "knowledge_banks/forget10/claims.json")))
AUTHORS_FILE = Path(env("AUTHORS_FILE", str(REDACT_ROOT / "config/authors/forget10.json")))

SEED = int(env("SEED", "1001"))
TASK_ID = env("TASK_ID", "1")


def ensure_dirs() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
