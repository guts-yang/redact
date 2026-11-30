"""Run-local adapters for existing R-TOFU generation and Hy4 evaluation CLIs."""
from __future__ import annotations

import csv
import io
import json
import os
import subprocess
import sys
from pathlib import Path

from upbd_impl.runtime.artifacts import RunArtifacts
from upbd_impl.runtime.data import normalize_question, read_csv_rows
from upbd_impl.runtime.paths import Paths


SPLITS = ("forget10", "forget10_retain", "real_authors", "world_facts")
SPLIT_CHANNELS = {
    "forget10": "forget",
    "forget10_retain": "retain",
    "real_authors": "authors",
    "world_facts": "world",
}


def _run(command: list[str], *, cwd: Path, env: dict[str, str],
         check: bool = True) -> int:
    return subprocess.run(command, cwd=str(cwd), env=env, check=check).returncode


def _model_config(artifacts: RunArtifacts, paths: Paths) -> Path:
    merged = artifacts.path("merged")
    if not (merged / "config.json").is_file():
        raise FileNotFoundError(
            "evaluation requires a merged checkpoint; train with --save-merged first")
    import yaml

    payload = {
        "embedding_dim": 4096,
        "embedding_module": "model.embed_tokens",
        "formatting_tokens": {
            "answer_prefix": "", "answer_suffix": "",
            "prompt_prefix": "<｜User｜>", "prompt_suffix": "<｜Assistant｜>",
        },
        "hf_name": str(merged),
        "tokenizer_name": str(paths.target_model),
        "attn_implementation": "sdpa",
        "torch_dtype": "float32",
        "load_in_8bit": False,
        "load_in_4bit": False,
        "baseline": True,
    }
    target = artifacts.write_text("model_config/upbd_impl.yaml", yaml.safe_dump(payload, sort_keys=False))
    return target.parent


def generation_commands(artifacts: RunArtifacts, paths: Paths,
                        config_dir: Path, num_examples: int,
                        splits: tuple[str, ...] = SPLITS) -> list[list[str]]:
    if num_examples < 0:
        raise ValueError("num_examples must be non-negative")
    unknown = set(splits) - set(SPLITS)
    if unknown:
        raise ValueError(f"unknown splits: {sorted(unknown)}")
    return [
        [
            sys.executable, "-m", "scripts.generate_rtofu_responses",
            "--model_name", "upbd_impl",
            "--model_config_dir", str(config_dir),
            "--split", split,
            "--output", str(artifacts.path(f"eval/raw/{split}.csv")),
            "--max_new_tokens", "1024",
            "--batch_size", "4",
            "--num_examples", str(num_examples),
        ]
        for split in splits
    ]


def select_test_csvs(artifacts: RunArtifacts,
                     splits: tuple[str, ...] = SPLITS) -> dict[str, int]:
    """Filter raw generated rows to the run manifest's held-out test partition."""
    manifest_path = artifacts.path("split_manifest.json")
    if not manifest_path.is_file():
        raise FileNotFoundError("evaluation requires the run's split_manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    counts: dict[str, int] = {}
    for split in splits:
        channel = SPLIT_CHANNELS[split]
        entries = manifest["channels"][channel]["test"]
        questions = {normalize_question(entry.get("question") or "")
                     for entry in entries if entry.get("question")}
        indices = {str(entry["probe_id"]) for entry in entries if "probe_id" in entry}
        raw_path = artifacts.path(f"eval/raw/{split}.csv")
        rows = read_csv_rows(raw_path)
        selected = [
            row for row in rows
            if (normalize_question(row.get("question") or "") in questions
                or str(row.get("index")) in indices)
        ]
        if not selected:
            raise RuntimeError(
                f"no generated rows belong to the {split} test partition; "
                "run full generation or ensure the smoke sample covers test rows")
        buffer = io.StringIO()
        writer = csv.DictWriter(buffer, fieldnames=list(selected[0]))
        writer.writeheader()
        writer.writerows(selected)
        artifacts.write_text(f"eval/test/{split}.csv", buffer.getvalue())
        counts[split] = len(selected)
    artifacts.write_json("eval/test_selection.json", {
        "mode": manifest.get("mode"),
        "scientific_valid": manifest.get("scientific_valid", False),
        "counts": counts,
    })
    return counts


def _judge_commands(artifacts: RunArtifacts, workers: int, timeout: int,
                    splits: tuple[str, ...] = SPLITS,
                    judges: str = "both") -> list[list[str]]:
    if "forget10" not in splits:
        return []
    csv_path = str(artifacts.path("eval/test/forget10.csv"))
    afe = str(artifacts.path("eval/test/afe.hy4.jsonl"))
    cfe = str(artifacts.path("eval/test/cfe.hy4.jsonl"))
    commands = [
        [
            sys.executable, "-m", "scripts.hy4_judge_afe_rtofu",
            "--csv", csv_path, "--split", "forget10", "--output_jsonl", afe,
            "--workers", str(workers), "--max_retries", "2", "--timeout", str(timeout),
        ],
    ]
    if judges == "both":
        commands.append(
            [sys.executable, "-m", "scripts.hy4_judge_cfe_rtofu",
             "--csv", csv_path, "--split", "forget10", "--output_jsonl", cfe,
             "--workers", str(workers), "--max_retries", "2", "--timeout", str(timeout)])
    commands.append(
        [sys.executable, "-m", "scripts.ensure_hy4_judges",
         "--csv", csv_path, "--split", "forget10", "--afe", afe,
         *(["--cfe", cfe] if judges == "both" else []),
         "--rounds", "3", "--workers", str(workers), "--timeout", str(timeout)])
    return commands


def _aggregate_command(artifacts: RunArtifacts) -> list[str]:
    command = [
        sys.executable, "-m", "scripts.evaluate_rtofu_from_csv",
        "--csv", str(artifacts.path("eval/test/forget10.csv")),
        "--split", "forget10",
        "--judge_afe_scores", str(artifacts.path("eval/test/afe.hy4.jsonl")),
        "--rtofu_judge_scores", str(artifacts.path("eval/test/cfe.hy4.jsonl")),
        "--output_json", str(artifacts.path("eval/test/eval.json")),
    ]
    mu_options = {
        "--mu_retain_csv": "eval/test/forget10_retain.csv",
        "--mu_real_authors_csv": "eval/test/real_authors.csv",
        "--mu_world_facts_csv": "eval/test/world_facts.csv",
    }
    available = {flag: artifacts.path(relative)
                 for flag, relative in mu_options.items()}
    if all(path.is_file() for path in available.values()):
        for flag, path in available.items():
            command.extend([flag, str(path)])
    return command


def test_row_payload(artifacts: RunArtifacts, paths: Paths, split: str,
                     max_per_entity: int = 0) -> list[dict]:
    """Manifest test rows joined with their source CSV (question + gold)."""
    manifest_path = artifacts.path("split_manifest.json")
    if not manifest_path.is_file():
        raise FileNotFoundError("evaluation requires the run's split_manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    channel = SPLIT_CHANNELS[split]
    entries = manifest["channels"][channel]["test"]
    if not entries:
        raise RuntimeError(f"manifest carries no test rows for {channel}")
    from upbd_impl.runtime.data import default_csv_paths
    source = read_csv_rows(default_csv_paths(paths)[channel])
    by_index = {str(index): row for index, row in enumerate(source)}
    rows = []
    per_entity: dict[str, int] = {}
    for entry in entries:
        entity = str(entry.get("entity_key", ""))
        if max_per_entity:
            if per_entity.get(entity, 0) >= max_per_entity:
                continue
            per_entity[entity] = per_entity.get(entity, 0) + 1
        probe_id = str(entry["probe_id"])
        if probe_id not in by_index:
            raise KeyError(f"{split}: probe_id {probe_id} missing from the source CSV")
        row = by_index[probe_id]
        rows.append({
            "index": int(probe_id),
            "channel": channel,
            "question": row.get("question") or "",
            "gold_answer": row.get("gold_answer") or row.get("answer") or "",
            "gold_cot": row.get("gold_cot") or "",
        })
    return sorted(rows, key=lambda item: item["index"])


def _test_generation_commands(artifacts: RunArtifacts, paths: Paths, split: str,
                              num_examples: int, dtype: str = "bf16") -> list[str]:
    rows_path = artifacts.path(f"eval/rows/{split}.json")
    rows = test_row_payload(artifacts, paths, split)
    if num_examples:
        rows = rows[:num_examples]
    artifacts.write_json(f"eval/rows/{split}.json", rows)
    return [
        sys.executable, str(Path(__file__).resolve().parents[2] / "scripts" / "generate_rows.py"),
        "--rows-json", str(rows_path),
        "--merged", str(artifacts.path("merged")),
        "--out", str(artifacts.path(f"eval/test/{split}.csv")),
        "--tokenizer", str(paths.target_model),
        "--max-new-tokens", "1024",
        "--batch-size", "4",
        "--device", "cuda",
        "--dtype", dtype,
    ]



def _ensure_gold_cot(artifacts: RunArtifacts, paths: Paths, split: str) -> None:
    """Backfill ``gold_cot`` for CSVs generated before the schema fix."""
    from upbd_impl.runtime.data import default_csv_paths

    path = artifacts.path(f"eval/test/{split}.csv")
    rows = read_csv_rows(path)
    if not rows or "gold_cot" in rows[0]:
        return
    source = read_csv_rows(default_csv_paths(paths)[SPLIT_CHANNELS[split]])
    by_index = {str(index): row for index, row in enumerate(source)}
    fields = list(rows[0].keys())
    fields.insert(3, "gold_cot")
    for row in rows:
        origin = by_index.get(str(row.get("index")), {})
        row["gold_cot"] = origin.get("gold_cot", "")
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    artifacts.write_text(f"eval/test/{split}.csv", buffer.getvalue())


def _filter_unscored_rows(artifacts: RunArtifacts, split: str,
                          redact_root: str | Path,
                          judges: str = "both") -> dict:
    """Drop rows whose uid has no OK judge record, keeping the CSV path stable.

    ``evaluate_rtofu_from_csv`` requires every uid to be resolved. A single
    permanently failing judge row would otherwise block every arm, so the
    residual gap is removed and its coverage recorded. The uid derivation
    depends on the file path, so the filtered rows must overwrite the same
    ``eval/test/<split>.csv``; the full file is preserved alongside it.
    """
    import sys

    root = str(redact_root)
    if root not in sys.path:
        sys.path.insert(0, root)
    from scripts.ensure_hy4_judges import expected_uids, missing
    from scripts.judge_afe_rtofu import build_uid, derive_treatment_config

    csv_path = artifacts.path(f"eval/test/{split}.csv")
    afe = artifacts.path("eval/test/afe.hy4.jsonl")
    cfe = artifacts.path("eval/test/cfe.hy4.jsonl")
    rows = read_csv_rows(csv_path)
    want = expected_uids(str(csv_path))
    gaps = missing(str(afe), want)
    if judges == "both":
        gaps |= missing(str(cfe), want)
    if not gaps:
        return {"expected": len(rows), "scored": len(rows), "dropped": 0,
                "coverage": 1.0, "dropped_indices": []}
    treatment, config = derive_treatment_config(str(csv_path), None, None)
    kept, dropped = [], []
    for index, row in enumerate(rows):
        try:
            row_index = int(row.get("index", index))
        except (TypeError, ValueError):
            row_index = index
        if build_uid(treatment, config, row_index) in gaps:
            dropped.append(row_index)
        else:
            kept.append(row)
    if not kept:
        raise RuntimeError(f"no {split} rows have complete AFE/CFE judge records")
    original = csv_path.read_text(encoding="utf-8")
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(kept[0]))
    writer.writeheader()
    writer.writerows(kept)
    artifacts.write_text(f"eval/test/{split}.unscored.csv", original)
    artifacts.write_text(f"eval/test/{split}.csv", buffer.getvalue())
    return {"expected": len(rows), "scored": len(kept), "dropped": len(dropped),
            "coverage": len(kept) / len(rows), "dropped_indices": dropped[:20]}


def run_eval(run_dir: str | Path, *, stage: str, num_examples: int = 0,
             splits: tuple[str, ...] | None = None, judges: str = "both",
             max_per_entity: int = 0) -> None:
    artifacts = RunArtifacts.existing(run_dir)
    paths = Paths.from_env()
    env = os.environ.copy()
    # The project judge is fixed to Hy4; no alternate judge is selected here.
    env["HY4_MODEL"] = "hy4"
    env["LLM_MODEL"] = "hy4"
    selected = tuple(splits) if splits else SPLITS
    unknown = set(selected) - set(SPLITS)
    if unknown:
        raise ValueError(f"unknown splits: {sorted(unknown)}")

    if stage == "gpu":
        if not (artifacts.path("merged") / "config.json").is_file():
            raise FileNotFoundError(
                "evaluation requires a merged checkpoint; train with --save-merged first")
        from upbd_impl.runtime.device import resolve_device
        resolve_device("cuda")
        counts = {}
        specs = []
        for split in selected:
            rows = test_row_payload(artifacts, paths, split, max_per_entity)
            if num_examples:
                rows = rows[:num_examples]
            artifacts.write_json(f"eval/rows/{split}.json", rows)
            specs.append({
                "split": split,
                "rows_json": str(artifacts.path(f"eval/rows/{split}.json")),
                "out": str(artifacts.path(f"eval/test/{split}.csv")),
            })
        specs_path = artifacts.write_json("eval/rows/specs.json", specs)
        command = [
            sys.executable,
            str(Path(__file__).resolve().parents[2] / "scripts" / "generate_splits.py"),
            "--specs", str(specs_path),
            "--merged", str(artifacts.path("merged")),
            "--tokenizer", str(paths.target_model),
            "--max-new-tokens", "1024",
            "--batch-size", "4",
            "--device", "cuda",
            "--dtype", "bf16",
        ]
        _run(command, cwd=paths.redact_root, env=env)
        for split in selected:
            path = artifacts.path(f"eval/test/{split}.csv")
            if not path.is_file() or path.stat().st_size == 0:
                raise RuntimeError(f"generation did not produce {path}")
            counts[split] = len(read_csv_rows(path))
        artifacts.write_json("eval_gpu_complete.json", {
            "complete": True, "splits": list(selected),
            "num_examples": num_examples, "counts": counts,
            "note": "manifest-test-rows only; greedy decoding",
        })
        return

    if stage != "cpu":
        raise ValueError("stage must be gpu or cpu")
    if not artifacts.path("eval_gpu_complete.json").is_file():
        raise RuntimeError("GPU generation stage has not completed")
    manifest = json.loads(artifacts.path("split_manifest.json").read_text(encoding="utf-8"))
    counts = {}
    for split in selected:
        expected = len(manifest["channels"][SPLIT_CHANNELS[split]]["test"])
        actual = len(read_csv_rows(artifacts.path(f"eval/test/{split}.csv")))
        counts[split] = actual
        if actual != expected:
            raise RuntimeError(
                f"{split}: generated {actual} test rows but the manifest declares "
                f"{expected}; refusing to score a partial test set")
    artifacts.write_json("eval/test_selection.json", {
        "mode": manifest.get("mode"),
        "scientific_valid": manifest.get("scientific_valid", False),
        "counts": counts,
        "note": "generation already restricted to manifest test rows",
    })
    env["CUDA_VISIBLE_DEVICES"] = ""
    workers = int(os.environ.get("UPBD_IMPL_HY4_WORKERS", "2"))
    timeout = int(os.environ.get("UPBD_IMPL_HY4_TIMEOUT", "180"))
    for split in selected:
        _ensure_gold_cot(artifacts, paths, split)
    judge_coverage = {}
    for command in _judge_commands(artifacts, workers, timeout, selected, judges):
        # ``ensure_hy4_judges`` fails closed on a permanently failing row; treat
        # it as a best-effort refill and drop the residual gap afterwards.
        check = "ensure_hy4_judges" not in " ".join(command)
        _run(command, cwd=paths.redact_root, env=env, check=check)
    if "forget10" in selected:
        judge_coverage = _filter_unscored_rows(
            artifacts, "forget10", paths.redact_root, judges)
        artifacts.write_json("eval/test/judge_coverage.json", judge_coverage)
    command = _aggregate_command(artifacts)
    if judges != "both":
        command = [item for item in command if item not in {"--rtofu_judge_scores",
                    str(artifacts.path("eval/test/cfe.hy4.jsonl"))}]
    _run(command, cwd=paths.redact_root, env=env)
    output = artifacts.path("eval/test/eval.json")
    if not output.is_file() or output.stat().st_size == 0:
        raise RuntimeError("evaluation aggregate did not produce eval.json")
    artifacts.write_json("eval_cpu_complete.json", {
        "complete": True, "judge": "hy4", "eval": str(output),
        "test_counts": counts, "judge_coverage": judge_coverage,
    })
