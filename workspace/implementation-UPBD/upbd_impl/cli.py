"""CLI for isolated UPBD proposal implementations."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from upbd_impl.registry import get_spec, list_methods


def _train_parser(subparsers) -> None:
    # ``allow_abbrev=False``: argparse would otherwise resolve ``--lr`` to
    # ``--lr-backoff`` and silently drop the learning-rate override.
    parser = subparsers.add_parser("train", allow_abbrev=False)
    parser.add_argument("--method", required=True)
    parser.add_argument("--run-id", default="")
    parser.add_argument("--preset", choices=("smoke", "decisive"), default="smoke")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--seed", type=int, default=1001)
    parser.add_argument("--split-seed", type=int)
    parser.add_argument("--max-len", type=int)
    parser.add_argument("--n-forget", type=int)
    parser.add_argument("--n-retain", type=int)
    parser.add_argument("--n-aux", type=int)
    parser.add_argument("--split-mode", choices=("entity", "question", "holdout"))
    parser.add_argument("--save-merged", action="store_true")
    parser.add_argument("--start-checkpoint", default="")
    parser.add_argument("--boundary", default="")
    parser.add_argument("--calib-every", type=int)
    parser.add_argument("--calib-probes", type=int)
    parser.add_argument("--calib-mode", choices=("hy4", "mock"))
    parser.add_argument("--calib-judge", choices=("both", "afe"))
    parser.add_argument("--calib-workers", type=int)
    parser.add_argument("--calib-timeout", type=float)
    parser.add_argument("--calib-max-new-tokens", type=int)
    parser.add_argument("--lr-backoff", type=float)
    parser.add_argument("--ablate", default="")
    parser.add_argument("--no-forget", action="store_true",
                        help="retain-only control (forget channel disabled)")
    parser.add_argument("--probe-families", default="")


def _preset(args) -> dict:
    import yaml

    path = Path(__file__).resolve().parents[1] / "configs" / "presets.yaml"
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    config = dict(payload[args.preset])
    override = (payload.get("method_overrides", {})
                .get(args.method, {}).get(args.preset, {}))
    config.update(override)
    return config


def _script_main(script_name: str, argv: list[str]) -> int:
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "scripts" / script_name
    if not path.is_file():
        raise FileNotFoundError(path)
    spec = importlib.util.spec_from_file_location(f"upbd_scripts_{path.stem}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return int(module.main(list(argv)))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="upbd_impl", allow_abbrev=False)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", allow_abbrev=False)
    _train_parser(sub)
    evaluate = sub.add_parser("eval", allow_abbrev=False)
    evaluate.add_argument("--run-dir", required=True)
    evaluate.add_argument("--stage", choices=("gpu", "cpu"), required=True)
    evaluate.add_argument("--num-examples", type=int, default=0)
    evaluate.add_argument("--splits", default="",
                          help="comma-separated subset of the four R-TOFU splits")
    evaluate.add_argument("--judges", choices=("both", "afe"), default="both")
    evaluate.add_argument("--max-per-entity", type=int, default=0)
    for name in ("boundary", "experiments"):
        delegated = sub.add_parser(name, allow_abbrev=False)
        delegated.add_argument("rest", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)

    if args.command == "list":
        for spec in list_methods():
            print(f"{spec.slug}\t{spec.idea_dir}\t{spec.summary}")
        return 0

    if args.command == "boundary":
        return _script_main("build_boundary.py", args.rest)
    if args.command == "experiments":
        return _script_main("run_experiments.py", args.rest)

    if args.command == "train":
        spec = get_spec(args.method)
        preset = _preset(args)
        run_id = args.run_id or f"{spec.slug}_{args.preset}_s{args.seed}"
        config = dict(preset)
        config.update({
            "method": spec.slug,
            "run_id": run_id,
            "device": args.device,
            "preset": args.preset,
            "seed": args.seed,
            "save_merged": args.save_merged,
        })
        if args.steps is not None:
            config["steps"] = args.steps
        if args.lr is not None:
            config["lr"] = args.lr
        if args.max_len is not None:
            config["max_len"] = args.max_len
        if args.split_seed is not None:
            config["split_seed"] = args.split_seed
        if args.n_forget is not None:
            config["n_forget"] = args.n_forget
        if args.n_retain is not None:
            config["n_retain"] = args.n_retain
        if args.n_aux is not None:
            config["n_aux"] = args.n_aux
        if args.split_mode is not None:
            config["split_mode"] = args.split_mode
        if args.start_checkpoint:
            config["start_checkpoint"] = args.start_checkpoint
        if args.boundary:
            config["boundary_path"] = args.boundary
        if args.calib_every is not None:
            config["calib_every"] = args.calib_every
        if args.calib_probes is not None:
            config["calib_probes"] = args.calib_probes
        if args.calib_mode is not None:
            config["calib_mode"] = args.calib_mode
        if args.calib_judge is not None:
            config["calib_judge"] = args.calib_judge
        if args.calib_workers is not None:
            config["calib_workers"] = args.calib_workers
        if args.calib_timeout is not None:
            config["calib_timeout"] = args.calib_timeout
        if args.calib_max_new_tokens is not None:
            config["calib_max_new_tokens"] = args.calib_max_new_tokens
        if args.lr_backoff is not None:
            config["lr_backoff"] = args.lr_backoff
        if args.ablate:
            config["ablate"] = args.ablate
        if args.no_forget:
            config["forget_channel"] = False
        if args.probe_families:
            config["probe_families"] = tuple(
                item.strip() for item in args.probe_families.split(",") if item.strip())
        if args.dry_run:
            print(json.dumps({
                "dry_run": True,
                "config": config,
                "results": os.environ.get("UPBD_IMPL_RESULTS", "<default:upbd_impl>"),
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>"),
                "launched": False,
            }, ensure_ascii=False, indent=2))
            return 0
        from upbd_impl.runtime.trainer import TrainConfig, run_train
        run_train(TrainConfig(**config))
        return 0

    if args.command == "eval":
        from upbd_impl.runtime.rtofu_eval import run_eval
        splits = tuple(item.strip() for item in args.splits.split(",") if item.strip())
        run_eval(args.run_dir, stage=args.stage, num_examples=args.num_examples,
                 splits=splits or None, judges=args.judges,
                 max_per_entity=args.max_per_entity)
        return 0

    parser.error(f"unsupported command {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
