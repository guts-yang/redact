"""CPU tests for the s1001 decisive inputs used by STREAM/CROWN/TMOT."""
from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from upbd_impl.contracts import RequestSpec
from upbd_impl.methods.crown.core import find_conflicts
from upbd_impl.methods.stream.core import direct_request_conflict
from upbd_impl.runtime.inputs import load_prepare_inputs, validate_decisive_inputs
from upbd_impl.runtime.paths import Paths

ASSETS = Path(
    "/jizhicfs/chenyliao/lrm-unlearning/results/upbd_impl/_assets/decisive_inputs_s1001")
REQUESTS = ASSETS / "requests.json"
MANIFEST = ASSETS / "manifest.json"
SHAPE = (6, 4096)


def _specs(payload: list[dict]) -> tuple[RequestSpec, ...]:
    return tuple(RequestSpec(
        request_id=str(item["request_id"]),
        forget=tuple(item.get("forget", ())),
        protect=tuple(item.get("protect", ())),
        aux=tuple(item.get("aux", ())),
        risk_budget=float(item.get("risk_budget", 0.05)),
        min_utility=float(item.get("min_utility", 0.0)),
    ) for item in payload)


class DecisiveInputsTest(unittest.TestCase):
    def test_requests_asset_is_feasible_and_matches_manifest(self):
        self.assertTrue(REQUESTS.is_file(), f"missing {REQUESTS}")
        self.assertTrue(MANIFEST.is_file(), f"missing {MANIFEST}")
        payload = json.loads(REQUESTS.read_text(encoding="utf-8"))
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        self.assertEqual(len(payload), 3)
        specs = _specs(payload)
        self.assertEqual(find_conflicts(specs), [])
        self.assertFalse(direct_request_conflict(specs))
        digest = hashlib.sha256(REQUESTS.read_bytes()).hexdigest()
        self.assertEqual(manifest["requests"]["sha256"], digest)

    def test_all_three_methods_pass_with_synthetic_reference(self):
        import torch

        payload = json.loads(REQUESTS.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reference = root / "reference.json"
            reference.write_text(json.dumps([[0.0] * SHAPE[1] for _ in range(SHAPE[0])]),
                                 encoding="utf-8")
            env = {
                "UPBD_IMPL_REQUESTS_JSON": str(REQUESTS),
                "UPBD_IMPL_REFERENCE_HIDDEN_JSON": str(reference),
            }
            with patch.dict("os.environ", env, clear=False):
                boundary, requests, extras = load_prepare_inputs(
                    Paths.from_env(), hidden_dim=SHAPE[1], device=torch.device("cpu"))
            self.assertEqual(len(requests), 3)
            self.assertEqual(tuple(extras["reference_hidden"].shape), SHAPE)
            for method in ("stream", "crown", "tmot"):
                validate_decisive_inputs(method, boundary, requests, extras)

    def test_bad_reference_shape_fails_closed(self):
        import torch

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reference = root / "bad_reference.json"
            reference.write_text(json.dumps([[0.0] * (SHAPE[1] - 1) for _ in range(SHAPE[0])]),
                                 encoding="utf-8")
            env = {
                "UPBD_IMPL_REQUESTS_JSON": str(REQUESTS),
                "UPBD_IMPL_REFERENCE_HIDDEN_JSON": str(reference),
            }
            with patch.dict("os.environ", env, clear=False):
                boundary, requests, extras = load_prepare_inputs(
                    Paths.from_env(), hidden_dim=SHAPE[1], device=torch.device("cpu"))
            with self.assertRaises(ValueError):
                validate_decisive_inputs("tmot", boundary, requests, extras)


    def test_smoke_and_decisive_reference_shapes_validate(self):
        import torch

        for rows in (3, 6):
            with self.subTest(rows=rows), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                reference = root / f"reference_{rows}.json"
                reference.write_text(
                    json.dumps([[0.0] * SHAPE[1] for _ in range(rows)]), encoding="utf-8")
                env = {
                    "UPBD_IMPL_REQUESTS_JSON": str(REQUESTS),
                    "UPBD_IMPL_REFERENCE_HIDDEN_JSON": str(reference),
                }
                with patch.dict("os.environ", env, clear=False):
                    boundary, requests, extras = load_prepare_inputs(
                        Paths.from_env(), hidden_dim=SHAPE[1], device=torch.device("cpu"))
                self.assertEqual(tuple(extras["reference_hidden"].shape), (rows, SHAPE[1]))
                validate_decisive_inputs("tmot", boundary, requests, extras)

    def test_allow_concession_env_overrides_stats(self):
        import torch

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stats = root / "stats.json"
            stats.write_text(json.dumps({"allow_concession": False}), encoding="utf-8")
            env = {
                "UPBD_IMPL_BOUNDARY_STATS_JSON": str(stats),
                "UPBD_IMPL_ALLOW_CONCESSION": "1",
            }
            with patch.dict("os.environ", env, clear=False):
                _boundary, _requests, extras = load_prepare_inputs(
                    Paths.from_env(), hidden_dim=SHAPE[1], device=torch.device("cpu"))
            self.assertTrue(extras["allow_concession"])

    def test_conflict_requests_asset_has_exactly_one_conflict(self):
        import sys

        scripts = Path(__file__).resolve().parents[1] / "scripts"
        if str(scripts) not in sys.path:
            sys.path.insert(0, str(scripts))
        import build_decisive_inputs as builder

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            entity_map = root / "entity_map.json"
            entity_map.write_text(
                json.dumps({f"q{i}": f"E{i}" for i in range(20)}), encoding="utf-8")
            out = root / "assets"
            with patch.dict("os.environ",
                            {"UPBD_IMPL_ENTITY_MAP_JSON": str(entity_map)}, clear=False):
                payload = builder.build_requests(out, conflict=True)
                builder.build_requests(out)
            conflict_path = out / "requests_conflict.json"
            specs = _specs(json.loads(conflict_path.read_text(encoding="utf-8")))
            self.assertEqual(len(find_conflicts(specs)), 1)
            self.assertEqual(payload["sha256"],
                             hashlib.sha256(conflict_path.read_bytes()).hexdigest())
            normal = _specs(json.loads((out / "requests.json").read_text(encoding="utf-8")))
            self.assertEqual(find_conflicts(normal), [])
            self.assertFalse(direct_request_conflict(normal))


if __name__ == "__main__":
    unittest.main()
