"""CLI argument plumbing: learning rate and ablation must never be silently dropped."""
import contextlib
import io
import json
import unittest

from upbd_impl.cli import main
from upbd_impl.runtime.trainer import apply_ablation


def _dry_run(*argv: str) -> dict:
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        code = main(["train", "--method", "rcbf", "--preset", "decisive",
                     "--dry-run", *argv])
    if code != 0:
        raise AssertionError(f"dry-run exited with {code}")
    return json.loads(buffer.getvalue())["config"]


class CliArgumentTest(unittest.TestCase):
    def test_lr_override_reaches_config(self):
        config = _dry_run("--lr", "5e-5")
        self.assertEqual(config["lr"], 5e-5)
        # The decisive preset does not set lr_backoff, so it must stay absent
        # instead of absorbing the learning-rate override.
        self.assertEqual(config.get("lr_backoff", 0.5), 0.5)

    def test_lr_is_not_swallowed_by_lr_backoff(self):
        config = _dry_run("--lr", "5e-5", "--lr-backoff", "0.25")
        self.assertEqual(config["lr"], 5e-5)
        self.assertEqual(config["lr_backoff"], 0.25)

    def test_abbreviations_are_rejected(self):
        for flag in ("--calib", "--split"):
            with self.assertRaises(SystemExit):
                _dry_run(flag, "25")

    def test_ablate_reaches_config(self):
        self.assertEqual(_dry_run("--ablate", "barrier")["ablate"], "barrier")


class _Spec:
    slug = "dummy"


class _Declaring:
    spec = _Spec()
    supported_ablations = ("", "barrier")

    def __init__(self):
        self.config = type("Cfg", (), {})()


class _Silent:
    spec = _Spec()

    def __init__(self):
        self.config = type("Cfg", (), {})()


class ApplyAblationTest(unittest.TestCase):
    def test_declared_ablation_is_applied(self):
        method = _Declaring()
        apply_ablation(method, "barrier")
        self.assertEqual(method.config.ablate, "barrier")

    def test_undeclared_ablation_raises(self):
        method = _Silent()
        with self.assertRaises(ValueError):
            apply_ablation(method, "barrier")
        self.assertFalse(hasattr(method.config, "ablate"))

    def test_empty_ablation_is_a_noop(self):
        method = _Silent()
        apply_ablation(method, "")
        self.assertFalse(hasattr(method.config, "ablate"))


if __name__ == "__main__":
    unittest.main()
