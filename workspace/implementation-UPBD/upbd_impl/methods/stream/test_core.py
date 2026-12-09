"""CPU invariants for STREAM dual state and infeasibility."""
import unittest

import torch

from upbd_impl.contracts import (
    Candidate, DecisionKind, EvidenceBatch, PrepareContext, RequestSpec, StepContext,
)
from upbd_impl.methods.stream.core import (
    STREAM, StreamConfig, cumulative_violation, direct_request_conflict, dual_update,
    proxy_regret,
)


class STREAMTest(unittest.TestCase):
    def test_dual_update_is_nonnegative(self):
        current = torch.tensor([0.0, 1.0])
        risk = torch.tensor([0.0, 0.2])
        budget = torch.tensor([0.05, 0.05])
        updated = dual_update(current, risk, budget, rate=0.1)
        self.assertTrue((updated >= 0).all())
        self.assertGreater(updated[1].item(), current[1].item())

    def test_metrics(self):
        self.assertAlmostEqual(cumulative_violation([0.1, 0.0], [0.05, 0.05]), 0.05)
        self.assertAlmostEqual(proxy_regret([1.0, 2.0], [0.5, 1.0]), 1.5)

    def test_conflict_is_infeasible(self):
        request = RequestSpec("r1", forget=("x",), protect=("x",))
        self.assertTrue(direct_request_conflict([request]))
        method = STREAM()
        state = method.prepare(PrepareContext(requests=(request,)))
        evidence = EvidenceBatch(0.0, 1.0, 0.0, 1.0, n=1)
        decision = method.accept(Candidate("test", 0, 1001), evidence, state)
        self.assertEqual(decision.kind, DecisionKind.INFEASIBLE)

    def test_feasible_request_updates_dual(self):
        request = RequestSpec("r1", forget=("x",), protect=("y",), risk_budget=0.05)
        method = STREAM()
        state = method.prepare(PrepareContext(requests=(request,)))
        state.values["last_proxy_loss"] = 0.3
        state.values["last_comparator_loss"] = 0.2
        evidence = EvidenceBatch(0.1, 1.0, 0.0, 1.0, n=1)
        decision = method.accept(Candidate("test", 0, 1001), evidence, state)
        self.assertEqual(decision.kind, DecisionKind.ROLLBACK)
        self.assertGreater(state.values["dual"][0].item(), 0.0)


    def test_comparator_is_diagnostic_only_and_recomputable(self):
        method = STREAM(StreamConfig(dual_rate=0.1, lambda_margin=0.2))
        request = RequestSpec("r1", forget=("x",), protect=("y",), risk_budget=0.05)
        state = method.prepare(PrepareContext(requests=(request,)))
        state.values["dual"] = torch.tensor([0.5])
        logits = torch.zeros(1, 1, 4)
        logits[0, 0, 0] = 2.0
        ctx = StepContext(
            logits=logits,
            nll=torch.tensor(0.4, requires_grad=True),
            forget_rows=[{"question": "q"}],
            entity_ids=torch.tensor([0]),
        )
        output = method.compute_loss(ctx, state)
        margin_loss = float(output.diagnostics["stream_margin_loss"])
        self.assertAlmostEqual(float(output.loss), 0.4 + (0.2 + 0.5) * margin_loss, places=6)
        self.assertAlmostEqual(state.values["last_comparator_loss"],
                               0.4 + 0.2 * margin_loss, places=6)
        output.loss.backward()
        self.assertIsNotNone(ctx.nll.grad)
        decision = method.accept(
            Candidate("test", 0, 1001), EvidenceBatch(0.01, 1.0, 0.0, 1.0, n=1), state)
        self.assertEqual(decision.kind, DecisionKind.ACCEPT)
        diagnostics = method.finalize(state)
        self.assertEqual(diagnostics.values["proxy_regret_status"], "computed")
        self.assertAlmostEqual(
            diagnostics.values["proxy_regret"],
            sum(state.values["proxy_losses"]) - sum(state.values["comparator_losses"]),
            places=9)


if __name__ == "__main__":
    unittest.main()
