# LRM method status — 2026-12-01

Scope: LRM unlearning track only (`R-TOFU`, `redact`; `awesome-lrm-unlearning`
is reference-only). No model, split, metric or result from the LLM track is used.

## Eliminated — do not advance

| Method | Evidence | Reason |
|---|---|---|
| LCES — Leak-Calibrated Entity Suppression (5-epoch full) | `docs/LCES_FULL_RESULTS.md`; `run-20261125-full/results/m3_lces_full_eval.json` | Negative result: exact leakage 98.75% -> 22.50%, but MU 0.4170 < R2MU 0.5269; dominated by R2MU on AFE and MU. `claim_verdict: no`. More epochs improve forgetting but worsen utility. |
| B-LCES — dual-boundary alias-lattice margin | `idea-stage/IDEA_REPORT.md` §5.3/§6; `run-20261125/` | Reviewers reduced it to a narrow falsification study; no positive pilot; superseded by the LCES full negative result. |
| Consistency-aware entity editing (reproduction) | `idea-stage/IDEA_REPORT.md` §7 | Reproduction only, no new contribution. |
| REDaCT inference-time detector | `idea-stage/IDEA_REPORT.md` §7 | Other people's method; reference arm only. |
| Two-stage suppress-then-restore CoT | `idea-stage/IDEA_REPORT.md` §7 | Weak mechanism, high cost, overlapping with B-LCES. |
| Margin-only tuning (20 -> 25) | `idea-stage/IDEA_REPORT.md` §7 | Parameter tuning without identification design. |

These are negative / archival findings. Do not rewrite them as positive evidence
and do not spend further compute on them without a new mechanism, protocol or
resource change.

## Diagnostic — TCR (tri-layer contract repair)

**Idea**: `workspace/idea-stage-UPBD/IDEA_01_TCR/proposal.md`.
**Implementation**: `workspace/implementation-UPBD/`.
**Results**: `/jizhicfs/chenyliao/lrm-unlearning/results/upbd_impl/`
(entity split: forget 80 / retain 80 / authors 20 / world 23; one seed unless noted;
`claim_level: non-claim`, Hy4 judge, merged checkpoints only).

TCR inherits an unlearned checkpoint (R2MU) and learns a LoRA behaviour repair under three
declared contracts: behaviour (non-disclosure margin + calibration risk budget ε),
representation (energy off the sensitive subspace), parameter (per-module relative update
energy). Precursor design: `docs/UPBD_DESIGN.md`.

| Arm | AFE_judge | CFE_judge | MU | State |
|---|---:|---:|---:|---|
| `tcr_full` (s1001 / s2002 / s3003) | 1.000 | 1.000 | 0.6411 / 0.6175 / 0.6424 | measured |
| `tcr_c1_retain_only` (C1) | 0.9367 | 0.9852 | 0.5817 | measured |
| `tcr_c2_target_start` (C2) | 0.8750 | 0.8502 | 0.2201 | measured |
| `upbd_base` — no contracts; reference only, **not in the gate** | 1.000 | 0.9981 | **0.6623** | measured |
| `tcr_ablate_behavior` | 1.000 | — | — | AFE only |
| `tcr_ablate_representation` | 1.000 | — | — | AFE only |
| `tcr_ablate_all` | 1.000 | — | — | AFE only |
| `tcr_ablate_parameter` | — | — | — | training killed at step 2/200 |
| `tcr_random_basis` | — | — | — | training killed at step 149/200 |
| `tcr_transfer_r2mu_to_ga3` / `ga3_to_r2mu` | — | — | — | never launched |

Gates (`.../experiments/gates.json`): T0 PASS (rank 2; subspace cosine 0.959 / 0.928,
weight Spearman 1.0, surrogate-ε drift 0.229), T1 PASS (MU 0.634 vs C1 0.582),
T2 FAIL, T3 **unrun** (no data, not a negative result), T4 FAIL
(`alias` 0.15 > ε 0.05 + tolerance 0.02).

Reading:

- **No layer is identified on the declared probes.** Every arm carries the same NLL term, so
  AFE saturates at 1.000 — including `ablate_all`. The one unsaturated family (`alias`,
  20 probes per arm) gives full 0.15 / behaviour-ablated 0.05 / representation-ablated 0.10 /
  all-ablated 0.20: 1–4 leaks out of 20, no ordering, and no separation from the contract-free
  reference (0.20). T2 needs representation-ablated ≥ 1.5 × full = 0.225; measured 0.10.
- **The forgetting is inherited, not produced.** `certificate.baseline` records the R2MU start
  point at disclosure 0.0 / collapse 1.0 / utility 0.19 on 12 calibration probes; the repair
  only recovers utility.
- **The contract-free repair is equal or better.** `upbd_base` reaches the same AFE with
  MU 0.662 vs 0.634. It stays out of the gate by the agreed reading rule, but T1's PASS is
  only against C1/C2 and must not be read as independent value from the three contracts.

Unsupported / unmeasured: parameter layer, random-basis control (sensitive vs random subspace),
and all cross-upstream transfer. These are unrun, not refuted.

Blockers to continue: `tcr_ablate_parameter` / `tcr_random_basis` need a retrain (the current
Python env is missing `peft` and `accelerate`; only `accelerate` was restored on 2026-12-01),
and `gate_t2`'s parameter criterion needs the update energy measured independently of the
constraint before that arm can move the verdict.

## Active candidate — prepare to continue replication

**UPBD — Utility-Preserving Boundary Distillation** (`run-20261126-upbd`)

- Hypothesis: freezing R2MU's forget10 boundary and distilling target
  retain/aux behavior raises utility without reopening exact leakage.
- Implementation design (how forgetting is realised): `docs/UPBD_DESIGN.md`.
- Status: **held-out pilot complete (partial)**; 20 rows per split, seeds 1001
  and 2002, one task_id, one model. See `docs/UPBD_PILOT.md` and
  `run-20261126-upbd/refine-logs/EXPERIMENT_TRACKER.md`.
- Pilot signal: LEAK 0.000 both; MU 0.8418 / 0.8141 vs R2MU 0.5868; retain
  ROUGE-L 0.9108 / 0.9434 vs R2MU 0.4079; collapse 0.000.
- Not yet supported: full 400/400/217 split, multi-seed significance on the
  full split, cross-family acceptance. Hy4 is a project reviewer override and
  remains provisional; no cross-family verdict has acquitted the claim.
- Caveat: 95% refusal on the forget channel is a behavioral exit policy, not
  proof of knowledge erasure. Full split must settle unlearning vs safe refusal.

### Next actions (preparation, not executed here)

1. `run-20261126-upbd/refine-logs/EXPERIMENT_TRACKER.md` U6: run full
   400/400/217 with seeds 1001 and 2002 under the frozen protocol.
2. Re-run `/experiment-audit` and `/result-to-claim` on the full-split result.
3. Obtain a genuine cross-family reviewer verdict; until then keep the track
   `BLOCKED` and the claim `partial`.

## Backup candidates (not active)

- CCPD — Channel-Conditioned Pareto Distillation (`run-20261126-upbd/idea-stage/IDEA_CANDIDATES.md`).
- Causal concept-direction ablation — higher risk, future work.

## Gate status

Track gate remains `BLOCKED`; `dry_run = FAILED`. This document records method
status only. It is not an accepted claim, not an experiment result, and not a
reviewer verdict. No credential value is stored here.
