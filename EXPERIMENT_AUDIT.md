# Experiment Audit Report

**Date**: 2026-12-07
**Auditor**: `gpt-6-astra` (OpenAI family), fresh-context native reviewer; self-reported `Reviewer-Model: gpt-6-astra`
**Executor**: Tencent Hunyuan Hy (hunyuan family); caller-declared
**Project**: `lrm-unlearning/redact` — RCBF D2 post-hoc re-report
**Phase status**: `BLOCKED`
**Trace**: `.aris/traces/experiment-audit/2026-12-07_run01/`

## Overall Verdict: FAIL

## Integrity Status: fail

The reviewer found no fabricated RCBF arithmetic, but judged the evidence package FAIL because UPBD full results are described with the wrong evaluation protocol and because of normalization/scope reporting defects.

## Checks

### A. Ground Truth Provenance: WARN
Dataset-backed references verified for 3,252 answer-reference entries across eight principal runs; no instance of model-output-derived GT without proxy labeling. WARN for weak judge-record binding (UID derived from path, not response hash), missing vendored dataset path, and an adapted (not unchanged) upstream evaluation. Evidence: `scripts/evaluate_rtofu_from_csv.py:157-169`, `upbd_impl/runtime/rtofu_eval.py:169-202`, `redact/dataset/rtofu.py:188-209`.

### B. Score Normalization: FAIL
`redact/evaluator/token_entropy.py:11-23` divides entropy by `log2(len(tokens))`, where token count comes from the evaluated model's own generated text; only the normalized value is stored, not raw entropy and denominator. Upstream R-TOFU uses the same convention, so this is not a bespoke trick, but it meets the explicit FAIL rule. High AFE/CFE values are mostly refusal, not demonstrated useful unlearning (`rcbf_calib_fixed_s2002/eval/test/eval.json:2-12`).

### C. Result File Existence: FAIL
All listed files and scalar keys exist. The RCBF numbers reproduce exactly:
- s3003 control MU `0.6445805372213914 >= 0.6396` → threshold crossed.
- Paired diffs `0.052125155425668646 / 0.040753764643759904 / 0.05507385736131887` reproduce from per-run `eval.json`.
- Original vs post-hoc D2 decisions are both disclosed and not conflated; V0 and D1 reproduce.

**Material failure**: UPBD full eval CSVs contain **400/400/100/117** rows, not the documented `80/80/20/23` manifest-test rows. Both runs use `holdout=0`; every evaluated question also appears in training. These are training-prompt evaluations, not held-out evidence. Evidence: `upbd_full_s1001/eval/*.csv`, `upbd_full_s2002/eval/*.csv`, `adapter_run/train_summary.json:24-35`, `scripts/upbd/train_upbd.py:109-127`, `scripts/upbd/run_upbd_full.sh:2-6`. Executor independently confirmed the 400/400/100/117 counts.

The opening UPBD summary in `docs/METHOD_STATUS.md:16` still promotes `MU 0.84/0.81` with zero leak/collapse; pilot/full separation is therefore partial and internally inconsistent. Completion records are stale (`ledger.jsonl:8,29,33`; `status.tsv:4`), though a later queue log records eventual success.

### D. Dead Code Detection: WARN
Headline metrics are live and appear in result files. Several tested helpers (`_model_config`, `_test_generation_commands`, `generation_commands`, `select_test_csvs`) are outside the current production path. `aggregate_judges()` hard-codes `structure_valid_rate: 1.0` in `upbd_impl/runtime/calibration.py:194-205`, which appears in stress artifacts and must not be read as measured.

### E. Scope Assessment: WARN
Three training seeds for fixed-split RCBF, two for UPBD full, no repair-training holdout; four R-TOFU channels are not four independent benchmarks. Only the forget channel is entity-disjoint. Stress coverage is overstated: actual evaluated entities are 1/2/2 (decoding/alias/composition), 3 unique total, while artifacts report 4 (`eval_probes.py:61-62,96-101`). TCR parameter/random-basis/T3 transfer remain unrun, so "all three constraints ineffective" needs qualification.

### F. Evaluation Type Classification: PASS
Classifications are identifiable: CSV ROUGE/cosine/entailment, AFE and CFE are `real_gt`; token entropy is `self_supervised_proxy`; aggregate MU is mixed; calibration teacher-forced utility is `synthetic_proxy`; stress probes are `real_gt` with ambiguity limits; test harnesses are `simulation_only`; ASU NLL is `real_gt`. No human evaluation was evidenced.

## Action Items

1. Correct the UPBD full protocol description: 400/400/100/117 rows, `holdout=0`, all evaluated prompts present in training; remove the `80/80/20/23 manifest-test` label for these results.
2. Remove or explicitly historicize the stale UPBD summary that still promotes `MU 0.84/0.81` with zero leak/collapse.
3. Label entropy as normalized with an output-dependent denominator; do not interpret 0.95-0.99 as near-perfect retention.
4. Correct stress entity coverage counts and qualify unrun TCR layers.
5. Reconcile stale completion records; keep gate `BLOCKED / dry_run=FAILED`.
6. Do not rerun GPU experiments for the RCBF re-report; no new evidence is needed for the arithmetic that passed.

## 2026-12-08 修复进度（不改变本次审计裁决）

- Action Items 1/2/3/4 已在 `docs/METHOD_STATUS.md` 与 `workspace/implementation-UPBD/README.md` 更正：UPBD full 协议改为 400/400/100/117、`holdout=0`、training-prompt evaluation；pilot MU 0.8418 / 0.8141 与零泄漏/零崩塌历史化为 20 行 held-out + `deepseek-flash` + fp32/1024；token entropy 分母标注为生成 token 数；stress 实体覆盖改为 decoding 1 / alias 2 / composition 2（合计 3）；TCR parameter / random-basis / T3 transfer 标为 `unrun`。
- Action Item 5：stale `ledger.jsonl:8,29,33` / `status.tsv:4` 保留原样、不重写；后续 `workspace/logs/queue_lrm_after_gpu0/queue.log` 记录证明 s3003 工作最终 PASS。
- Action Item 6：未为 RCBF re-report 重跑 GPU。
- 本审计 `overall_verdict=FAIL`、`integrity_status=fail` 与闸门 `BLOCKED / dry_run=FAILED` 均不变；不据此升级任何 claim。

## Claim Impact

- `rcbf_d2_rereport`: supported numerically, `non-claim` retained; post-hoc deviation remains disclosed.
- `rcbf_d1`: supported, `non-claim` retained.
- `upbd_full`: **protocol description unsupported**; numbers themselves reproduce; `non-claim` retained.
- `asu_cf04`: negative preserved and separated; not upgraded.
- No claim upgrade is permitted on this audit result.
