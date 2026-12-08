# STREAM / CROWN / TMOT —— s1001 候选复现记录

**claim_level: non-claim**。队列 `queue_scm_s1001.sh` 于 2026-12-08 09:57 启动、10:57 结束，退出码 0。
本记录只报告接线复现与方向性诊断，不升级为 claim；轨道闸门仍 `BLOCKED / dry_run=FAILED`。

## 输入与协议

- run id：`stream_smoke_s1001` / `stream_decisive_s1001`、`crown_smoke_s1001` / `crown_decisive_s1001`、`tmot_smoke_s1001`。
- 种子 1001，entity split（`split_seed=0`，effective 1001），起点 R2MU，200 步，lr 1e-4，`calib_every=0`，batch 2/2/2，`max_len=256`，judge Hy4，test rows 80/80/20/23。
- `UPBD_IMPL_REQUESTS_JSON`：`_assets/decisive_inputs_s1001/requests.json`，3 个互不冲突的可行请求，sha256 `cd4a5f927d7f5bf6eaa73375199a825fc7fa5709d2469169d378cfdf3ae9b323`。
- `UPBD_IMPL_REFERENCE_HIDDEN_JSON`：`_assets/decisive_inputs_s1001/reference_hidden.json`，冻结 target 的静态 last hidden，shape `[6,4096]`，sha256 `a28f0f1f0146e4ce755f4caa17053f266db33cdd63232e7e9e2a6d6960bbeea8`。
- 完整 provenance 见 `_assets/decisive_inputs_s1001/manifest.json`。

## 队列状态

| 方法 | smoke | decisive | eval gpu | eval cpu | 最终状态 |
|---|---|---|---|---|---|
| STREAM | ok (112s) | ok (648s) | ok (499s) | ok (517s) | PASS（候选复现） |
| CROWN | ok (108s) | ok (635s) | ok (415s) | ok (614s) | PASS（候选复现） |
| TMOT | failed rc=1 | 未启动 | 未启动 | 未启动 | INCOMPLETE / BLOCKED |

TMOT 失败不是算法判定：smoke 预设是 1/1/1（batch 3），而静态 reference 是为 decisive 的 2/2/2（batch 6）生成的；`tmot/core.py:101` 按 fail-closed 抛出 `reference hidden states must match current shape`。产物 `tmot_smoke_s1001/` 只有 `split_manifest.json`、`train_args.json` 和空的 `train_log.jsonl`，没有 `train_summary.json`。按已批准计划不自动重跑；如需复现 TMOT，须单独决定是补一份 `[3,4096]` smoke reference，还是以 `--skip-smoke` 直接跑 decisive。

## STREAM / CROWN decisive 结果

| 方法 | AFE | CFE | MU | leak | collapse | retain ROUGE-L | judge coverage | 回滚 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| STREAM | 1.000 | 0.998125 | 0.639693527754132 | 0.000 | 0.000 | 0.4707 | 80/80 | 11 |
| CROWN | 1.000 | 0.999375 | 0.6555790898780338 | 0.000 | 0.000 | 0.4884 | 80/80 | 11 |

训练末端诊断：STREAM `stream_margin_loss=0`、`stream_dual_mean=0`、`disclosure_risk=0.1162`、finalize 的 `cumulative_violation=0.7017`、`dual=[0.00662]*3`、`proxy_regret_status=undefined_without_comparator`；CROWN `crown_conflict_count=0`、`concession=None`、`disclosure_risk=0.1162`。

两份 `eval_gpu_complete.json` 的 `counts` 为 80/80/20/23，`eval_cpu_complete.json` 显示 Hy4 judge 80/80、0 dropped。`train_summary.json` 把 `scientific_valid` 记为 false，而 `split_manifest.json` 记为 true；这是字段口径不一致，不据此推断科学有效性。

## 边界

- 本轮只有 s1001 一粒种子、单判分模型、无误差范围；不写 p 值、不排名、不与 RCBF/UPBD 的三粒结果混排。
- STREAM/CROWN 使用的请求集合是为接线构造的最小可行集合；结果只验证流程与方向性诊断，不声称流式 no-regret、请求交换律或冲突让步机制。
- TMOT 的 `reference_hidden` 是冻结 target 的静态代理，当前实现只做 `[B,H]` 成本矩阵；即使后续补齐 smoke 形状，也不等同于 proposal 级三边际 OT 验证。
- 本轮不修复此前 `/experiment-audit` 的 FAIL 项，不改变 UPBD full 的协议表述。
