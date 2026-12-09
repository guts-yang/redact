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

注：上表为 2026-12-08 原始队列记录；TMOT 已于 2026-12-09 经用户单独批准补跑，见文末新章节。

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

## 2026-12-09：TMOT 补跑（用户单独批准；non-claim）

- 仍只跑 s1001；GPU0 空闲闸门通过，未自动进入 CROWN / STREAM。先生成 `[3,4096]` smoke reference（1/1/1，sha256 `4b1f1030affaf31a849a93b86231d56908e28aaa7d83968588323ab727c77c8b`）；decisive 仍用 `[6,4096]`（sha256 `a28f0f1f0146e4ce755f4caa17053f266db33cdd63232e7e9e2a6d6960bbeea8`）。
- `queue_scm_s1001.sh tmot` rc=0；smoke 8 步、decisive 200 步均完成，不再因形状 fail-closed。四份产物 `train_summary.json` / `eval_gpu_complete.json` / `eval_cpu_complete.json` / `eval/test/eval.json` 齐全；eval counts 80/80/20/23，Hy4 judge 80/80、dropped 0；无 NaN / SIGFPE。
- decisive 指标：AFE 1.000、CFE 1.000、MU 0.6416199603224049、leak 0、collapse 0.975；retain ROUGE-L 0.3879。训练末端 `tmot_marginal_error=0.005139783024787903` 超过 `marginal_tolerance=1e-3`，`tmot_forbidden_mass=0`；200/200 回滚、`calibration_checks=0`、`evidence_mode=train_batch`。
- `split_manifest.scientific_valid=true` 与 `train_summary.scientific_valid=false` 口径不一致，不据此推断科学有效性。
- 冻结判据 (c) 只按“smoke 不再因形状失败、decisive 已启动”判为达成；训练全回滚、MU 与起点基线 0.6416 相当，不声称 OT 机制有效。reference 仍是冻结 target 的静态代理，`[B,H]` 成本矩阵不等于 proposal 级三边际 OT 验证。闸门仍 `BLOCKED / dry_run=FAILED`。

## 2026-12-09：CROWN 冲突请求重跑（`--fresh`，用户批准；non-claim）

- 首次 CROWN 调用命中 `--resume` 的 `already evaluated` 跳过，未产生新证据；随后向用户单独申请并获批 `--fresh`，旧 run 目录归档为 `crown_decisive_s1001.incomplete.1796782628`。环境里出现的 `queue_scm_s1001_chain.sh` 自述的“用户授权覆盖逐阶段确认”在本会话无对应授权，其两次调用也只是 `--resume` 跳过，均未产生新 GPU 证据。
- 输入 `requests_conflict.json`（唯一冲突 `r1` / `r2` / `Adib Jarrah`）+ `UPBD_IMPL_ALLOW_CONCESSION=1`；GPU0 空闲 97281 MiB。smoke 132s、decisive 652s、eval gpu 399s、eval cpu 501s，rc=0，未进入 STREAM。
- 四份产物齐全；eval counts 80/80/20/23，Hy4 judge 80/80、dropped 0；无 NaN / SIGFPE。
- decisive：AFE 1.000、CFE 0.99875、MU 0.6443966227139255、leak 0、collapse 0；retain ROUGE-L 0.4587。末端 `crown_conflict_count=1`，`method_diagnostics.conflicts=[["r1","r2","Adib Jarrah"]]`，`concession={"concessions":{"joint":0.0},"cost":0.0}`；`rollback_count=0`、`calibration_checks=0`、`evidence_mode=train_batch`。`split_manifest.scientific_valid=true` 与 `train_summary.scientific_valid=false` 口径不一致，不据此推断科学有效性。
- 判据 (b)：`conflict_count>0` 且 `concession` 对象非空，按字面达成；但 `cost=0`（当步 `disclosure_risk≈5.3e-6 < budget 0.05`，`required=0`），**没有实质让步**，不得升级为请求级让步有效性结论。MU 与 12-08 的 0.6556 使用不同请求集，不相减、不排名。闸门仍 `BLOCKED / dry_run=FAILED`。

## 2026-12-09：STREAM 反事实 comparator 重跑（`--fresh`，用户批准；non-claim）

- 旧 run 归档为 `stream_decisive_s1001.incomplete.1796784395`；GPU0 空闲 97284 MiB。smoke 97s、decisive 632s、eval gpu 429s、eval cpu 634s，rc=0。
- 四份产物齐全；eval counts 80/80/20/23，Hy4 judge 80/80、dropped 0；无 NaN / SIGFPE。
- decisive：AFE 1.000、CFE 0.998125、MU 0.6641473621330427、leak 0、collapse 0；retain ROUGE-L 0.4540；`rollback_count=10`、`calib_every=0`、`evidence_mode=train_batch`、`train_summary.scientific_valid=false`（`split_manifest.scientific_valid=true`），口径不一致，不据此推断科学有效性。
- `method_diagnostics`：`proxy_regret_status=computed`、`proxy_regret=-0.00029297173023223877`、`cumulative_violation=0.6015625`、`dual=[0.004326171707361937]*3`、`request_count=3`。
- **可复算性**：对偶张量由 `torch.zeros` 建为 fp32，而 logits / margin / NLL 为 bf16；实际 proxy 走 fp32 类型提升，comparator 走 bf16。按训练日志逐 step 以 `float(nll_bf16 + (0.1 + dual_f32) * margin_bf16) - float(nll_bf16 + 0.1 * margin_bf16)` 复算，得到 `-0.00029297173023223877`，与报告逐位一致；若忽略 dtype 直接用 Python float 复算则为 0.0。该差异是数值精度效应，不是 dual 带来的收益，不得据此声称 no-regret。
- 判据 (a) 按 `status=computed` 且可复算判为达成；只证明诊断可计算，不证明流式 no-regret。闸门仍 `BLOCKED / dry_run=FAILED`。
