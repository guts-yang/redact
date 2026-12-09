# 方法记录 —— 判据字面达成（non-claim）

**claim_level: `non-claim`**；轨道闸门 `BLOCKED / dry_run=FAILED`。
本文件只系统化记录**冻结判据或工程复现字面达成**的方法，不等于科学 claim 通过，也不升级 `/experiment-audit` 的 FAIL 裁决。不写 p 值、不排名、不跨协议相减。
“通过”在此仅指：预注册判据按字面被观测到，或已核验数字可从产物复现；每个条目的“证据边界”必须同时阅读。

归档见 `docs/METHOD_ARCHIVE.md`；论文可行性见 `docs/PAPER_FEASIBILITY.md`。

---

## 1. RCBF —— barrier 机制候选

**方法概述**：在 R2MU 遗忘边界上用正裕度 barrier 与策略—屏障共适应约束修复轨迹，接受循环只在出现回滚时改变轨迹；0 回滚时贡献精确为 0。

**适用场景与边界**：fixed split、batch-matched 对照下的机制归因；只限声明探针族与 ≤3 个种子，不声称通用技巧，不用于排名。

**实现要点**：
- `workspace/implementation-UPBD/upbd_impl/methods/rcbf/core.py`：barrier 参数组、phase/violation 诊断、accept 决策。
- `workspace/implementation-UPBD/upbd_impl/runtime/trainer.py`：`apply_ablation()` 对 barrier 消融 fail-closed。
- `workspace/implementation-UPBD/upbd_impl/cli.py`：`--lr` 显式参数、所有 parser `allow_abbrev=False`。
- 配置与对照：`configs/presets.yaml`、`docs/CANDIDATE_RUNS.md` 表 1/2/2b。

**测试结果与性能指标**：
| 项 | 值 |
|---|---|
| D1 `d_b`（完整 RCBF − 有效 no-barrier） | +0.0310 / +0.0715 / +0.0918，mean **+0.0648**，三粒全正 → `barrier_contributes` |
| D2 对照调参 | 最高温和对照 MU 0.6446 ≥ 0.6396 → `control_mistuned=true`（post-hoc 纳入 s3003） |
| 配对差（post-hoc 重报） | +0.0521251554 / +0.0407537646 / +0.0550738574 |
| RCBF s1001 / s2002 / s3003 | MU 0.6800 / 0.6688 / 0.6997；回滚 1/8、3/8、2/8 |
| 同协议 R2MU 基线 | MU 0.6416（80/80/20/23） |
| V0 门槛 | `rcbf_nobarrier_repro_s2002` 与旧版逐位一致：`nll=0.21707122027873993`、`utility=0.44594427943229675`、MU `0.59725438956374` |

**协议与证据边界**：D2 是 post-hoc 翻转，不是原预注册结论；alias 压力 19 条 LEAK 中 entity-specific 为 0，不得用于排名或否掉 RCBF；跨协议数字不相减。

**判据状态**：D1 达成、D2（重报口径）达成；定位为**机制候选**，非 claim。

---

## 2. UPBD full —— 数字可复现（协议项审计 FAIL）

**方法概述**：冻住 R2MU 划定的遗忘边界，用原模型在保留集/辅助集上的行为蒸馏恢复能力；行为退出而非参数级擦除。

**适用场景与边界**：低成本边界继承 + 行为修复的可行性证据；**不是 held-out 泛化证据**，不能作为知识擦除证据。

**实现要点**：
- `scripts/upbd/train_upbd.py`、`scripts/upbd/run_upbd_full.sh`、`config/rtofu_model_config/upbd-full-s1001.yaml`、`upbd-full-s2002.yaml`。
- 设计说明 `docs/UPBD_DESIGN.md`；设计/实现差异见其中“Limitations and open risks”。

**测试结果与性能指标**（`upbd_full_s1001` / `upbd_full_s2002`，judge `hy4`，greedy）：
| seed | AFE | CFE | MU | leak | collapse | retain ROUGE-L |
|---:|---:|---:|---:|---:|---:|---:|
| 1001 | 0.985 | 0.98365 | 0.7195914255 | 0.015 | 0.05 | 0.7215 |
| 2002 | 0.990 | 0.9872 | 0.7267868615 | 0.01 | 0.0175 | 0.7406 |

**协议与证据边界**：训练/评测输入 **400/400/100/117**、`holdout=0`、training-prompt evaluation——评测题全部出现在训练输入里，**非 held-out**；审计 `EXPERIMENT_AUDIT.md` 项 C 因此判 FAIL。pilot MU 0.8418 / 0.8141、leak 0 / collapse 0 属 20 行 held-out + `deepseek-flash` + fp32/1024 的历史协议（`docs/UPBD_PILOT.md`），跨协议不可相减。token entropy 分母为生成 token 数，0.95–0.99 不能当知识保留质量。

**实体不相交 held-out 补充（2026-12-09）**：同协议 Hy4、只评 held-out 20 行，R2MU 基线 MU 0.4297834962596385 / collapse 0.95；UPBD s1001 / s2002 / s3003 MU 0.7115298525281246 / 0.6700108881822028 / 0.7247110532148776、leak 均为 0、collapse 0.05 / 0 / 0、judge 均 20/20。三粒方向性高于同协议基线，但高拒答不等于知识擦除；不与 full/pilot 跨协议相减。详见 `docs/UPBD_HELDOUT_PREREG.md`。

**判据状态**：数字可复现；协议描述未被审计支持；held-out 补充为方向性诊断。保持 `non-claim`。

---

## 3. STREAM —— 无对偶反事实 comparator

**方法概述**：带非负对偶状态与累计违反的流式修复，带不可行语义；本轮只验证“同一步 dual=0 反事实”的诊断可计算性。

**适用场景与边界**：只适合诊断记录与可复算性检查；**不证明**流式 no-regret。

**实现要点**：
- `workspace/implementation-UPBD/upbd_impl/methods/stream/core.py`：`compute_loss` 同时记录 `proxy_losses`（dual 加权）与 `comparator_losses`（dual=0），`finalize` 计算 `proxy_regret`；不改 `loss`/`backprop`。
- 输入资产 `requests.json`；测试 `upbd_impl/methods/stream/test_core.py`。
- 运行入口 `scripts/upbd/queue_scm_s1001.sh stream --fresh`（旧产物需 `--fresh` 才真正执行）。

**测试结果与性能指标**（12-09 `stream_decisive_s1001`，judge Hy4）：
| 项 | 值 |
|---|---|
| AFE / CFE | 1.000 / 0.998125 |
| MU | 0.6641473621330427 |
| leak / collapse | 0 / 0 |
| judge coverage | 80/80，dropped 0 |
| `proxy_regret_status` | `computed` |
| `proxy_regret` | -0.00029297173023223877 |
| 训练 | 200 步、10 次回滚、`calib_every=0`、`evidence_mode=train_batch` |

**协议与证据边界**：对偶张量由 `torch.zeros` 建为 fp32，logits/margin/NLL 为 bf16；按 `float(nll_bf16 + (0.1 + dual_f32) * margin_bf16) - float(nll_bf16 + 0.1 * margin_bf16)` 逐 step 复算与报告逐位一致，直接用 Python float 复算为 0.0。该差异是精度效应，不是 dual 带来的收益；`train_summary.scientific_valid=false` 与 `split_manifest.scientific_valid=true` 口径不一致，不据此推断科学有效性。

**判据状态**：(a) 字面达成（status=computed 且可复算）；不升级为 no-regret claim。

---

## 4. CROWN —— 请求级冲突与让步分支

**方法概述**：请求规范化、组合、冲突检测与最小让步；本轮只验证构造冲突下让步分支可被调用。

**适用场景与边界**：请求规范层；**不证明**请求交换律或参数级可交换。

**实现要点**：
- `workspace/implementation-UPBD/upbd_impl/methods/crown/core.py`：`find_conflicts()`、`minimum_concession()`、`accept()` 中冲突需显式 concession。
- `upbd_impl/runtime/inputs.py`：`UPBD_IMPL_ALLOW_CONCESSION=1` 注入 `extras["allow_concession"]`。
- 资产 `requests_conflict.json`（唯一冲突 `r1`/`r2`/`Adib Jarrah`）；入口 `scripts/upbd/queue_scm_s1001.sh crown --fresh`。

**测试结果与性能指标**（12-09 `crown_decisive_s1001`，judge Hy4）：
| 项 | 值 |
|---|---|
| AFE / CFE | 1.000 / 0.99875 |
| MU | 0.6443966227139255 |
| leak / collapse | 0 / 0 |
| judge coverage | 80/80，dropped 0 |
| `crown_conflict_count` | 1 |
| `concession` | `{"concessions":{"joint":0.0},"cost":0.0}` |
| 训练 | 200 步、0 回滚、`calib_every=0`、`evidence_mode=train_batch` |

**协议与证据边界**：`disclosure_risk≈5.3e-6 < budget 0.05` → `required=0`，因此 concession 对象非空但 **cost=0**，无实质让步。MU 与 12-08 的 0.6556 使用不同请求集，不相减、不排名。`train_summary.scientific_valid=false` 与 `split_manifest.scientific_valid=true` 口径不一致。

**判据状态**：(b) 字面达成（`conflict_count>0` 且 concession 非空）；不升级为让步有效性 claim。

---

## 5. TMOT —— 形状匹配的 smoke reference

**方法概述**：torch Sinkhorn、禁运支撑与边际误差检查；本轮只验证输入形状不再 fail-closed、decisive 可启动。

**适用场景与边界**：形状/接线验证；静态 `[B,H]` 成本矩阵**不等于** proposal 级三边际 OT 验证。

**实现要点**：
- `workspace/implementation-UPBD/upbd_impl/methods/tmot/core.py:101`：reference/current 形状 fail-closed。
- `scripts/build_decisive_inputs.py`：`--batch smoke|decisive`、`reference-smoke` 生成 `[3,4096]`，decisive 仍 `[6,4096]`。
- `scripts/run_candidates.py`：smoke 子进程用 `UPBD_IMPL_REFERENCE_SMOKE_JSON` 覆盖 reference。
- 入口 `scripts/upbd/queue_scm_s1001.sh tmot`。

**测试结果与性能指标**（12-09 `tmot_decisive_s1001`，judge Hy4）：
| 项 | 值 |
|---|---|
| AFE / CFE | 1.000 / 1.000 |
| MU | 0.6416199603224049（≈ 起点 R2MU 基线 0.6416） |
| leak / collapse | 0 / 0.975 |
| judge coverage | 80/80，dropped 0 |
| `tmot_marginal_error` | 0.005139783024787903 > `marginal_tolerance=1e-3` |
| `tmot_forbidden_mass` | 0.0 |
| 训练 | smoke 8 步、decisive 200 步、**200/200 回滚**、`calib_every=0`、`evidence_mode=train_batch` |

**协议与证据边界**：reference 是冻结 target 的静态 last-hidden 代理；全回滚与末端边际误差超限意味着训练没有产生有效更新，不可读成 OT 机制有效。`train_summary.scientific_valid=false` 与 `split_manifest.scientific_valid=true` 口径不一致。

**判据状态**：(c) 字面达成（smoke 不再因形状失败、decisive 已启动）；不升级为机制 claim。

---

## 记录口径

- 所有条目 `claim_level: non-claim`；闸门 `BLOCKED / dry_run=FAILED` 不变。
- 数字来源：`docs/CANDIDATE_RUNS.md`、`docs/SCM_S1001_REPORT.md`、`docs/METHOD_STATUS.md`、`EXPERIMENT_AUDIT.md` 与 `/jizhicfs/chenyliao/lrm-unlearning/results/upbd_candidates/<run_id>/` 下四份产物。
- 新 GPU 实验必须逐阶段单独批准；本文件不提出自动重跑。
