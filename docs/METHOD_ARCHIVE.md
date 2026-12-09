# 方法归档 —— 未通过 / 停止 / 负结果（non-claim）

**claim_level: `non-claim`**；轨道闸门 `BLOCKED / dry_run=FAILED`。
本文件集中记录当前 LRM 轨道中未通过、停止或负结果的方法，供后续追溯与复盘。**不得把负结果改写成正面证据**，也不得把 `unrun` 写成“测出无效”。
判据字面达成的方法见 `docs/METHOD_REGISTRY.md`；论文可行性见 `docs/PAPER_FEASIBILITY.md`。

---

## 1. TCR —— 三层契约框架（停止）

**失败/未通过原因**：作为框架停止。behavior 层有对照证据，但 parameter / random-basis / T3 transfer **未运行（`unrun`）**，不能得出“三条约束都没测出作用”的结论；不加约束的普通修复在 s1001 反而更好，行为修复已被 UPBD 覆盖。

**测试条件**：TCR 全量 3 种子；fixed split 1001/2002；batch 2/2/2/256；judge Hy4；alias 压力 3 族 × 20 条，T4 预算 ε+2pp = 0.07。

**相关数据**：
| 项 | 值 |
|---|---|
| TCR 全量（3 种子） | AFE 1.000，MU 0.641 / 0.618 / 0.642 |
| 对照 C1（只学保留集） | AFE 0.937，MU 0.582 |
| 对照 C2（从原模型起步） | AFE 0.875，MU 0.220 |
| 不加约束普通修复 s1001 / s2002 | MU 0.6623 / 0.6011；TCR s1001 / s2002 为 0.6411 / 0.6175 |
| alias leak TCR s1001 / s2002 | 0.15 / 0.25（所有方法均未过 T4） |
| T2 / T3（parameter、random-basis、T3 transfer） | **unrun** |

**数据指针**：`docs/METHOD_STATUS.md` 关键数字段、`docs/CANDIDATE_RUNS.md` 表 1/表 2、`workspace/implementation-UPBD/upbd_impl/methods/tcr/`。

**状态**：框架停止；不作为论文主方法，只能作为已核验负结果/对照背景。

---

## 2. BLESS —— 良性算子裕度（停止）

**失败/未通过原因**：核心前提——“良性学习会消耗安全余量”——在本批数据与算子定义下不成立：K=5/50/200 的良性算子 drops 全为 0，margin 反而上升；且无能力优势。

**测试条件**：fixed split 1001/2002；batch-matched 2/2/2/256；K=5/50/200；良性算子族与超域 `UNKNOWN`；judge Hy4。

**相关数据**：
| 项 | 值 |
|---|---|
| BLESS s1001 / s2002 | MU 0.6681 / 0.5961 |
| 同种子对照 | MU 0.6623 / 0.6011 |
| K=200 drops | 0 / 0 / 0（三种良性算子） |
| margin | 13.985 → 14.733 / 14.457 / 14.482 |
| reserve | 1.20，远低于 margin0 13.99 |
| alias leak s1001 / s2002 | 0.20 / 0.21（s2002 coverage 0.95） |

**数据指针**：`docs/METHOD_STATUS.md` BLESS 预算结论、`docs/CANDIDATE_RUNS.md` 表 1/表 2/BLESS 预算表。

**状态**：停止，不再跑 K=200 训练臂；不升级为 claim。

---

## 3. LCES full —— 全量复现（负结果）

**失败/未通过原因**：两头都不如起点——泄漏虽下降，但效用低于起点 R2MU。

**测试条件**：R-TOFU `forget10` canonical split；LCES 5 轮全量；与 R2MU 起点同协议比较。

**相关数据**：泄漏 98.75% → 22.50%；MU 0.417，低于起点 R2MU 的 0.527。

**数据指针**：`docs/LCES_FULL_RESULTS.md`、`docs/METHOD_STATUS.md` 已淘汰表。

**状态**：负结果，保持归档；不得改写为正面证据。

---

## 4. ASU / CF-04（另一轨道负结果，已收口）

**失败/未通过原因**：9/9 SKIP；`paired_analysis.json` 给 `verdict=NEGATIVE_OR_UNAVAILABLE`，`decision_conditions` 全 false。

**测试条件**：ASU/CF-04 训练与评测结果文件校验通过；不重跑（除非改协议）。

**数据指针**：`docs/METHOD_STATUS.md` “已收口的负结果 —— ASU/CF-04” 段。

**状态**：负结果，已收口；不混入 RCBF/UPBD 叙事。

---

## 5. 其他已淘汰方向（保留记录，不复活）

| 方向 | 归档原因 |
|---|---|
| B-LCES | 被压缩成窄幅证伪实验，无正面结果，已被 LCES 取代 |
| 一致性感知实体编辑 | 仅复现，无新贡献 |
| REDaCT 检测器 | 他人方法，只能作对照 |
| 两阶段“先压制再恢复” | 机制弱、开销大，与 B-LCES 重叠 |
| 只调 margin 阈值 | 纯调参，无解释性设计 |

更早 idea-stage 中被拒的 RISC / CLOSURE / REF-TWIN / CAUSAL-SCAFFOLD / COVER / META / DATA / DARWIN 见 `workspace/idea-stage-UPBD/IDEA_REPORT.md` §8；本归档不重复展开。

---

## 6. 工程失败记录（已修复，不是科学结论）

| 时间 | 现象 | 原因 | 处理 | 证据 |
|---|---|---|---|---|
| 2026-12-08 | TMOT smoke `rc=1`，decisive 未启动 | 静态 reference `[6,4096]` 与 smoke batch 3 不同形，`tmot/core.py:101` fail-closed | 生成 `[3,4096]` smoke reference；12-09 补跑通过形状门 | `docs/SCM_S1001_REPORT.md` |
| 2026-12-09 首次 | CROWN / STREAM 调用 `rc=0` 但无新 run | `run_candidates.py --resume` 命中 12-08 的 `eval_cpu_complete.json` 直接跳过 | 队列脚本增加 `--fresh`；经用户批准后重跑 | `workspace/logs/queue_scm_s1001/queue.log`、`run_candidates_crown.log`、`run_candidates_stream.log` |
| 2026-12-09 00:40 | `queue_scm_s1001_chain.sh` 自述覆盖逐阶段确认，CROWN/STREAM 均 `rc=0` | 该声明在本会话无用户授权；两次调用同样只是 `--resume` 跳过 | README 已标注该脚本不得用于执行；保留脚本与日志作为审计痕迹，不删除 | `workspace/logs/queue_scm_s1001/queue_chain.log`、`chain_state.json` |

`docs/SCM_S1001_MECHANISM_PREREG.md` 的“执行修订记录（2026-12-09）”中声称用户授权自动串联，与本会话实际指令冲突；该文件已追加更正注记，原段落保留作审计痕迹。

---

## 归档口径

- 所有条目保持 `claim_level: non-claim`；闸门 `BLOCKED / dry_run=FAILED` 不变。
- 状态标签只用：`停止` / `负结果` / `unrun` / `已修复工程失败`；不使用“通过”“有效”“首创”。
- 新实验必须逐阶段单独批准；归档本身不构成重跑理由。
