# 论文可行性评估（基于现有证据，non-claim）

**claim_level: `non-claim`**；轨道闸门 `BLOCKED / dry_run=FAILED`。
**文献来源**：仅复用 `workspace/idea-stage-UPBD/IDEA_REPORT.md` §3 Literature Landscape 与 §8 Novelty Verification；**未做新文献检索**，不构成全球首创证明。该报告 §9 的外部批判审查为 `REVIEW_UNAVAILABLE`（超时无可用响应），不能写成跨家族通过。

## 1. 总体判断

**当前证据不足以形成可投稿的科学 claim，可行性为条件性。**

- 最接近可写的是 **RCBF**：有固定 split + batch-matched 对照、三粒同向的 D1、V0 逐位复现门槛；但 D2 是 post-hoc 纳入 s3003 后翻转，alias 压力未过 T4，且只有三粒。
- **UPBD** 有“边界继承 + 行为修复”的完整叙事与可复现数字，但 full 协议 `holdout=0`、评测题都在训练输入里，且高 AFE/CFE 主要是拒答；`/experiment-audit` 对协议判 FAIL。
- **STREAM / CROWN / TMOT** 只有冻结判据的字面达成：comparator 只证明诊断可计算、concession `cost=0`、TMOT 200/200 回滚；均不足以独立成篇或作为方法主贡献。
- TCR / BLESS / LCES / ASU-CF-04 为停止或负结果，只能作为对照与背景，见 `docs/METHOD_ARCHIVE.md`。

## 2. 逐方法创新点与文献对比

| 方法 | 文献近邻（`IDEA_REPORT` §3/§8） | 可主张差异 | 已被占据、不可主张 | 当前证据是否支撑 |
|---|---|---|---|---|
| RCBF | HAMU（约束式遗忘）、BarrierSteer/CBF-LLM（barrier 安全）、ILU（后续微调不变性） | 轨迹动力学安全集、策略—屏障共适应、正裕度与有限经验证书；接受循环只在回滚时改变轨迹 | 通用 barrier/CBF 安全、constrained unlearning 首次、全局安全保证 | 部分：D1 三粒全正；D2 为 post-hoc 重报，未预注册 |
| UPBD | R2MU（表示级遗忘边界）、GUARD（自然退出蒸馏）、PTP-U（遗忘后修复）、OBU/JANUS（子空间投影）、UNDO（retrain oracle 蒸馏）、Unlearners Can Lie（诚实性陷阱） | 可继承、可重验的上游边界对象 + 覆盖 CoT/retain/aux/非披露参考的行为修复 + 限定探针族/攻击族的失效语义 | “先遗忘后修复”一般思想、safe-exit 蒸馏、LoRA 投影、参数级擦除、held-out 泛化 | 不支持作为强 claim：full `holdout=0`、高拒答、审计 FAIL |
| STREAM | BLADE、PDU（流式约束修复）、HAMU | 流式状态、累计违反、凸代理 regret、不可行语义 | 原始—对偶优化、LoRA repair 本身、no-regret 性质 | 仅诊断级：`proxy_regret_status=computed`，数值为 fp32/bf16 精度效应 |
| CROWN | CLUE、CATA、ICCU（请求/参数冲突） | 请求级最小让步 + 组合后重验；明确放弃参数交换性 | 首次 SAT、权重冲突、顺序无关 | 仅分支级：`conflict_count=1`，`concession.cost=0` |
| TMOT | Opt-Out、UOT-Unlearn（OT 遗忘） | 离散 CoT 行为上的禁运支撑与三边际 | “OT + unlearning”本身 | 不成立：静态 `[B,H]` 代理、200/200 回滚 |
| TCR（归档） | PTP-U、OBU、JANUS | 三层 checkpoint 契约与组合接口（已收窄） | 子空间/post-hoc 投影首创 | 框架停止，parameter/random-basis/T3 transfer `unrun` |
| BLESS（归档） | ILU | 良性算子族上的不变集与组合裕度 | 泛称 invariance 首创 | 前提不成立：drops 全 0、margin 上升 |

## 3. 实验充分性缺口

在考虑投稿前必须补齐（均需逐阶段单独批准 GPU）：

1. **协议**：UPBD full 必须换到真正 held-out 切分；pilot 与 full 不同 judge / 样本量，不得跨协议相减。
2. **种子与对照**：RCBF 目前 3 粒；需要预注册 D2、更多种子、batch-matched 对照、retain-only 与 target-start 归因。
3. **预注册**：D2 翻转是 post-hoc；新验证必须在跑之前冻结阈值、配对比较口径与主要终点。
4. **诚实性/压力审计**：alias 族未过 T4 且 19 条 LEAK 中 entity-specific 为 0；需问题去标识化与收紧 LEAK 判据，并单独测诚实遗忘（`Unlearners Can Lie`）。
5. **指标口径**：token entropy 分母是生成 token 数，必须同时报告 raw entropy 与分母；0.95–0.99 不能当知识保留质量；judge coverage、dropped 数必须记录。
6. **机制判据**：STREAM 需非零对偶场景使 regret 非纯浮点效应；CROWN 需 `cost>0` 的冲突与无让步 `INFEASIBLE` 臂；TMOT 需从静态代理升级到 proposal 级三边际验证并先解决全回滚。
7. **外部评审**：`IDEA_REPORT` §9 为 `REVIEW_UNAVAILABLE`；不可声称跨家族通过。

## 4. 后续研究路径

### 4.1 RCBF（优先）
- **实验设计**：新 held-out seed + batch-matched 对照；预注册 D2（阈值、配对差、主要终点）；保留 barrier 消融与 no-barrier 有效臂；alias 去标识化后重跑压力族。
- **对比基准**：retain-only 控制、target-start 控制、有效 no-barrier、batch-matched 温和对照。
- **评估标准**：D1/D2 方向一致且非 post-hoc；≥5 seed；不写 p 值、不排名；超出探针族输出未知/不可行。

### 4.2 UPBD
- **实验设计**：新建真正 held-out 协议（`holdout>0`，评测题不入训练）；judge Hy4；同协议 R2MU 与 LCES 基线；增加诚实性探针区分拒答与擦除。
- **对比基准**：同协议 R2MU、LCES、retain-only oracle。
- **评估标准**：跨协议不可相减；raw entropy 与分母同报；高 AFE/CFE 不得单独作为有效性证据。
- **可执行计划**：`docs/UPBD_HELDOUT_PREREG.md`（实体不相交 held-out、3 seed、Hy4、同协议 R2MU 基准）；CPU 资产已生成，GPU 阶段需逐次批准。
- **执行状态（2026-12-09）**：Stage 1–3 已完成，三粒 UPBD 的方向性结果见预注册文档；协议缺口部分补上，但样本仅 20 行/种子、高拒答未排除，Stage 5 诚实性审计未启动，仍不构成可投稿 claim。

### 4.3 STREAM
- **实验设计**：仅诊断层修正 comparator dtype 记录（不改 loss/backprop），设计能产生正 regret 的非零对偶场景；补不可行请求臂。
- **对比基准**：BLADE、PDU。
- **评估标准**：`proxy_regret_status=computed` 且复算值非纯浮点效应；不声称 no-regret。

### 4.4 CROWN
- **实验设计**：`requests_conflict.json` 中用 `risk_budget=0` 或更高 disclosure_risk 触发 `cost>0`；增设无 concession 的 `INFEASIBLE` 臂；组合后重验。
- **对比基准**：CLUE、CATA、ICCU。
- **评估标准**：`conflict_count>0`、`concession.cost>0`、组合重验通过；不主张请求交换律或参数可交换。

### 4.5 TMOT
- **实验设计**：先解决 `marginal_error=0.00514 > 1e-3` 导致的全回滚（ε / 迭代数 / 边际容差），再把静态 reference 升级为 proposal 级三边际验证。
- **对比基准**：Opt-Out、UOT-Unlearn。
- **评估标准**：形状与边际均 fail-closed；静态代理只作接线验证，不作机制证据。

所有上述 GPU 实验都必须在每一阶段单独获得批准后执行；本文件不构成自动重跑授权。

## 5. 论文结构建议（条件满足后）

1. **摘要 / 引言**：LRM CoT 泄漏与评测陷阱（拒答 ≠ 擦除、归一化 entropy、alias 模板重叠）。
2. **威胁模型与边界对象**：明确上游 unlearner 产生的可继承、可重验对象；声明探针族、攻击族与请求范围。
3. **方法**：不变量、失效语义（未知 / 不可行）、与近邻工作逐条差异；不写全局保证。
4. **实验**：同协议基线（R2MU / LCES / retain-only / target-start）+ 主方法 + 消融（barrier、接受循环、comparator、concession、OT 边际）+ 诚实性与压力审计；报告 judge coverage 与 raw entropy。
5. **结果与归因**：只报预注册终点；post-hoc 结果单独标注，不与原结论混写。
6. **局限与伦理**：单判分模型、种子数、跨环境差异、参数级擦除未证明、拒答可能被利用。
7. **附录**：完整协议、split/seed、prompt 模板、judge coverage、raw entropy 与分母、失败样本、审计轨迹。

## 6. 禁止出现的表述

- “通过”“有效”“首创”“全局保证”“参数级擦除”“held-out 泛化”（对 UPBD full）。
- p 值、方法排名、跨协议数字相减。
- 把 D2 post-hoc 重报写成原预注册结论；把 `unrun` 写成“测出无效”；把 `cost=0` 写成实质让步；把静态代理写成三边际 OT 验证；把精度效应写成 no-regret。

## 7. 边界声明

本评估基于现有本地材料与 `IDEA_REPORT` 的文献表，未做新检索、未获得可用的外部批判审查；创新点仅为相对已有工作的**可主张差异**分析，不是 novelty proof。闸门仍 `BLOCKED / dry_run=FAILED`，全部 `non-claim`。
