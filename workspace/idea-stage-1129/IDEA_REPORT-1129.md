# LRM 机器遗忘 · Idea Discovery + Evaluation 报告（第三轮 1129）

**方向**: Large Reasoning Model (LRM) 机器遗忘创新 idea（第三轮，与前两轮 1126/1127 显式区分）
**主数据集 / 基线协议**: R-TOFU（EMNLP 2025, arXiv:2505.15214），DeepSeek-R1-Distill-Llama-8B
**日期**: 2026-11-29
**流程**: `/idea-discovery` Phase 1 文献 grounding -> Phase 2 候选生成 -> 八步评估 -> 双门槛筛选 -> 排名 -> 10 份 individual proposal
**输出根目录**: `/Users/chenyliao/Repositories/Machine_Unlearning/redact/workspace/`
**本轮目录后缀**: 全部 10 个目录带 `-1129`

---

## 0. 执行边界与诚实性声明（务必先读）

| 标准环节 | 状态 | 实际做法 |
|---|---|---|
| Gemini 增强 `/research-lit` | 不可用（未挂载后端） | 多轮真实 `web_search` 做 metadata 级 grounding，见 §1 |
| `/novelty-check` 跨模型评审 | 不可用（无跨家族 reviewer 线程） | 新颖性判断由执行者基于检索到的近邻做划界，标 **provisional** |
| `/research-review` 外部评审 | 不可用 | 评估由执行者按前两轮沉淀口径本地复现，裁决为 **本地初筛** |
| GPU pilot | 未跑（本机无 CUDA，checkpoint 在服务器） | 全部 idea 仅给 **机制分 + 预注册决定性实验**，不报任何实测数字 |
| `run_state.py` / evidence gate | `BLOCKED`（helper 在 canonical 路径缺失） | 不伪造 receipt；本报告 `evidence_gate = BLOCKED` |
| `assurance` | `draft` | 无跨家族接受，任何 idea 进实验前须补真实评审与 pilot |

**明确声明**：本报告是候选 idea 的生成与初筛，不是投稿级验证。十条候选的分数均为机制分，全部标注 *worth pursuing, pending the pre-registered decisive experiment*。

---

## 1. 本轮文献 Landscape（相对前两轮的增量）

前两轮已覆盖：R-TOFU、TOFU、WMDP、RETURN、STAR-1、RMLLMU-Bench、K-Bench、Leak-Resistant Unlearning Bench、ShadowBench、The Unlearning Mirage；方法侧覆盖 R2MU `unthinking`、REDaCT、CiPO、STaR-MCS、GUARD/NFRS、FUR/ff-hard-soft、FRUL、CRISP（SAE 特征焊零）、SAGO、SHRED、MAGE、CATA/MCU、Multilingual Unlearning、Recoverable Drift/PTP-U、UnPact、PARS。

本轮新增并直接改变划界的近邻：

- **MANSU（2605.15138）**：因果电路归因 + 电路受限零空间投影 + diagonal-Fisher retain 上界 + 逐参数幅度下限；提出 CAD 指标区分“结构性擦除 vs 行为性压制”，并给出 sparsity-permanence 权衡。
- **CRU（2609.34475）**：激活方差排序 + 路由门控，约 0.01% 参数，显存 14GiB 对 71GiB，RWKU 对抗探针召回 0.052 对 0.250。
- **Certified Mechanistic Edits（2610.03502）**：证明编辑的行为效应只在区域内 feature non-interference，并证明有限黑箱测试无法认证移除。
- **Knowledge Externalization（ICLR 2026, MLLM）**：双流记忆微调把知识搬到外部 memory tokens，Soft Orthogonal Weighting，支持可逆遗忘与组合性。
- **Distillation Robustifies Unlearning（2506.06278）+ UNDO**：输出匹配不等于能力移除，再学习可快速复活；蒸馏到随机初始化学生并前向 KL。
- **DUET（ICLR 2026）**：上下文教师加“你已忘记 X”前缀，Top-K 主导 logit 蒸馏加 Huber L1，只需 forget 查询。
- **KD 记忆动力学（2601.15394）**：蒸馏学生记忆率 0.07% 对 0.17%，95.7% 记忆样本属“易记”样本。
- **ACU（2610.25731）**：共享模型的多智能体协作会削弱遗忘，只评估最终答案会漏掉消息里的互补线索，全轨迹恢复 41.8% 降到 19.3%。
- **Agents Cannot Hand Over（2611.18642）**：8 代 300 字符交接链约等于单智能体 4 条命，反复压缩是主因，每份笔记从全量记录重写可挽回 70% 到 82%。
- **多轮遗忘鲁棒性（2603.00823）**：对话条件下的复活，结构性对齐是主导因素，RMU 最稳但僵化。
- **Knowledge Correlation / “Do LLMs Really Forget”（2026）**：置信度感知知识图谱加支撑子图，UES 在子图粒度下降超过 30%。
- **A2D（2508.17681）**：遗忘闭包的定义式立场论文（直接陈述/改写/蕴含引理/多跳链/同答案集合），Lean/Isabelle 或测试套件重推导，**无方法**。
- **Form-Independence / ROCR（2506.07795）**：形式依赖偏差，QA 58%、填空 34%、选择 5%。
- **MAST（2606.19222）**：按 off-principal energy、更新幅度、forget-gradient 耦合排序 attention-projection 张量。
- **EEPO（ICLR 2026）、λ-GRPO（2509.21154）、Step-GRPO（AAAI 2026）、RaPO**：RL 侧的 rollout 稳定性与过程奖励。

### 红海避让区（本轮不得复活）

token 级 unlikelihood/margin 损失谱系（GA→GradDiff→NPO→SimNPO→AltPO→TPO→CE-U→Unilogit）、新建 step-wise 基准、梯度符号门控/PCGrad、无保留集 token 自蒸馏（SHRED）、SAE 特征消融（CRISP/MANSU）、模型合并式持续遗忘（CATA/MCU）、单纯量化链路、推理时轨迹调控（STaR/GUARD/TTRL/ICUL）。

### 本轮识别出的未占据轴

1. 验收口径从“标注集”上移到“推导闭包”（A2D 只给定义不给方法）。
2. 知识驻留基座从“权重”扩到“权重 + KV/prefill 驻留 + 检索库 + 系统前缀”（K-Bench 只诊断）。
3. 推理不可读（无 ` think ` 边界）时的遗忘（完全空白）。
4. AGM 信念收缩公理化（方法论空白）。
5. 密钥门控的可逆遗忘（与外部 memory token 路线不同）。
6. 跨代良性再适配下的持久性（与顺序遗忘、单次再学习都不同）。
7. 并行补丁共存与交叉复活（与顺序合并不同）。
8. 记忆类型分层（输入侧定义，非表征侧探测）。
9. forget 集本身作为决策变量（SHRED 省 retain 集，不改 forget 集）。
10. 参数改动量的率失真效率口径（MANSU 用 Fisher 做保护上界，不是改动量下界）。

---

## 2. 评估口径（沿用前两轮沉淀，因 `idea-evaluator` 技能不在本仓库安装）

八步：定位 -> F1 到 F10 致命缺陷审计 -> 生命周期 -> 五维（Higher/Faster/Stronger/Cheaper/Broader）-> 范式四问 -> 可行性 -> 诚实性闸门 -> 三档裁决。

- **硬门槛 A**：五维算术均分不小于 7.0。
- **硬门槛 B**：裁决属于 {Strong Accept, Accept with Revisions}。
- **评分纪律**：每维起评 5。机制成立但无实测者标“机制分，待验证实验”并命名决定性实验；无任何依据者留 5 并注 `no grounds given`。
- **Faster/Cheaper 参照系**：exact unlearning（排除 forget set 全量重训）。
- **淘汰逻辑**：命中红海（Reject and Pivot）、出现 CRITICAL（已有数据驳倒核心机制）、或均分低于 7.0 即出局。

---

## 3. 排名（10 个达标候选，按均分降序；同分依次按 Stronger -> Broader -> Higher 决胜）

| 排名 | ID | 名称 | H | F | S | C | B | 均分 | 裁决 |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| 1 | CLOSURE | 蕴含闭包擦除 | 8 | 7 | 9 | 7 | 9 | **8.00** | Strong Accept |
| 2 | SUBSTRATE | 多基座遗忘契约 | 8 | 7 | 8 | 7 | 9 | **7.80** | Strong Accept |
| 3 | LATENT | 隐式连续 CoT 遗忘 | 8 | 6 | 9 | 7 | 8 | **7.60** | Strong Accept |
| 4 | AGM | AGM 信念收缩公理化 | 7 | 6 | 9 | 8 | 8 | **7.60** | Strong Accept |
| 5 | KEYED | 密钥门控可逆遗忘 | 7 | 6 | 8 | 7 | 8 | **7.20** | Accept with Revisions |
| 6 | LINEAGE | 遗忘半衰期与跨代加固 | 8 | 6 | 8 | 7 | 7 | **7.20** | Accept with Revisions |
| 7 | PATCH-COMPOSE | 并行补丁叠加契约 | 7 | 7 | 7 | 8 | 7 | **7.20** | Accept with Revisions |
| 8 | MEMTYPE | 语义/情景分层遗忘 | 7 | 6 | 7 | 8 | 7 | **7.00** | Accept with Revisions |
| 9 | MINIMAL | 最小充分 forget 集 | 7 | 7 | 7 | 8 | 6 | **7.00** | Accept with Revisions |
| 10 | RATEDIST | 遗忘的率失真下界 | 7 | 7 | 6 | 8 | 7 | **7.00** | Accept with Revisions |

十条均分 **7.36**，全部过线。第 5 到第 7 名同分 7.20，按 Stronger 排序（8/8/7）。第 8 到第 10 名同分 7.00，RATEDIST 因 Stronger 为 6 排末位。

三条强推荐（8.00、7.80、7.60）对应三条互不重叠的轴：验收口径（闭包）、知识驻留面（基座）、问题设定（不可读推理）。第 4 名 AGM 走方法论轴，与前三者在机制上也不冲突，可叠加。

---

## 4. 十份 proposal 的落盘位置

| 排名 | 目录 | 主文件 |
|---:|---|---|
| 1 | `workspace/idea-stage-1129/IDEA_01_CLOSURE-1129/` | `proposal.md` |
| 2 | `workspace/idea-stage-1129/IDEA_02_SUBSTRATE-1129/` | `proposal.md` |
| 3 | `workspace/idea-stage-1129/IDEA_03_LATENT-1129/` | `proposal.md` |
| 4 | `workspace/idea-stage-1129/IDEA_04_AGM-1129/` | `proposal.md` |
| 5 | `workspace/idea-stage-1129/IDEA_05_KEYED-1129/` | `proposal.md` |
| 6 | `workspace/idea-stage-1129/IDEA_06_LINEAGE-1129/` | `proposal.md` |
| 7 | `workspace/idea-stage-1129/IDEA_07_PATCH-COMPOSE-1129/` | `proposal.md` |
| 8 | `workspace/idea-stage-1129/IDEA_08_MEMTYPE-1129/` | `proposal.md` |
| 9 | `workspace/idea-stage-1129/IDEA_09_MINIMAL-1129/` | `proposal.md` |
| 10 | `workspace/idea-stage-1129/IDEA_10_RATEDIST-1129/` | `proposal.md` |

每份 proposal 均为八节结构：Problem Anchor / 近邻与 delta（含“近邻 | 做了什么 | 没做什么”三列表）/ 方法（LaTeX）/ R-TOFU 接口 / 预注册决定性实验 / 五维评分与裁决 / 失败模式与局限（F10）/ 复现入口。机器可读排名见 `IDEA_RANKING-1129.json`。

---

## 5. 淘汰记录（6 个未达标，保留为反重复记忆）

| ID | 方向 | 均分 | 裁决 | 淘汰理由 |
|---|---|---:|---|---|
| X7 | DP 噪声注入式 (eps,delta) 遗忘保证 | 6.2 | Reject | 噪声幅度与 retain 崩塌的权衡在 LRM 上不可控，且与 KEYED 的子空间机制重叠 |
| X8 | 自证遗忘（模型生成遗忘证据并由 verifier 审核） | 6.2 | Reject and Pivot | 红海：DUET 已用上下文教师做遗忘蒸馏，CiPO 与弃答路线覆盖自证与拒答出口 |
| X9 | 关系向量消融的组合泛化遗忘 | 6.4 | Reject and Pivot | 与 CLOSURE 同轴，且线性表示假设在 LRM 隐推理上缺少支撑 |
| X10 | scratchpad/KV 中间结论缓存跨会话泄漏治理 | 6.6 | Reject and Pivot | 与 SUBSTRATE 的 KV 驻留基座重叠，K-Bench 已给出诊断口径 |
| X11 | 量化存活安全的 CoT 遗忘联合保证 | 6.2 | Reject and Pivot | 撞首轮 RRBU 恢复攻击轴与用户自有压缩链路方向，属自我重复 |
| X12 | 多轮对话遗忘基准 R-TOFU-MT | 5.8 | Reject and Pivot | 新建基准已在前两轮被排除，2603.00823 已覆盖多轮复活诊断 |

---

## 6. 与前两轮的去重对照

| 本轮 | 最像的旧 idea | 不同轴 |
|---|---|---|
| CLOSURE | CSDA（首轮 #1）/ RIPPLE（首轮 #9） | 旧：轨迹内部步级因果；新：跨轨迹蕴含 DAG 的闭包下集，且加序约束验收 |
| SUBSTRATE | DISCO（首轮 #4）/ K-Bench | 旧：解码策略集合的 min-max / 纯诊断；新：四类知识驻留基座的联合契约与复活矩阵 |
| LATENT | CSDA / PROBE（次轮 #10） | 旧：以文本步为锚点；新：设定改为推理不可读，锚点消失 |
| AGM | BOUND（首轮 #10）/ ORTHO（首轮 #5） | 旧：解码停止准则 / 子空间几何保护；新：公理化最小收缩与违反率 |
| KEYED | RRBU（首轮 #3）/ REVERSE（次轮 #5） | 旧：把恢复当威胁去防；新：把恢复当合法功能，用密钥门控两态共存，无外部存储 |
| LINEAGE | SEQU（首轮 #7）/ DRIFT（次轮 #4）/ UNDO | 旧：连续遗忘请求间漂移、单次再学习；新：跨代良性再适配的持久性与双层加固 |
| PATCH-COMPOSE | CATA / MCU / SEQU | 旧：顺序合并的冲突规避；新：并行补丁共存与交叉复活率 |
| MEMTYPE | PARS（2609.36612）/ FAITH（次轮 #6） | 旧：说与懂的可分离 / CoT 忠实度；新：语义层与情景层的分解与联合验收 |
| MINIMAL | SHRED / MAGE / CSDA | 旧：省 retain 集、省监督生成、选步；新：选样本，最小充分子集 |
| RATEDIST | MANSU / Certified Mechanistic Edits | 旧：Fisher 做保护上界、认证影响范围；新：Fisher 谱定义改动量下界与有效率 |

---

## 7. 风险与依赖

第一，十条 idea 的分数都是机制分，没有一条经过真实 pilot。三条强推荐里，CLOSURE 依赖蕴含 DAG 的可构造性，SUBSTRATE 依赖四类基座能在 R-TOFU 上实例化，LATENT 依赖 latent-CoT checkpoint 的前置工程。这三条的前置条件若失败，对应 idea 应判 BLOCKED 而非 FAIL，并按 proposal 第 7 节的替代路径降级。

第二，`evidence_gate = BLOCKED` 是本轮的结构性限制，不是遗漏。任何一条进入实验前，需要服务器侧 GPU、真实跨家族评审线程，以及 §5 预注册实验的实测结果。不得以本报告分数作为投稿依据。

第三，MEMTYPE 与 MINIMAL 的名次靠后但仍有价值：前者可作为评测贡献单独发表，后者可作为任意遗忘算子的前置选集模块，即插即用。

---

## 8. 下一步

- [ ] 在服务器上用 R-TOFU forget10 复跑三条强推荐 idea 的 T0，确认机制前提成立（CLOSURE 的闭包规模、SUBSTRATE 的基座覆盖率、LATENT 的前置 checkpoint 保能率）。
- [ ] 取得真实跨家族评审线程，把 `evidence_gate` 从 BLOCKED 解锁，并把 provisional 裁决替换为正式裁决。
- [ ] 对通过 T1 的 idea 调 `/experiment-plan` 与 `/experiment-bridge`，接入 `workspace/implementations-1129/methods/` 新模块。
- [ ] 若 CLOSURE 与 MINIMAL 同时通过，可合并为“闭包目标集 + 最小充分选集”的单篇论文，两轴互补而非重复。
