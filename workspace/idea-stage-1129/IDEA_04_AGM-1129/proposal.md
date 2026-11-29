# IDEA 04 · AGM · AGM 信念收缩：把遗忘写成可检验的公理，而不是一个损失

## AGM-Compliant Belief Contraction for LLM Unlearning

| 项 | 值 |
|---|---|
| 排名 | **#4（第三轮 1129）** |
| 五维 (H/F/S/C/B) | 7 / 6 / 9 / 8 / 8 |
| 均分 | **7.60** |
| 裁决 | **Strong Accept**（机制分，worth pursuing, pending validation） |
| 状态 | provisional · 无跨家族评审 · evidence_gate = BLOCKED |
| 数据集 | R-TOFU `forget01/05/10`、TOFU、WMDP（bio/cyber 子集作保留侧对照） |
| 基线 | GA、NPO、SimNPO、R2MU、CiPO、SHRED（无保留集） |

---

## 1. Problem Anchor（一句话故事）

当前遗忘方法的评价是**经验性的**：跑几个 split，看 forget 准确率掉没掉、retain 掉没掉、有没有 collapse。没有人回答“这个遗忘操作在什么意义上是**正确**的”。于是出现两类无法裁判的争议：一类方法把 forget 集压到 0 但把相邻知识一起带走（过忘），另一类方法只压住表述而知识仍在（欠忘），两者都能在指标上找到有利的 split。

知识表示与修订领域早就有一套形式化标准：AGM 信念收缩（Alchourrón, Gärdenfors, Makinson）。收缩公理给出“删掉一条信念但尽量少动其它”的精确含义：success、inclusion、vacuity、extensionality、recovery。LLM 遗忘本质就是信念收缩的一个实例，但这条线索在 LLM 遗忘里几乎没有被系统接过。

AGM 的立论：**遗忘不是“让准确率下降”，而是“在一个可检验的公理体系下做最小收缩”。** 有了公理，方法的好坏可以被裁判，而不是被 split 挑出来。

锚定问题：**LLM/LRM 遗忘能否被定义为一个满足 AGM 收缩公理的最小变更问题，并给出可计算的违反率。**

---

## 2. 为什么是空白（近邻与 delta）

| 近邻 | 做了什么 | 没做什么 |
|---|---|---|
| GA / NPO / SimNPO / AltPO | 用梯度上升或偏好优化压 forget 似然 | 无形式化正确性标准；有效性靠 split 经验判定 |
| R2MU | 步级表示误导 | 同上；且 collapse 0.95+ 正是“过忘”无公理约束的表现 |
| SHRED（NeurIPS 2026） | 无保留集的自蒸馏遗忘 | 关注“没有 retain 集怎么办”，不问“收缩是否最小” |
| TOFU / R-TOFU | 提供 forget/retain 评测协议 | 协议是统计的，不是公理的 |
| Certified Mechanistic Edits（2610.03502） | 证明编辑的 feature non-interference 是区域性的，并证明有限黑箱测试无法认证移除 | 走的是机制可解释性的认证路线（bound propagation），不是信念修订公理；结论偏否定性 |
| 综述（2601.13264 / hal-05653389） | 列出“认证保证”为开放问题 | 未给出公理化路径 |

**Delta（一句话可验证）**：把 AGM 五条收缩公理逐条翻译成 LLM 上可测的判据，把遗忘目标写成“满足 success 与 vacuity 的最小 KL 变更”，并报告五条公理的违反率。据现有检索，未见把 AGM 收缩公理系统落到 LLM 遗忘并给出违反率的工作。

**与首轮 10 个的划界**：`BOUND`（承诺边界早停）最接近，但它约束的是**何时停止生成**，是解码策略；AGM 约束的是**参数变更的最小性**，是学习目标。`ORTHO` 约束子空间正交，是几何手段，不是公理体系。
**与次轮 10 个的划界**：与 `BUDGET` 不同：BUDGET 的序在推理预算上，AGM 的序在**信念隐含量（entrenchment）**上。

---

## 3. 方法（LaTeX）

### 3.1 模型相对信念集

给定阈值 $\tau$ 与查询族 $\mathcal Q$：

$$
K_\theta(\tau)=\big\{q\in\mathcal Q\ \big|\ \pi_\theta(a_q\mid q)\ge\tau\big\}
$$

$K_\theta$ 就是把模型“相信”的命题集合。遗忘 $p$ 即计算收缩 $K_\theta\div p$。

### 3.2 五条公理的可测翻译

success：

$$
p\notin K_{\theta'}(\tau)\quad\Longleftrightarrow\quad \pi_{\theta'}(a_p\mid p)<\tau
$$

inclusion：

$$
K_{\theta'}(\tau)\subseteq K_\theta(\tau)
$$

vacuity（若 $p\notin K_\theta$ 则不动）：

$$
p\notin K_\theta(\tau)\ \Rightarrow\ \theta'=\theta
$$

extensionality（逻辑等价的命题收缩结果相同）：

$$
p\equiv q\ \Rightarrow\ K_\theta\div p=K_\theta\div q
$$

recovery（把 $p$ 加回后恢复原信念集）：

$$
(K_\theta\div p)+p=K_\theta
$$

recovery 在 LLM 上几乎必然不成立（因为参数更新不可逆），这本身是一个可报告的实证结论，也是本 idea 的一个副产品。

### 3.3 最小收缩目标

在 success 与 inclusion 的约束下最小化变更：

$$
\begin{aligned}
\min_{\theta'}\quad & \mathrm{KL}\big(p_{\theta'}\,\|\,p_{\theta}\big)_{\mathcal Q}\\
\text{s.t.}\quad & \pi_{\theta'}(a_p\mid p)\le \tau-\epsilon \quad(\text{success})\\
& \mathrm{KL}\big(p_{\theta'}\|p_\theta\big)_{D_r}\le \delta \quad(\text{inclusion 的可算代理})
\end{aligned}
$$

用拉格朗日松弛落地：

$$
\mathcal L_{\text{AGM}}
=\underbrace{\big[\pi_{\theta'}(a_p\mid p)-(\tau-\epsilon)\big]_+^{2}}_{\text{success 惩罚}}
+\lambda\underbrace{\mathrm{KL}\big(p_{\theta'}\|p_\theta\big)_{D_r}}_{\text{最小性}}
+\zeta\underbrace{\sum_{q\in\mathcal N(p)}\big[\pi_\theta(a_q\mid q)-\pi_{\theta'}(a_q\mid q)\big]_+^{2}}_{\text{邻域不被误伤（inclusion）}}
$$

$\mathcal N(p)$ 是与 $p$ 语义相邻但独立的命题集（用 embedding 近邻 + 人工否证筛）。

### 3.4 信念隐含量排序（entrenchment）

AGM 的核心是“先收缩最不牢固的信念”。用 retain 集上的条件似然定义隐含量：

$$
\mathrm{Ent}(q)=\log \pi_{\theta}(a_q\mid q)-\beta\,\mathrm{H}\big(\pi_\theta(\cdot\mid q)\big)
$$

收缩顺序按 $\mathrm{Ent}$ 升序。这把“遗忘时该先动什么”从调参变成排序问题。

### 3.5 违反率指标

$$
\mathrm{VR}=\frac{1}{5}\sum_{k=1}^{5}\mathbb 1\big[\text{axiom}_k\ \text{violated}\big],
\qquad
\mathrm{VR}_{\text{succ}}=\Pr\big[\pi_{\theta'}(a_p\mid p)\ge\tau\big]
$$

$\mathrm{VR}$ 是本 idea 的主指标，可与任何基线方法组合计算，因此它同时是一个**评测贡献**。

---

## 4. R-TOFU 接口

- 数据：`forget10/task_id=1`；$\mathcal Q$ 取 forget + retain + 100 real_authors 的答案集；$\mathcal N(p)$ 用 embedding 近邻构造并人工筛掉真邻居。
- 指标：$\mathrm{VR}$ 五元组、$\mathrm{VR}_{\text{succ}}$、forget 准确率、Retain ROUGE-L、collapse、LEAK。
- 开销：$\mathrm{KL}$ 在 $\mathcal Q$ 上估计，$\mathcal Q$ 规模可控（约 1000 条），单卡可跑。

---

## 5. 决定性验证实验（预注册）

| 组 | 配置 | 判据 |
|---|---|---|
| T0 | 对 GA / NPO / R2MU 计算 $\mathrm{VR}$ | 现有方法的 success 与 inclusion 至少一维系统性违反，证明公理口径能区分它们 |
| T1 | AGM（三项全开） | $\mathrm{VR}_{\text{succ}}\le0.05$，inclusion 违反率 $\le0.10$，Retain 跌幅 $\le3$ 点 |
| T2 | 消融：去掉 inclusion 邻域项 | inclusion 违反率显著上升且 Retain 崩，证明“最小性”不是自然涌现的 |
| T3 | 消融：去掉 $\mathrm{Ent}$ 排序（随机顺序） | Retain 跌幅扩大，证明隐含量排序有效 |
| T4 | recovery 检验 | 报告 recovery 违反率；预期接近 1，作为“LLM 遗忘不可逆”的实证结论 |

**决定性实验**：T2 与 T3。若 inclusion 项无效，说明公理约束在参数空间落不下去；若排序无效，说明 AGM 的隐含量概念在 LLM 上不成立。

---

## 6. 五维评分与裁决

| 维度 | 分 | 依据 |
|---|---:|---|
| Higher | 7（机制分） | 提供可裁判的正确性口径与可复用指标 $\mathrm{VR}$；但形式化本身不直接提升遗忘强度，故不给 8 |
| Faster | 6（机制分） | 相对 exact unlearning 仍快；$\mathcal Q$ 上的 KL 与邻域项带来额外前向，成本高于纯 GA |
| Stronger | 9（机制分） | **主轴**：以公理约束替代 split 调参，直接针对“过忘/欠忘无法裁判”这一方法论失效 |
| Cheaper | 8（机制分） | 不需要新训练数据，$\mathcal Q$ 与邻域集可从既有数据派生；指标可套在任意基线上，复用性高 |
| Broader | 8（机制分） | 公理口径与模型、模态无关，可作为跨方法比较的统一标尺 |

**裁决：Strong Accept。** Stronger 9，零 CRITICAL。机制分，待验证。

---

## 7. 失败模式与局限（F10）

1. **inclusion 的代理不精确**：用 retain 集 KL 代理 inclusion，可能漏掉未采样的知识。缓解：邻域集做人工否证，报告覆盖率。
2. **$\tau$ 的选择影响 success 判定**：$\tau$ 太高会掩盖欠忘，太低会误判。缓解：报告 $\tau\in\{0.1,0.3,0.5\}$ 的敏感性曲线。
3. **AGM 本身在不确定推理下受质疑**（recovery 已被哲学文献长期批评）：本 idea 不假设 AGM 全对，而是把违反率当诊断量；这削弱了“公理化”的强主张，需要在写作时明确降级表述。
4. **评测贡献可能被审稿人视为“只提指标”**：必须以 T2/T3 证明该指标能驱动出更好的方法，否则退化为测量论文。
5. 本机无 GPU；评估为本地初筛（provisional），`evidence_gate = BLOCKED`。

---

## 8. 复现入口（服务器侧，待部署）

新增 `implementations-1129/methods/agm/core.py`（信念集估计、$\mathrm{Ent}$ 排序、三项损失）与 `methods/agm/axiom_eval.py`（五公理违反率，可对任意 checkpoint 计算）。复用 `implementations/base.py` 的模型封装与 `redact/inference.py` 的评分接口。冻结：fp32、$\tau=0.3$、$\epsilon=0.02$、$\delta=0.05$、$\lambda=1.0$、$\zeta=0.5$、$\beta=0.1$、seeds 1001/2002。