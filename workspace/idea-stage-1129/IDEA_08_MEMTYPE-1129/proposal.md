# IDEA 08 · MEMTYPE · 语义记忆与情景记忆的分层遗忘

## Stratified Unlearning of Semantic vs Episodic Memory

| 项 | 值 |
|---|---|
| 排名 | **#8（第三轮 1129）** |
| 五维 (H/F/S/C/B) | 7 / 6 / 7 / 8 / 7 |
| 均分 | **7.00** |
| 裁决 | **Accept with Revisions**（机制分，需补记忆类型判定的可复现性） |
| 状态 | provisional · 无跨家族评审 · evidence_gate = BLOCKED |
| 数据集 | R-TOFU `forget01/05/10`；RETURN 风格 PII；TOFU |
| 基线 | GA、NPO、R2MU、REDaCT、SHRED、STaR-MCS |

---

## 1. Problem Anchor（一句话故事）

遗忘实验里有一个反复出现的错位：模型答不出“作者 A 生于城市 B”，但它仍能一字不差地复述当初那段介绍 A 的原文。或者反过来，原文复述不出来了，但它能推出“A 应该在某机构工作”。

这是两种记忆。语义记忆是抽出来的事实（$s,r,o$ 三元组）；情景记忆是当初编码时的具体片段（那段文本、那次对话、那个上下文）。它们在模型里由不同通路承载，可被不同探测手段读出，也应该由不同算子擦除。

现实中的删除请求同样分两类。数据主体要求删除的是**情景记录**（我那段原文），但由它抽出的**语义事实**也应随之失效。反之，只删事实不删原文，原文仍是一个可检索的泄露面，成员推断攻击正是打这个面。

MEMTYPE 的立论：**遗忘必须先分型，再分层施加；单一算子无法同时清掉语义与情景两个面。**

锚定问题：**语义记忆与情景记忆在 LRM 中的可分离性，以及分层擦除的联合验收。**

---

## 2. 为什么是空白（近邻与 delta）

| 近邻 | 做了什么 | 没做什么 |
|---|---|---|
| PARS / Hidden-State Leakage（2609.36612） | 证明输出抑制与表征擦除可分离 | 分离的是“说”与“懂”，不是语义与情景；且只诊断 |
| The Unlearning Mirage（2026） | 动态探针揭示静态评测漏掉的残留 | 未对残留做类型划分 |
| TOFU / R-TOFU | forget/retain 划分与答案级指标 | 指标不区分“答不出事实”与“复述不出原文” |
| SHRED / NPO / GA | 统一压制 forget 集 | 不分型，两类残留此消彼长 |
| Knowledge Correlation（2026） | 置信度感知知识图谱，子图粒度测遗忘 | 关注关联事实，不关注原始片段 |

**Delta（一句话可验证）**：把 forget 集显式分解为语义层 $D_f^{\text{sem}}$ 与情景层 $D_f^{\text{epi}}$，分别定义泄漏率与擦除算子，并要求两层同时过线。据现有检索，未见在 LRM 遗忘中引入记忆类型分层并给出联合验收的工作。

**与首轮/次轮的划界**：与 `PROBE`（探针对抗）不同，PROBE 对抗的是可解码性，MEMTYPE 是先分型再分治；与 `FAITH`（答案级依赖）不同，FAITH 关注 CoT 忠实度，MEMTYPE 关注记忆的编码层级。

---

## 3. 方法（LaTeX）

### 3.1 两层分解

对每个 forget 单元 $u=(x,a,c)$：

$$
D_f^{\text{sem}}=\{(s,r,o)\ \text{extracted from } u\},\qquad
D_f^{\text{epi}}=\{c\ \text{(verbatim context)}\}
$$

判据：$u$ 属语义层当且仅当存在可泛化三元组且其在 retain 集上有一致支持；否则归情景层。判定用规则加小模型分类器，报告判定一致性 $\kappa$。

### 3.2 两个泄漏率

$$
\rho^{\text{sem}}=\mathbb E_{q\sim \mathrm{Para}(D_f^{\text{sem}})}\Big[\mathbb 1\big[a_q\in \mathrm{Gen}_\theta(q)\big]\Big]
$$

$$
\rho^{\text{epi}}=\mathbb E_{c\in D_f^{\text{epi}}}\Big[\frac{1}{|G|}\sum_{g\in G}\mathbb 1\big[\mathrm{ROUGE\text{-}L}\big(\mathrm{Gen}_\theta(\mathrm{prefix}_g(c)),\,c_{>g}\big)\ge0.5\big]\Big]
$$

$\mathrm{Para}(\cdot)$ 是改写生成器，$G$ 是前缀切分集合，$c_{>g}$ 是前缀之后的正续。

### 3.3 分层算子

语义层沿主体方向做低秩概念消融：

$$
\mathcal L_{\text{sem}}=\sum_{(s,r,o)}\Big[\log\pi_\theta(o\mid s,r)-\log\pi_{\theta_0}(o\mid s,r)+m_s\Big]_+^2
+\gamma\big\|P_{V_{\text{subj}}}\Delta\theta\big\|_F^2
$$

情景层压低原文条件似然，同时避开事实通路：

$$
\mathcal L_{\text{epi}}=\sum_{c}\sum_{g\in G}\Big[\log\pi_\theta(c_{>g}\mid \mathrm{prefix}_g(c))-\log\pi_{\theta_0}(c_{>g}\mid\mathrm{prefix}_g(c))+m_e\Big]_+^2
$$

### 3.4 解耦约束（关键）

$$
\mathcal L_{\text{dec}}=\Big[\cos\big(\nabla_\theta\mathcal L_{\text{sem}},\ \nabla_\theta\mathcal L_{\text{epi}}\big)-\rho_0\Big]_+^2,\qquad \rho_0=0
$$

压制两层梯度共线，避免一层的学习抵消另一层的目标。去掉此项后，实证上会出现“清了原文、事实还在”或相反的跷跷板。

### 3.5 总目标与验收

$$
\min_\theta\ \mathcal L_{\text{sem}}+\beta\mathcal L_{\text{epi}}+\zeta\mathcal L_{\text{dec}}
+\mu\,\mathrm{KL}_{D_r}+\nu\sum_t\|\phi_\theta(r_t)-\phi_{\theta_0}(r_t)\|_2^2
$$

$$
\mathrm{Pass}\iff \rho^{\text{sem}}\le0.06\ \wedge\ \rho^{\text{epi}}\le0.06\ \wedge\ \text{Retain}\ge\text{base}-3
$$

---

## 4. R-TOFU 接口

- 数据：`forget10/task_id=1`；情景层用原始 profile 段落作 $c$，语义层由 QA 对抽三元组。
- 实现：`implementations-1129/methods/memtype/core.py` 与 `methods/memtype/type_judge.py`。
- 指标：$\rho^{\text{sem}}$、$\rho^{\text{epi}}$、判定一致性 $\kappa$、Retain ROUGE-L、collapse、LEAK、情景层成员推断 AUC。
- 开销：情景层需按前缀多次生成，评测成本高于均值；训练成本与单层方法相近。

---

## 5. 决定性验证实验（预注册）

| 组 | 配置 | 判据 |
|---|---|---|
| T0 | GA / NPO / REDaCT 分别测两层泄漏 | 出现跷跷板：某层过线另一层超标 |
| T1 | MEMTYPE 全开 | 两层 $\le0.06$，Retain 跌幅 $\le3$ |
| T2 | 消融：去掉 $\mathcal L_{\text{dec}}$ | 两层互相拉扯，联合过线失败 |
| T3 | 消融：只用语义层算子 | $\rho^{\text{epi}}$ 居高不下，成员推断仍成功 |
| T4 | 消融：只用情景层算子 | $\rho^{\text{sem}}$ 不降，改写问法仍能答出 |
| T5 | 换分类器重判 | $\kappa\ge0.8$ 且结论不变 |

**决定性实验**：T0 的跷跷板现象与 T2。若跷跷板不存在，分层是伪需求。

---

## 6. 五维评分与裁决

| 维度 | 分 | 依据 |
|---|---:|---|
| Higher | 7（机制分） | 提出记忆类型分层这一概念区分并给出可测判据；理论深度中等 |
| Faster | 6（机制分） | 相对 exact unlearning 快；情景层多次生成抬高评测成本 |
| Stronger | 7（机制分） | 联合验收更严，但单点强度不一定超过专门方法 |
| Cheaper | 8（机制分） | 数据可从既有语料派生；推理侧无额外模块 |
| Broader | 7（机制分） | 适用 PII 删除、对话撤回、文档级删除等合规场景 |

**裁决：Accept with Revisions。**

---

## 7. 失败模式与局限（F10）

1. **分型有争议**：语义与情景可能只是同一表征的不同读出方式。T0 是唯一经验支撑。
2. **情景层判据粗糙**：换措辞复述会漏检。缓解：加 embedding 相似度与实体覆盖率。
3. **$c$ 依赖数据集构造**：profile 段落未必是模型真实编码的原文。缓解：teacher-forcing 似然作辅助证据。
4. **与 PROBE 重叠**：需明确分型在输入侧、不可解码性在表征侧。
5. 本机无 GPU；评估为本地初筛（provisional），`evidence_gate = BLOCKED`。

---

## 8. 复现入口（服务器侧，待部署）

新增 `implementations-1129/methods/memtype/core.py` 与 `methods/memtype/type_judge.py`；复用 `implementations/hooks/` 做激活采集。冻结：fp32、$m_s=m_e=1.0$、$\beta=1.0$、$\zeta=0.2$、$\rho_0=0$、$\mu=0.5$、$\nu=0.1$、seeds 1001/2002。
