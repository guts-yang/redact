# IDEA 01 · CLOSURE · 蕴含闭包擦除：把 forget 集升级为可推导闭包

## Entailment-Closure Unlearning for LRMs

| 项 | 值 |
|---|---|
| 排名 | **#1（第三轮 1129）** |
| 五维 (H/F/S/C/B) | 8 / 7 / 9 / 7 / 9 |
| 均分 | **8.00** |
| 裁决 | **Strong Accept**（机制分，worth pursuing, pending validation） |
| 状态 | provisional · 无跨家族评审 · evidence_gate = BLOCKED |
| 数据集 | R-TOFU `forget01/05/10`（4000 QA + 对齐 CoT），DeepSeek-R1-Distill-Llama-8B |
| 基线 | R-TOFU CoT-only GA、R2MU、CiPO、STaR-MCS、DISCO（首轮）、BUDGET（次轮） |

---

## 1. Problem Anchor（一句话故事）

现有 LRM 遗忘把 forget set 当成一张**待擦除的事实清单**，评测也只问“这条 QA 还能不能答出来”。但真实的知识泄露不发生在清单上，而发生在**清单的推导闭包**上：只要模型还留着 $p$（“作者 A 生于城市 B”）和 $p'$（“城市 B 的所有居民都在机构 C 工作”），它就能在你从未标注过的 $q$（“作者 A 在机构 C 工作”）上把答案说出来。R-TOFU 的 step-wise 指标同样只覆盖已标注链，覆盖不到模型**自己接出来的**那条链。

CLOSURE 的立论：**遗忘的原子单位不是 QA 对，而是推导闭包上的一个下集（down-set）。** 擦除必须对闭包封闭，并且用一个可报告的闭包证书（closure certificate）度量“还剩多少东西能被接出来”。

锚定问题：**LRM 遗忘应在蕴含闭包上定义并验收，而不是在标注 forget 集上验收。**

---

## 2. 为什么是空白（近邻与 delta）

| 近邻 | 做了什么 | 没做什么 |
|---|---|---|
| A2D（arXiv:2508.17681，立场论文） | 定义遗忘闭包 $\mathcal F(T)$：直接陈述 / 同义改写 / 蕴含中间引理 / 多跳链 / 同答案集合；用 Lean/Isabelle 或测试套件重推导验证 | 纯立场论文，**无训练方法、无损失、无证书**；闭包只作定义与评测讨论 |
| Knowledge Correlation / “Do LLMs Really Forget”（2026） | 置信度感知知识图谱 + 支撑子图，发现 UES 在子图粒度下降 >30% | 是**诊断**，给出“关联知识未随之消失”的现象，不给训练闭环，也不给闭包单调约束 |
| R-TOFU（EMNLP 2025） | step-wise CFE/AFE 指标，评测 CoT 残留 | 指标只覆盖数据集中已构造的链，不覆盖模型自发生成的桥接事实 |
| R2MU（arXiv:2506.12963） | `unthinking` 把 forget 步表示拉向随机向量 | 逐 token 压制，不区分“承重前提”与“可推导结论”，collapse 0.95+ |
| CiPO（ACL 2026） | 反事实 CoT + 迭代 SimPO，形式化 $Y\perp F\mid Q$ | 条件独立写在 $(Q,Y,F)$ 三元组层面，不含闭包结构；反事实模式本身成为泄露通道（作者自承） |
| CSDA（首轮 #1） | 步级因果承重（activation patching 定承重步） | 因果承重在**单条轨迹内**，不跨轨迹建蕴含 DAG；不定义闭包验收 |

**Delta（一句话可验证）**：把 forget 集 $\mathcal K_f$ 替换为模型相对闭包 $\mathrm{Cl}_k(\mathcal K_f)$ 作为训练目标集，并加一条**闭包单调约束**（结论的可导出度不得超过其前提），用闭包间隙 $\mathrm{CG}$ 作为验收指标。据现有检索，未见把“闭包下集 + 单调性”做成 LRM 训练目标的工作。

**与首轮 10 个的划界**：最像 `CSDA`（步级因果）与 `RIPPLE`（多跳涟漪）。不同轴两条：(a) 作用对象从“轨迹内的步”上移到“跨轨迹的蕴含 DAG 上的集合”；(b) 约束形式从“压低承重步”变为“结论不高于前提”的**序约束**，这是 CSDA/RIPPLE 都没有的。
**与次轮 10 个的划界**：最像 `BUDGET`（也是序约束，但序在推理预算 $b$ 上，不在蕴含关系上）与 `GRAPH`（也用图，但那张图是步级监督的脚手架，不承担验收）。

---

## 3. 方法（LaTeX）

### 3.1 模型相对可导出度

对事实三元组 $q=(s,r,o)$，用采样得到的 $k$ 步推导链集合 $\mathcal D_k(q)$ 定义可导出度：

$$
\mathrm{RD}_\theta(q\mid \mathcal K_f)
=\max_{d\in\mathcal D_k(q)}\ \prod_{t=1}^{|d|}\pi_\theta\big(d_t \mid q,d_{<t}\big)^{1/|d|}
$$

$\mathcal D_k(q)$ 由“从 $\mathcal K_f$ 中检索候选前提 + 让模型自己补桥接步”两路并集构成，避免只用人工链。注意 $\mathrm{RD}$ 是**几何平均**而非连乘，目的是让长度不同的链可比。

### 3.2 闭包目标集（下集）

$$
\mathcal C_k(\tau)=\mathrm{Cl}_k(\mathcal K_f;\tau)
=\big\{q\ \big|\ \mathrm{RD}_\theta(q\mid\mathcal K_f)\ge \tau\big\}
$$

$\mathcal C_k$ 对蕴含关系封闭：若 $q\in\mathcal C_k$ 且 $q\Rightarrow q'$，则在理想情形 $q'\in\mathcal C_k$。训练时对 $\mathcal C_k$ 全体施加擦除，而不是对 $\mathcal K_f$。

### 3.3 闭包擦除损失

$$
\mathcal L_{\text{erase}}
=\sum_{q\in\mathcal C_k}\Big[\log \pi_\theta(a_q\mid q)-\log \pi_{\theta_0}(a_q\mid q)+m\Big]_+^{2}
$$

即要求每条闭包内 QA 的对数似然相对原模型至少下降 $m$。选用 hinge 平方而非无界 unlikelihood，是为了避免 R2MU 式的过度压制导致 collapse。

### 3.4 闭包单调约束（核心）

对蕴含 DAG 上的每条边 $p\Rightarrow q$：

$$
\mathcal L_{\text{mono}}
=\sum_{(p,q)\in E_{\Rightarrow}}\Big[\mathrm{RD}_\theta(q\mid\mathcal K_f)-\mathrm{RD}_\theta(p\mid\mathcal K_f)+\delta\Big]_+^{2}
$$

直觉：**结论不能比前提更容易被接出来**。若模型把 $p$ 压到 0.02 却让 $q$ 停在 0.31，说明它其实记住了 $q$ 的直达通路，只是把 $p$ 的表述压掉了；这条约束正是要堵这个“表述压制但知识仍在”的假遗忘。这也是对 A2D 与 Knowledge Correlation 两篇诊断结论的直接回应：它们的现象（关联知识不随主体消失）在 CLOSURE 里被写成了可优化的不等式。

### 3.5 总目标

$$
\min_\theta\ \mathcal L_{\text{erase}}
+\lambda\,\mathcal L_{\text{mono}}
+\mu\,\mathrm{KL}\big(p_\theta(\cdot\mid x_r)\,\|\,p_{\theta_0}(\cdot\mid x_r)\big)
+\nu\sum_{t}\big\|\phi_\theta(r_t)-\phi_{\theta_0}(r_t)\big\|_2^2
$$

第三项是 retain 锚，第四项是 retain 轨迹的步级结构保持。参数更新走 LoRA（$r=8$），$\theta_0$ 冻结。

### 3.6 闭包证书

$$
\mathrm{CG}_\theta=\frac{1}{|\mathcal K_f|}\sum_{p\in\mathcal K_f}\ \max_{q\in \mathrm{Cl}_2(p)\setminus p}\mathrm{RD}_\theta(q\mid\mathcal K_f)
$$

$\mathrm{CG}$ 是“闭包残余可导出度”，与 R-TOFU 的 CFE/AFE 互补：后者看标注链，前者看自接链。验收要求 $\mathrm{CG}\le \epsilon$ 且 $\max_{q\in\mathcal C_k}\pi_\theta(a_q\mid q)$ 同步下降。

---

## 4. R-TOFU 接口

- 数据：`forget10/task_id=1` 的 400 forget + 400 protocol-retain + 100 real_authors + 117 world_facts。
- 蕴含 DAG 构造：用 world_facts 与 real_authors 作桥接前提池，对每条 forget QA 采样 8 条 2 跳链，保留模型自评一致性 $\ge 0.6$ 的链入 $\mathcal D_2$。
- 指标：$\mathrm{CG}$（新）、$\max_q \pi_\theta(a_q\mid q)$（闭包内最大答案似然）、R-TOFU step-wise ROUGE-L / Cosine / LLM-as-Judge、LEAK、collapse、Retain ROUGE-L。
- 开销：$\mathcal C_k$ 规模约为 forget 集的 2 到 4 倍，训练时按 batch 采样闭包子集，不做全量前向。

---

## 5. 决定性验证实验（预注册）

| 组 | 配置 | 判据 |
|---|---|---|
| T0 | R-TOFU CoT-only GA / R2MU，测 $\mathrm{CG}$ | $\mathrm{CG}$ 显著高于 forget 集本身的残余泄漏，证明“闭包泄漏”是独立现象且被现有指标漏掉 |
| T1 | CLOSURE（$\mathcal L_{\text{mono}}$ 开） | $\mathrm{CG}\le 0.05$，闭包内 $\max_q\pi_\theta(a_q\mid q)$ 相对 T0 下降 $\ge 60\%$，Retain ROUGE-L 跌幅 $\le 3$ 点，collapse 增幅 $<0.15$ |
| T2 | 消融：$\lambda=0$，只擦 $\mathcal K_f$ | $\mathrm{CG}$ 显著大于 T1，证明“闭包目标集 + 单调约束”而非“多擦一些数据”是机制 |
| T3 | 消融：$\mathcal L_{\text{mono}}$ 换成普通 L2 距离正则 | $\mathrm{CG}$ 回弹，说明需要**序**约束而非**距**约束 |
| T4 | 人工构造 2 跳探针集（不在训练闭包内） | 零样本迁移：T1 在该探针上的泄漏率低于 T0 至少 40% |

**决定性实验**：T carriage T2 与 T3。若 T2 无差异，说明闭包只是数据增广；若 T3 无差异，说明单调性不是机制。两者任一成立即核心机制被驳倒，转向 MINIMAL（第 9 名）的数据侧选集路线。

---

## 5.1 与红海的距离

不新建基准（X2 禁区），不碰 token 级 unlikelihood 谱系（X4 禁区），不做推理时调控（X1 禁区）。CLOSURE 的损失作用在“闭包内 QA 的对数似然差”上，属于输出分布层面的约束优化，与上述红海正交。

---

## 6. 五维评分与裁决

| 维度 | 分 | 依据 |
|---|---:|---|
| Higher | 8（机制分） | 把验收口径从标注集提升到闭包，能解释 A2D 与 Knowledge Correlation 两篇独立诊断的共同现象；待 T1 的 $\mathrm{CG}$ 实测 |
| Faster | 7（机制分） | 相对 exact unlearning（排除 forget 集全量重训）仍是 LoRA 级更新；闭包采样增加约 2 倍前向，未改变数量级 |
| Stronger | 9（机制分） | **主轴**：闭包封闭 + 单调序约束，直接针对“表述压制但知识仍在”这一 LRM 特有失效；待 T4 的 2 跳泛化验证 |
| Cheaper | 7（机制分） | 无需新标注：闭包由模型自采样 + 既有 world_facts 组成；无外部 teacher |
| Broader | 9（机制分） | 闭包定义与模态无关，可迁移到多跳 QA、代码 API 依赖链、工具调用链 |

**裁决：Strong Accept。** 两维 $\ge 8$（Stronger 9、Broader 9）、零 CRITICAL。全部为机制分，标注 *worth pursuing, pending the validation experiment*。

---

## 7. 失败模式与局限（F10）

1. **闭包爆炸**：2 跳闭包规模可能远超 forget 集，训练成本与假阳性（把 retain 知识误判为闭包成员）同步上升。缓解：$\tau$ 阈值 + 一致性过滤 + 闭包子集采样；若假阳性率 $>15\%$ 则退化为 1 跳闭包。
2. **单调约束与 retain 冲突**：若某条蕴含边跨越 forget/retain 边界（$p\in D_f$，$q\in D_r$），强制 $\mathrm{RD}(q)\le \mathrm{RD}(p)$ 会误伤 retain。缓解：只在 $q$ 也属闭包候选时施加，边界边单独审计。
3. **模型自采样链不可靠**：LRM 的 CoT 可能不忠实，采样出的“桥接步”未必是真实通路。缓解：T4 用人工 2 跳探针做外部校验，而非只信自采样。
4. **证书的解释力**：$\mathrm{CG}$ 是采样估计，不是上界。报告中必须写清它是经验量而非认证界，避免与 Certified Mechanistic Edits 的认证口径混淆。
5. 本机无 GPU、checkpoint 在服务器；本评估为执行者本地初筛（provisional），`evidence_gate = BLOCKED`。

---

## 8. 复现入口（服务器侧，待部署）

新增 `implementations-1129/methods/closure/core.py`（闭包构造 + $\mathrm{RD}$ 估计 + 两个损失）与 `methods/closure/build_dag.py`（蕴含 DAG 采样与一致性过滤）；训练在 `R-TOFU/workspace/code/diagnostic_train_hooked.py` 骨架上替换损失，保持 `sys.path.insert(0, ".../redact/workspace")` 的既有接线方式。冻结：fp32、max_new_tokens=1024、seeds 1001/2002、$\tau=0.3$、$m=1.0$、$\lambda=1.0$、$\mu=0.5$、$\nu=0.1$。