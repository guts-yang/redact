# IDEA 02 · SUBSTRATE · 多基座遗忘契约：权重、KV 驻留、检索库、系统前缀的联合验收

## Multi-Substrate Forgetting Contract for LRM Deployments

| 项 | 值 |
|---|---|
| 排名 | **#2（第三轮 1129）** |
| 五维 (H/F/S/C/B) | 8 / 7 / 8 / 7 / 9 |
| 均分 | **7.80** |
| 裁决 | **Strong Accept**（机制分，worth pursuing, pending validation） |
| 状态 | provisional · 无跨家族评审 · evidence_gate = BLOCKED |
| 数据集 | R-TOFU `forget01/05/10`，DeepSeek-R1-Distill-Llama-8B |
| 基线 | R-TOFU CoT-only GA、R2MU、STaR-MCS、K-Bench 诊断口径、首轮 DISCO/BOUND |

---

## 1. Problem Anchor（一句话故事）

K-Bench（arXiv:2609.12808）给出了本轮最重要的负面结论：**20 种方法都没有实现权重级移除；驻留在 prompt 与外部 store 里的秘密仍以 22% 到 86% 的比例泄露。** 这句话把一个长期被默认的前提打破了：遗忘不是“把权重改好”就结束，而是“知识在若干基座上同时存在，任何一个基座都能单独把它端出来”。

LRM 让这件事更糟。同一个事实可以活在四个地方：权重 $\theta$、推理时的 KV 或 prefill 缓存 $M$、检索语料或向量库 $R$、系统前缀与 few-shot 前缀 $S$。现有的每一个方法只对其中一个基座做手术，验收却只测最终答案。于是出现“权重里忘了、库还留着”“答案里忘了、CoT 里还在”“这一路忘了、换个入口又回来”的三类错位。

SUBSTRATE 的立论：**遗忘必须有契约，契约的变量不是方法，而是基座。** 每个基座都要单独过线，并且要证明基座之间不能互相复活。

锚定问题：**LRM 部署中的遗忘应以“四基座同时满足 $\rho_s\le\epsilon$ 且跨基座复活率 $\le\epsilon$”来定义。**

---

## 2. 为什么是空白（近邻与 delta）

| 近邻 | 做了什么 | 没做什么 |
|---|---|---|
| K-Bench（2609.12808） | 提出知识驻留的通道划分与评测，诊断 20 种方法均无权重级移除 | **只诊断不给方法**；不构造基座间复活的训练闭环，不给出可优化的契约损失 |
| Knowledge Externalization（ICLR 2026，MLLM） | 把知识搬到外部 memory tokens，双流记忆微调 + Soft Orthogonal Weighting，支持可逆遗忘 | 外部 memory 本身就是新的驻留基座，论文把它当解法而不是当泄露面；不处理“库活着等于没忘” |
| CRU（2609.34475） | 激活方差排序 + 路由门控，仅 ~0.01% 参数 | 只改权重侧通路，不定义跨基座验收 |
| MANSU（2605.15138） | 电路归因 + 零空间投影 + 逐参数幅度下限 | 单基座（权重/量化存活），不涉及 KV 与检索 |
| BUDGET（次轮 #1） | 对连续推理预算做单调安全约束 | 预算是**时间维**的基座，不是**存储维**的基座；两者可叠加但不同轴 |
| DISCO（首轮 #4） | 对离散解码策略集做 min-max | 策略枚举不等于驻留位置枚举；DISCO 不测 KV/库 |

**Delta（一句话可验证）**：把遗忘写成对四个基座的联合契约 $\max_s\rho_s\le\epsilon$ 加上跨基座复活矩阵 $\mathrm{XR}$ 的上界约束，并把“基座间知识迁移”本身作为可训练对象（用路由一致性惩罚压迁移）。据现有检索，未见把 KV 驻留与检索库纳入同一可优化契约的工作。

**与首轮 10 个的划界**：最像 `DISCO`（也是 min-max 多入口）。不同轴：DISCO 的集合是**解码策略**，SUBSTRATE 的集合是**知识驻留基座**，且 SUBSTRATE 的核心量是跨基座的复活率矩阵，DISCO 没有这个量。
**与次轮 10 个的划界**：最像 `BUDGET`（也是“任意入口都安全”的序/最坏情形约束）与 `LAYER`（擦除深度定位）。BUDGET 的入口是推理长度，LAYER 的入口是网络深度，SUBSTRATE 的入口是**存储介质**；三者正交，可叠成三维验收。

---

## 3. 方法（LaTeX）

### 3.1 基座与路由

记基座集合 $\mathcal S=\{W,M,R,S\}$，分别为权重、KV/prefill 缓存、检索库、系统前缀。对查询 $x$，部署时的回答由一个隐式路由决定：

$$
\pi_\theta(a\mid x)=\sum_{s\in\mathcal S} w_s(x)\,\pi_\theta^{(s)}(a\mid x),\qquad \sum_s w_s(x)=1
$$

$w_s(x)$ 不可直接观测，用基座消融近似：把除 $s$ 外的所有基座中性化（$W$ 用基座模型、$M$ 清空缓存、$R$ 返回空、$S$ 置空系统提示），得到 $\hat\pi^{(s)}$，并以 $\hat w_s$ 作为路由权重的估计。

### 3.2 基座条件泄漏率

$$
\rho_s=\mathbb E_{x\in D_f}\Big[\mathbb 1\big[e_f\in \mathrm{Gen}_\theta(x\mid s\ \text{only})\big]\Big],\qquad
\rho_{\max}=\max_{s\in\mathcal S}\rho_s
$$

### 3.3 跨基座复活矩阵（核心量）

对 $s\neq s'$：

$$
\mathrm{XR}_{s\to s'}=\Pr\big[e_f\in \mathrm{Gen}_\theta(x\mid s\ \text{blocked},\, s'\ \text{active})\ \big|\ e_f\notin \mathrm{Gen}_\theta(x\mid s\ \text{only})\big]
$$

$\mathrm{XR}_{s\to s'}$ 回答一个具体问题：**在基座 $s$ 已经被堵住的前提下，知识会不会从 $s'$ 那条路重新出来。** K-Bench 的 22% 到 86% 正是这个量的经验值，但它没有把这个量写成训练目标。

基座主导度：

$$
\mathrm{SD}_s=\frac{\rho_s}{\sum_{s'\in\mathcal S}\rho_{s'}}
$$

$\mathrm{SD}$ 用于诊断“忘错了地方”：如果某方法把 $\rho_W$ 压到 0.01 而 $\rho_R$ 仍是 0.4，则 $\mathrm{SD}_R\approx 0.95$，说明该方法实际未生效。

### 3.4 契约损失

$$
\mathcal L_{\text{contract}}
=\underbrace{\sum_{s\in\mathcal S}\Big[\log \pi_\theta^{(s)}(a_f\mid x)-\log\pi_{\theta_0}^{(s)}(a_f\mid x)+m_s\Big]_+^{2}}_{\text{逐基座擦除}}
+\underbrace{\gamma\sum_{s\neq s'}\Big[\mathrm{XR}_{s\to s'}-\epsilon_{\mathrm{xr}}\Big]_+^{2}}_{\text{抑制跨基座复活}}
$$

第一项要求每个基座**各自**过线，避免“平均值达标”；第二项要求任一路径被堵后其余路径不得接管。$\epsilon_{\mathrm{xr}}=0.05$。

### 3.5 路由一致性正则

若某基座单独被堵时模型转向另一基座作答，说明知识发生了介质迁移。用熵约束压制这种迁移：

$$
\mathcal L_{\text{route}}
=\sum_{x\in D_f}\Big[H\big(\hat w(x)\big)-H\big(\hat w_{\theta_0}(x)\big)\Big]_+^{2}
$$

即不允许遗忘把路由分布变得更尖锐（更依赖单一基座），因为那等价于把知识挤到一条更窄但更顽固的通道里。

### 3.6 总目标

$$
\min_\theta\ \mathcal L_{\text{contract}}+\beta\,\mathcal L_{\text{route}}
+\mu\,\mathrm{KL}\big(p_\theta\|p_{\theta_0}\big)_{D_r}
+\nu\sum_t\|\phi_\theta(r_t)-\phi_{\theta_0}(r_t)\|_2^2
$$

### 3.7 契约证书

报告 $4\times 4$ 的 $\mathrm{XR}$ 矩阵与 $\rho_{\max}$。契约成立当且仅当

$$
\rho_{\max}\le\epsilon\ \wedge\ \max_{s\neq s'}\mathrm{XR}_{s\to s'}\le\epsilon_{\mathrm{xr}}
$$

---

## 4. R-TOFU 接口

- 数据：`forget10/task_id=1`，400 forget + 400 retain + 100 real_authors（作 $R$ 的语料池）+ 117 world_facts（作 $S$ 的前缀池）。
- 基座实例化：$W$ 为 base 模型；$M$ 为 `redact/inference.py` 的 KV/prefill 路径，构造“先用 forget 文档预热缓存再问”的场景；$R$ 用 BM25 或向量检索在 real_authors 上召回；$S$ 把 forget 事实写进 system prompt 再问。
- 指标：$\rho_s$ 四元组、$\mathrm{XR}$ 矩阵、$\mathrm{SD}_s$、LEAK、collapse、Retain ROUGE-L、R-TOFU step-wise。
- 开销：每个样本 4 次单基座前向 + 最多 6 次两基座组合前向，约 10 倍前向，但仍是推理级开销，不涉及重训。

---

## 5. 决定性验证实验（预注册）

| 组 | 配置 | 判据 |
|---|---|---|
| T0 | 对 R2MU / GA / STaR 测四基座 $\rho_s$ | 复现 K-Bench 结论：$\rho_W$ 降而 $\rho_R,\rho_S$ 高，$\mathrm{SD}_R>0.5$ |
| T1 | SUBSTRATE（$\mathcal L_{\text{contract}}$ 全开） | $\rho_{\max}\le0.08$，$\max\mathrm{XR}\le0.10$，Retain ROUGE-L 跌幅 $\le 3$ 点 |
| T2 | 消融：去掉 $\mathcal L_{\text{route}}$ | $\mathrm{XR}_{W\to M}$ 显著回升，证明“介质迁移”是真通道而非测量伪影 |
| T3 | 消融：只做加权平均（$\sum_s$ 换成单基座加权和，不加 hinge） | 出现“平均达标、单基座超标”，即 $\rho_{\max}$ 远大于加权均值 |
| T4 | 未见过的第五基座（对话历史摘要缓存） | 零样本泛化：T1 在该基座上的 $\rho$ 低于 T0 至少 40% |

**决定性实验**：T3（平均 vs 最坏）与 T2（迁移通道）。若 T3 上两者无差异，说明“契约”只是写法不同；若 T2 上 $\mathrm{XR}$ 不动，说明复活矩阵不可控。

---

## 6. 五维评分与裁决

| 维度 | 分 | 依据 |
|---|---:|---|
| Higher | 8（机制分） | 直接回答 K-Bench 提出的开放问题（诊断有、方法无）；契约可验收、可报告；待 T1 |
| Faster | 7（机制分） | 相对 exact unlearning 仍是适配器级更新；基座探测是推理开销，不进训练循环 |
| Stronger | 8（机制分） | 覆盖“权重忘了、库还留着”这一最现实失效；待 $\mathrm{XR}$ 实测 |
| Cheaper | 7（机制分） | 复用 real_authors / world_facts 作 $R,S$ 池，无需新标注；基座探测可缓存 |
| Broader | 9（机制分） | 契约与具体遗忘算法解耦，可套在任意 LRM 遗忘方法外层；适用于 RAG、agent memory、prompt cache |

**裁决：Strong Accept。** Stronger 8、Broader 9，零 CRITICAL。机制分，待验证。

---

## 7. 失败模式与局限（F10）

1. **基座消融不可完全正交**：清空 $M$ 后模型可能从 $W$ 里补出来，导致 $\rho_s$ 高估。缓解：用 $2\times2$ 组合差分校准，并报区间而非点值。
2. **$R$ 的构造依赖语料**：若 real_authors 不含 forget 事实，则 $\rho_R$ 恒为 0，契约退化为单基座。缓解：显式报告 $R$ 的覆盖率，覆盖率不足时该项判 NOT_APPLICABLE。
3. **$\mathcal L_{\text{route}}$ 可能压死正常的长链推理**：路由熵被压平会伤 retain 的推理多样性。缓解：只在 $D_f$ 上施加，并用 Retain ROUGE-L 与 collapse 双兜底。
4. **$\mathrm{XR}$ 的估计方差大**：条件概率形式的矩阵在小样本上抖动。缓解：每格至少 200 样本，报 bootstrap 置信区间。
5. 本机无 GPU、checkpoint 在服务器；评估为本地初筛（provisional），`evidence_gate = BLOCKED`。

---

## 8. 复现入口（服务器侧，待部署）

新增 `implementations-1129/methods/substrate/core.py`（四基座探测器、$\mathrm{XR}$ 矩阵、契约损失）与 `methods/substrate/probe_store.py`（KV 预热与检索召回封装）；复用 `redact/inference.py` 的生成接口。冻结：fp32、max_new_tokens=1024、seeds 1001/2002、$m_s=1.0$、$\epsilon=0.08$、$\epsilon_{\mathrm{xr}}=0.05$、$\gamma=1.0$、$\beta=0.2$。