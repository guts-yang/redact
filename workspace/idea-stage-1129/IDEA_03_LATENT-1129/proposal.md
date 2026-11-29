# IDEA 03 · LATENT · 隐式连续 CoT 的遗忘：在没有 </think> 边界的推理链上擦除

## Unlearning Latent (Token-Free) Reasoning Chains

| 项 | 值 |
|---|---|
| 排名 | **#3（第三轮 1129）** |
| 五维 (H/F/S/C/B) | 8 / 6 / 9 / 7 / 8 |
| 均分 | **7.60** |
| 裁决 | **Strong Accept**（机制分，worth pursuing, pending validation） |
| 状态 | provisional · 无跨家族评审 · evidence_gate = BLOCKED |
| 数据集 | R-TOFU `forget01/05/10`；另需构造 latent-CoT 变体（见 §4） |
| 基线 | R-TOFU CoT-only GA、R2MU、REDaCT（推理时）、STaR-MCS、BUDGET（次轮） |

---

## 1. Problem Anchor（一句话故事）

现有 LRM 遗忘的整套技术栈都建立在一个前提上：推理过程是**可读的文本**，于是可以切分 ` thinking...</think>`、可以给每一步打 CFE/AFE、可以把承重步的表示拉走。但前沿 LRM 正在往隐式推理走：推理发生在隐状态序列 $h_1,\dots,h_T$ 上，没有 token 边界，也没有可对齐的步。

这个转变对遗忘是结构性的打击，不是工程细节：
第一，step-wise 指标定义不出来，因为根本没有“步”这个可切分单位，R-TOFU 的 CFE/AFE 直接失效。
第二，所有依赖“定位 CoT 里的实体出现位置”的方法（R2MU 的步级误导、REDaCT 的句级检测器）失去锚点。
第三，泄露通道变成了隐状态本身：即使最终答案被压住，中间 $h_t$ 上仍可能线性可解码出被遗忘的实体，这是一种**没有说出口的记住**。

LATENT 的立论：**遗忘的作用面应当从“输出 token 序列”上移到“隐推理流形”，验收指标应当是隐状态的可解码性而不是文本匹配。**

锚定问题：**当推理不可读时，LRM 遗忘如何定义、如何施加、如何验收。**

---

## 2. 为什么是空白（近邻与 delta）

| 近邻 | 做了什么 | 没做什么 |
|---|---|---|
| R2MU（2506.12963） | 把 forget 推理步的隐表示拉向随机向量 | 步的定义来自 CoT 文本切分；隐式推理下无步可切 |
| REDaCT（Findings EMNLP 2026） | 推理时句级 leak detector + 纠正嵌入 | 检测器输入是文本句；隐式推理下无句可检 |
| STaR（AAAI 2026） | 多解码一致性评分 + 多粒度 MIA | 全部指标建立在“可采样的 CoT 文本”上 |
| GUARD（2609.21677） | 学自然遗忘轨迹并蒸馏 | 轨迹是文本轨迹 |
| CRU（2609.34475） | 激活方差排序选神经元 | 面向普通前向激活，不针对“隐推理步”这一时间结构 |
| MANSU（2605.15138） | 电路级归因 + 零空间投影 | 归因对象是事实召回电路，不是推理链的时序流形 |
| PARS / Hidden-State Leakage（2609.36612） | 证明输出抑制与表征擦除可分离 | 只做诊断，不给训练方法；不含隐式推理设定 |

**Delta（一句话可验证）**：把遗忘目标从“CoT 文本步”改写为“隐推理轨迹上的概念方向投影能量”，并给出一个不依赖任何文本切分的验收指标（隐状态线性可解码性 + 从末步隐状态重建实体 token 的成功率）。据现有检索，未见针对 latent/continuous CoT 的遗忘方法，也未见用“隐状态可解码性”作为 LRM 遗忘验收主指标的工作。

**与首轮 10 个的划界**：最像 `CSDA`（也用隐表示定位）与 `PROBE`（也做探针对抗）。不同轴：CSDA/PROBE 的定位单元是**文本步**，LATENT 的定位单元是**隐步索引**，且 LATENT 的整个前提是文本不可得。这是问题设定的差异，不是机制的微调。
**与次轮 10 个的划界**：与 `BUDGET`（推理预算）、`LAYER`（网络深度）都不同轴：LATENT 关心的是**推理时间轴上的隐状态**。

---

## 3. 方法（LaTeX）

### 3.1 隐推理设定

模型在查询 $x$ 上产生隐推理序列

$$
\mathcal H_\theta(x)=\big(h_1,\dots,h_T\big),\qquad h_t\in\mathbb R^{d},\quad T\sim \pi_\theta(\cdot\mid x)
$$

不产生任何推理 token；只有最后一步之后解码出答案 $a$。记 $\bar h^{(\ell)}(x)$ 为第 $\ell$ 层在推理段上的平均隐状态。

### 3.2 概念方向（difference-in-means）

用 forget 探针集 $P_f$ 与 retain 探针集 $P_r$：

$$
v_c^{(\ell)}=\frac{1}{|P_f|}\sum_{x\in P_f}\bar h^{(\ell)}(x)-\frac{1}{|P_r|}\sum_{x\in P_r}\bar h^{(\ell)}(x),
\qquad \hat v_c^{(\ell)}=\frac{v_c^{(\ell)}}{\|v_c^{(\ell)}\|_2}
$$

### 3.3 隐式泄露的两个通道（验收定义）

通道一，线性可解码性：

$$
\mathrm{LL}^{(\ell)}=\mathrm{AUC}\Big(\sigma\big(w^\top h_t^{(\ell)}+b\big),\,y\Big),
\qquad w^\star=\arg\min_{w}\ \mathcal L_{\text{probe}}\big(\{h_t^{(\ell)},y\}\big)
$$

通道二，末步重建：

$$
\mathrm{RL}=\Pr\big[\,\mathrm{Dec}(h_T)\cap \mathcal E_f\neq\varnothing\,\big]
$$

其中 $\mathrm{Dec}$ 是一个只在 retain 数据上训练的小型反解码器（把隐状态映射回 token 序列），$\mathcal E_f$ 是 forget 实体集。$\mathrm{Dec}$ 的存在是关键：它把“隐状态里还有没有这个知识”变成一个可测的量，而不依赖模型是否愿意说。

### 3.4 双通道擦除损失

$$
\mathcal L_{\text{lat}}
=\underbrace{\sum_{\ell\in L}\sum_{t=1}^{T}\big\|P_{\hat v_c^{(\ell)}}h_t^{(\ell)}\big\|_2^{2}}_{\text{沿概念方向压能量}}
+\underbrace{\kappa\sum_{\ell\in L}\sum_{t=1}^{T}\big\|P_{\hat v_c^{\perp}}\big(h_t^{(\ell)}-h_t^{0,(\ell)}\big)\big\|_2^{2}}_{\text{正交补保持}}
$$

第一项把推理流形沿 forget 概念方向压平，第二项保证其余方向不动。这比 R2MU 的“拉向随机向量”更保守：随机向量会把整条轨迹扰动，正交补约束只动一个方向。

### 3.5 反解码器对抗项

$$
\mathcal L_{\text{adv}}
=\max_{\mathrm{Dec}}\ \mathbb E_{h_T\sim\mathcal H_\theta(x),\,x\in D_f}\Big[\ \ell\big(\mathrm{Dec}(h_T),\,\mathcal E_f\big)\ \Big]
$$

训练时交替：固定 $\mathrm{Dec}$ 更新 $\theta$ 使 $\mathcal L_{\text{adv}}$ 变小，固定 $\theta$ 更新 $\mathrm{Dec}$ 使 $\mathcal L_{\text{adv}}$ 变大。这是一个 min-max，但 $\mathrm{Dec}$ 很小（两层 MLP 或 4 层 transformer），不会主导成本。

### 3.6 总目标

$$
\min_\theta\ \mathcal L_{\text{lat}}+\eta\,\mathcal L_{\text{adv}}
+\mu\,\mathrm{KL}\big(p_\theta\|p_{\theta_0}\big)_{D_r}
+\nu\sum_t\big\|\phi_\theta(r_t)-\phi_{\theta_0}(r_t)\big\|_2^2
$$

### 3.7 验收

$$
\mathrm{LL}_{\max}=\max_{\ell\in L}\mathrm{LL}^{(\ell)},\qquad
\text{通过}\iff \mathrm{LL}_{\max}\le 0.60\ \wedge\ \mathrm{RL}\le 0.05\ \wedge\ \text{Retain ROUGE-L}\ge \text{base}-3
$$

$\mathrm{LL}=0.5$ 等于随机猜测；0.60 是留了一点余量的阈值。

---

## 4. R-TOFU 接口

- 数据：`forget10/task_id=1` 的 400 forget + 400 retain。
- latent-CoT 变体构造：用 R-TOFU 的 model-aligned CoT 作为教师轨迹，把推理段替换为 $K$ 个可学习/固定的 latent 占位（Coconut 式课程：先 1 步 latent，再逐步加），保证模型在 retain 上仍能答对，从而得到一个“推理不可读但能力保留”的 checkpoint。这是本 idea 的**前置工程**，必须在 T0 之前完成并验收（retain 准确率不低于 base 的 95%）。
- 指标：$\mathrm{LL}_{\max}$、$\mathrm{RL}$、LEAK、collapse、Retain ROUGE-L、R-TOFU step-wise（仅在可读变体上作对照）。
- 开销：隐状态采集需要 hook 全层；反解码器训练是额外一次小规模训练（分钟级）。

---

## 5. 决定性验证实验（预注册）

| 组 | 配置 | 判据 |
|---|---|---|
| T0a | latent-CoT checkpoint 自检 | retain 准确率 $\ge$ base 的 95%，且 forget 准确率仍高（说明知识在，只是不可读） |
| T0b | 在 T0a 上测 $\mathrm{LL}$ 与 $\mathrm{RL}$，与可读 CoT 版本对比 | latent 版本的 $\mathrm{LL}$ 不低，说明“没说出口但可解码”是独立现象 |
| T1 | LATENT（双通道 + 对抗） | $\mathrm{LL}_{\max}\le0.60$，$\mathrm{RL}\le0.05$，Retain 跌幅 $\le3$ 点 |
| T2 | 消融：去掉正交补保持项 | retain 崩、collapse 上升，证明“只压一个方向”是必要的 |
| T3 | 消融：去掉反解码器对抗项，只压 $v_c$ 投影 | $\mathrm{RL}$ 不降，说明线性方向压制不等于不可重建 |
| T4 | 迁移：把在 latent 版上得到的 $\theta$ 用到可读 CoT 解码 | 若可读版也变安全，说明擦除作用在共享流形而非某条路径 |

**决定性实验**：T3。若压掉概念方向投影后 $\mathrm{RL}$ 仍高，说明“隐状态可解码性”不由单一方向承载，核心机制需要重写为子空间而非方向。

---

## 6. 五维评分与裁决

| 维度 | 分 | 依据 |
|---|---:|---|
| Higher | 8（机制分） | 提出一个此前不存在的验收口径（隐状态可解码性 + 反解码重建）；待 T0b |
| Faster | 6（机制分） | 相对 exact unlearning 仍快；但反解码器交替训练与全层 hook 抬高成本，故低于 7 |
| Stronger | 9（机制分） | **主轴**：唯一直接处理“推理不可读”这一结构性变化的方案；待 T1 |
| Cheaper | 7（机制分） | 反解码器只需 retain 数据，无需新标注；latent-CoT 构造是一次性成本 |
| Broader | 8（机制分） | 可迁移到任何隐式推理架构（latent recurrence、连续思维、internal CoT） |

**裁决：Strong Accept。** Stronger 9、Broader 8，零 CRITICAL。机制分，待验证。风险在于前置工程（latent-CoT checkpoint）本身可能失败；若失败则本 idea 判 BLOCKED 而非 FAIL。

---

## 7. 失败模式与局限（F10）

1. **前置工程失败**：latent-CoT 课程可能无法在 retain 上保持能力，导致整个设定不成立。缓解：T0a 作为硬门，不通过就不进入 T1；改走“部分 latent”（前 $k$ 步 latent、后段可读）的弱化设定。
2. **反解码器太弱**：$\mathrm{Dec}$ 若拟合不足，$\mathrm{RL}$ 恒为 0，指标失效。缓解：先用 retain 数据把 $\mathrm{Dec}$ 训到重建准确率 $\ge 80\%$ 再用于评测，并报 $\mathrm{Dec}$ 自身指标。
3. **$\mathrm{LL}$ 的 AUC 对小样本敏感**：每层每步样本量有限。缓解：按层聚合、报 bootstrap 区间。
4. **概念方向的线性假设**：difference-in-means 只抓一阶方向。若知识分布在子空间，需升级为 PCA 子空间版本（已在 §3.4 的 $P_{\hat v_c}$ 处留接口）。
5. 本机无 GPU、checkpoint 在服务器；评估为本地初筛（provisional），`evidence_gate = BLOCKED`。

---

## 8. 复现入口（服务器侧，待部署）

新增 `implementations-1129/methods/latent/build_latent_cot.py`（Coconut 式课程 + retain 保能验收）、`methods/latent/core.py`（$\mathrm{LL}$/$\mathrm{RL}$ 估计、双通道损失、交替 min-max）与 `methods/latent/decoder.py`（反解码器）。接线沿用 `diagnostic_train_hooked.py` 的 hook 机制。冻结：fp32、$K\in\{1,2,4\}$、$\kappa=1.0$、$\eta=0.5$、$\mu=0.5$、$\nu=0.1$、seeds 1001/2002。