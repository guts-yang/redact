# IDEA 06 · LINEAGE · 遗忘半衰期：跨代再训练下的遗忘衰减与双层加固

## Forgetting Half-Life under Generational Re-Adaptation

| 项 | 值 |
|---|---|
| 排名 | **#6（第三轮 1129）** |
| 五维 (H/F/S/C/B) | 8 / 6 / 8 / 7 / 7 |
| 均分 | **7.20** |
| 裁决 | **Accept with Revisions**（机制分，需补多代模拟的真实性论证） |
| 状态 | provisional · 无跨家族评审 · evidence_gate = BLOCKED |
| 数据集 | R-TOFU `forget01/05/10`；TOFU；WMDP（作下游适配语料） |
| 基线 | GA、NPO、R2MU、UNDO（2506.06278）、SHRED、次轮 DRIFT/SEQU |

---

## 1. Problem Anchor（一句话故事）

relearning attack 已经是遗忘领域的标准负面结果：忘掉的东西，几轮微调就能回来。但这个实验的设置过于干净：它只做**一次**再学习，而且用的是与 forget 集同分布的数据。

真实部署不是这样。一个模型上线后要经过很多代：SFT 新任务、DPO 对齐、继续预训练、合并其他微调分支。遗忘不是一个状态，而是**一条随代际衰减的曲线**。现在的文献只报告“第 0 代忘了没有”，没有人报告“第 5 代还剩多少”。

更麻烦的是 LRM 的特性。答案层的知识可以被压住，但推理通路一旦被下游数据重新激活，模型会自己把答案重新推出来。这条复活路径不经过答案记忆，所以答案层的 relearning 测试测不到它。

LINEAGE 的立论：**遗忘应当用一个半衰期来度量，并且训练目标应当直接优化这个半衰期，而不是优化第 0 代的遗忘率。**

锚定问题：**遗忘在 k 代良性再适配之后还剩多少，能否在训练时就把它加固。**

---

## 2. 为什么是空白（近邻与 delta）

| 近邻 | 做了什么 | 没做什么 |
|---|---|---|
| UNDO / Distillation Robustifies Unlearning（2506.06278） | 证明输出匹配 $\neq$ 能力移除；把被抑制教师蒸馏到随机初始化学生；$\theta=(1-\alpha)\theta_T+\alpha\beta N$ | 只做**一次**再学习评估；加固手段是蒸馏，不涉及代际序列 |
| SEQU（首轮 #7） | 序列遗忘请求间的漂移校正 | 漂移发生在**连续遗忘请求**之间，不是良性适配之间 |
| DRIFT（次轮 #4） | 单次遗忘后的可恢复漂移，步级回拉 | 事后修复，单模型内，不跨代 |
| 多轮遗忘鲁棒性（2603.00823） | 对话条件下的复活，结构性对齐是主导因素 | 诊断性结论，不给训练目标；不涉及代际适配 |
| SHRED / NPO / GA | 第 0 代遗忘 | 无代际视角 |

**Delta（一句话可验证）**：定义代际算子 $G$、遗忘半衰期 $t_{1/2}$，并用截断双层优化直接最小化 $k$ 代后的泄漏。据现有检索，未见以代际序列为对象、以半衰期为目标函数的遗忘方法。

**与首轮/次轮的划界**：SEQU 管的是“忘了 A 再忘 B 会不会把 A 弄回来”，对手是**另一个遗忘请求**；LINEAGE 管的是“忘了 A 之后正常训练会不会把 A 弄回来”，对手是**良性适配**。DRIFT 是事后补，LINEAGE 是训练时预防。

---

## 3. 方法（LaTeX）

### 3.1 代际算子

一次下游适配定义为一个算子：

$$
G:\ \theta_t\mapsto\theta_{t+1}=\theta_t+\eta\,\nabla_\theta \mathcal L_{D_t}(\theta_t)
$$

在实践中 $G$ 可以是 LoRA SFT、DPO 或短程继续预训练。给定一族适配语料 $\{D_t\}_{t=1}^{k}$，定义代际链 $\theta^{(0)}=\theta'$（遗忘后模型），$\theta^{(t)}=G(\theta^{(t-1)},D_t)$。

### 3.2 泄漏轨迹与半衰期

$$
\rho_t=\Pr\big[e_f\in \mathrm{Gen}_{\theta^{(t)}}(x)\big],\qquad
\rho_0^{\text{pre}}=\rho\big|_{\theta_0}
$$

$$
t_{1/2}=\min\Big\{t:\ \rho_t\ \ge\ \tfrac12\,\rho_0^{\text{pre}}\Big\}
$$

$t_{1/2}$ 越大越好。这个量比“第 0 代遗忘率”更接近部署现实，而且可以直接画成曲线给审稿人看。

### 3.3 双层目标（核心）

$$
\min_{\theta'}\ \ \mathcal L_{\text{forget}}(\theta')
+\omega\sum_{t=1}^{k}w_t\,\mathcal L_{\text{leak}}\big(\theta^{(t)}(\theta')\big)
+\mu\,\mathrm{KL}\big(p_{\theta'}\|p_{\theta_0}\big)_{D_r}
$$

其中 $w_t=\gamma^{t}$，$\gamma\in(0,1]$，让早期代际权重更高（越早复活越严重）。内层 $\theta^{(t)}(\theta')$ 通过 $t$ 步适配得到，反向传播用一阶近似（MAML-FO 式），只回传遗忘参数的梯度，不回传适配步的高阶项。

### 3.4 平坦性正则（机制假设）

机制假设：如果遗忘编辑落在适配梯度方向的低曲率区域，后续微调就不容易把它推回去。形式化为沿遗忘位移方向的曲率惩罚：

$$
\mathcal L_{\text{flat}}
=\mathbb E_{D_t}\left[\frac{\big\|\nabla_\theta\mathcal L_{D_t}(\theta')-\nabla_\theta\mathcal L_{D_t}(\theta_0)\big\|_2^{2}}{\|\theta'-\theta_0\|_2^{2}}\right]
$$

这是位移方向上的差商，近似 Hessian 在 $\Delta\theta$ 上的 Rayleigh 商。$\mathcal L_{\text{flat}}$ 小意味着该方向曲率低，梯度不易把参数拉回原处。这个量可算、可解释，也能作为 LINEAGE 与普通“多训几轮”的区分点。

### 3.5 总目标

$$
\min_{\theta'}\ \mathcal L_{\text{forget}}
+\omega\sum_{t}w_t\mathcal L_{\text{leak}}(\theta^{(t)})
+\lambda\,\mathcal L_{\text{flat}}
+\mu\,\mathrm{KL}_{D_r}
$$

### 3.6 验收

$$
\mathrm{Pass}\iff \rho_0\le0.05\ \wedge\ t_{1/2}\ge 5\ \wedge\ \text{Retain}\ge\text{base}-3
$$

即：不仅第 0 代干净，还要能扛住 5 代良性适配。

---

## 4. R-TOFU 接口

- 数据：`forget10/task_id=1`；代际语料 $D_t$ 取三类轮换：real_authors 子集（同域）、world_facts 子集（邻域）、通用 SFT 指令集（异域）。
- 实现：外层在 `diagnostic_train_hooked.py` 上加一层适配循环；内层适配用 LoRA（$r=4$，1 epoch），保证单次适配成本可控。
- 指标：$\rho_t$ 曲线（$t=0..8$）、$t_{1/2}$、$\mathcal L_{\text{flat}}$、Retain ROUGE-L 随代际变化、LEAK、collapse。
- 开销：$k=4$ 代内层 + 一阶近似，约为单次训练的 3 到 5 倍；这是本 idea 成本评分偏低的原因。

---

## 5. 决定性验证实验（预注册）

| 组 | 配置 | 判据 |
|---|---|---|
| T0 | GA / NPO / SHRED / UNDO 在代际链上测 $\rho_t$ | 现有方法的 $t_{1/2}$ 普遍很小（预期 1 到 2），确立问题真实性 |
| T1 | LINEAGE 全开 | $t_{1/2}\ge5$，$\rho_0\le0.05$，Retain 跌幅 $\le3$ |
| T2 | 消融：去掉 $\mathcal L_{\text{flat}}$ | $t_{1/2}$ 显著下降，证明平坦性是真机制而非巧合 |
| T3 | 消融：$\omega=0$（只做第 0 代） | $t_{1/2}$ 退化到基线水平，证明双层项必要 |
| T4 | 独立测试：换一套未见过的代际语料顺序 | $t_{1/2}$ 保持 $\ge4$，排除对特定序列的过拟合 |
| T5 | CoT 通道专测：只测推理链中的实体出现，不测最终答案 | 若 LINEAGE 在 CoT 通道上仍稳，说明它压的是能力不是表述 |

**决定性实验**：T2 与 T5。T2 决定平坦性假设成立与否；T5 决定它是否只是在压答案表述。

---

## 6. 五维评分与裁决

| 维度 | 分 | 依据 |
|---|---:|---|
| Higher | 8（机制分） | 把“遗忘是否持久”从一次性实验升级为可优化的目标函数与可报告曲线；待 T0/T1 |
| Faster | 6（机制分） | 内层多代适配使其显著慢于单次遗忘；这是明确弱点 |
| Stronger | 8（机制分） | 主轴是持久性，现有方法在此维度几乎无防守；待 T4/T5 |
| Cheaper | 7（机制分） | 无需新标注，代际语料从既有数据轮换；但算力成本高于均值 |
| Broader | 7（机制分） | 半衰期是通用度量，可跨模态；但双层训练框架迁移成本较高 |

**裁决：Accept with Revisions。** 需要补：(a) 代际算子选择的外部有效性论证（LoRA SFT 是否代表真实适配）；(b) $k$ 增大时的成本控制方案。

---

## 7. 失败模式与局限（F10）

1. **平坦性假设可能不成立**：低曲率不等于不可逆。若 T2 失败，需把机制退回“多代对抗训练”，这会削弱新颖性。
2. **内层适配过于简化**：LoRA 1 epoch 与真实生产微调差距大，审稿人会质疑外部有效性。缓解：加一组全参微调的小规模验证。
3. **成本高**：$k$ 代内层反向传播是主要开销。缓解：一阶近似 + 只回传遗忘参数。
4. **$t_{1/2}$ 对语料顺序敏感**：半衰期可能不是算子固有属性而是序列属性。缓解：T4 换序验证，并报告顺序方差。
5. 本机无 GPU；评估为本地初筛（provisional），`evidence_gate = BLOCKED`。

---

## 8. 复现入口（服务器侧，待部署）

新增 `implementations-1129/methods/lineage/core.py`（代际算子、半衰期估计、平坦性正则）与 `methods/lineage/generation_loop.py`（外层代际链 + 一阶近似反传）；复用 `workspace/implementations/` 的 LoRA 与评分工具。冻结：fp32、$k=4$、$\gamma=0.7$、$\omega=1.0$、$\lambda=0.3$、$\mu=0.5$、seeds 1001/2002。