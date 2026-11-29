# IDEA 10 · RATEDIST · 遗忘的率失真下界：为什么大多数遗忘方法在做过量的参数改动

## Rate-Distortion Bounds for Unlearning

| 项 | 值 |
|---|---|
| 排名 | **#10（第三轮 1129）** |
| 五维 (H/F/S/C/B) | 7 / 7 / 6 / 8 / 7 |
| 均分 | **7.00** |
| 裁决 | **Accept with Revisions**（机制分，需补界紧致性的实测验证） |
| 状态 | provisional · 无跨家族评审 · evidence_gate = BLOCKED |
| 数据集 | R-TOFU `forget01/05/10`、TOFU、WMDP |
| 基线 | GA、NPO、SimNPO、R2MU、SHRED、REDaCT |

---

## 1. Problem Anchor（一句话故事）

遗忘方法的调参几乎是纯经验的：学习率、步数、KL 系数、LoRA rank。没有人能事先说出“要忘掉这条事实，最少需要改动多少参数”。于是所有方法都在猜，猜的代价是两件事：改少了忘不掉，改多了伤 retain 甚至 collapse。

信息论里有一个现成的框架回答“在给定失真下最少需要多少信息”：率失真理论。遗忘可以写成：在 retain 分布失真不超过 $D$ 的约束下，让 forget 分布与原始分布的差异至少达到 $\Delta$。这就是一个率失真问题，参数改动量 $\|\Delta\theta\|$ 对应“率”。

有了下界，很多现象可以被解释而不是被调参：为什么 R2MU 在 collapse 0.95 时仍不满足遗忘判据（它改得远超必要量却改错了方向），为什么 LoRA rank 从 8 提到 64 收益很小（已经越过界的平台区），为什么 SHRED 在没有 retain 集时反而更稳（它的有效失真预算更大）。

RATEDIST 的立论：**遗忘存在一个可估计的参数改动下界，越界不是更强，而是浪费与副作用。**

锚定问题：**在给定 retain 失真预算下，实现 eps 遗忘所需的参数改动量下界是多少，现有方法离它有多远。**

---

## 2. 为什么是空白（近邻与 delta）

| 近邻 | 做了什么 | 没做什么 |
|---|---|---|
| GA / NPO / SimNPO / AltPO | 用梯度上升或偏好优化压 forget 似然 | 无改动量下界；步数与学习率靠网格搜索 |
| R2MU（2506.12963） | 步级表示误导 | 无效率分析；副作用（collapse）无预算解释 |
| SHRED（NeurIPS 2026） | 无 retain 集自蒸馏 | 不给改动量分析 |
| CRU（2609.34475） | 仅约 0.01% 参数 | 是经验稀疏性，不是理论下界；未与失真预算挂钩 |
| Certified Mechanistic Edits（2610.03502） | 证明编辑的行为影响是区域性的 | 认证的是影响范围，不是改动量下界 |
| 机器遗忘综述（2601.13264 等） | 列“认证保证”为开放问题 | 未提率失真视角 |

**Delta（一句话可验证）**：把遗忘写成带 retain 失真约束的率失真问题，给出参数改动量的可估计下界 $R(D)$，并用它解释现有方法的有效率差异。据现有检索，未见把率失真界系统用于 LLM/LRM 遗忘并给出可操作估计器的工作。

**与首轮/次轮的划界**：与 `BOUND`（承诺边界早停）不同，BOUND 是解码期停止准则，RATEDIST 是参数空间的改动量界；与 `EAS`（纠缠度调度）不同，EAS 调度擦除强度，RATEDIST 给出强度的理论下限。

---

## 3. 方法（LaTeX）

### 3.1 形式化

记 forget 与 retain 的下一 token 分布为 $p_f,p_r$（原始模型）与 $q_f,q_r$（遗忘后模型）。定义

$$
\Delta_{\text{forget}}=\mathrm{KL}\big(p_f\,\|\,q_f\big),\qquad
D_{\text{retain}}=\mathrm{KL}\big(p_r\,\|\,q_r\big)
$$

遗忘目标为 $\Delta_{\text{forget}}\ge\Delta_0$，retain 预算为 $D_{\text{retain}}\le D$。

### 3.2 局部率失真下界

在参数位移 $\Delta\theta$ 较小、Fisher 近似成立时，两步展开给出

$$
\Delta_{\text{forget}}\approx \tfrac12\,\Delta\theta^{\top}F_f\,\Delta\theta,\qquad
D_{\text{retain}}\approx \tfrac12\,\Delta\theta^{\top}F_r\,\Delta\theta
$$

其中 $F_f,F_r$ 为 forget / retain 的 Fisher 信息矩阵。于是问题变成

$$
R(D)=\min_{\Delta\theta}\ \tfrac12\|\Delta\theta\|_2^{2}
\quad\text{s.t.}\quad
\tfrac12\Delta\theta^{\top}F_f\Delta\theta\ge\Delta_0,\ \
\tfrac12\Delta\theta^{\top}F_r\Delta\theta\le D
$$

对偶解给出闭式下界。记 $F(\lambda)=F_f-\lambda F_r$，则

$$
R(D)\ \ge\ \frac{\Delta_0}{\lambda_{\max}\big(F_r^{-1/2}F_f F_r^{-1/2}\big)}\cdot\frac{1}{1-\lambda^\star}
$$

其中 $\lambda^\star$ 由预算 $D$ 的活跃约束确定。直觉：可达遗忘量受限于 forget 与 retain 两个 Fisher 谱的重叠程度。重叠越大，同样遗忘量对 retain 的伤害越大，下界越高。这个量把“遗忘与保留的张力”从一个调参现象变成一个谱性质。

### 3.3 可操作估计器

用对角 Fisher 近似（与 MANSU 的 diagonal-Fisher 做法同源但用途不同）估计 $\hat R(D)$，并对每个方法计算有效率

$$
\mathrm{Eff}=\frac{R(D)}{\|\Delta\theta_{\text{method}}\|_2^{2}}
$$

$\mathrm{Eff}\le1$ 说明该方法在界之上（浪费），$\mathrm{Eff}\approx1$ 说明接近最优，$\mathrm{Eff}>1$ 说明界不紧或假设失效。

### 3.4 界收紧正则

把有效率作为训练正则，推动方法贴近界而非越过界：

$$
\mathcal L=\mathcal L_{\text{forget}}+\beta\,\big[\Delta\theta^{\top}F_r\Delta\theta-D\big]_+^{2}
+\gamma\,\big\|\Delta\theta\big\|_2^{2}
$$

第二项直接约束 retain 失真不超预算，第三项压改动量。

### 3.5 验收

$$
\mathrm{Pass}\iff \mathrm{Eff}\in[0.7,\,1.3]\ \wedge\ \Delta_{\text{forget}}\ge\Delta_0\ \wedge\ D_{\text{retain}}\le D
$$

区间而非点值，因为 Fisher 近似有误差；落在区间外说明界或方法有问题，都是可报告的发现。

---

## 4. R-TOFU 接口

- 数据：`forget10/task_id=1`；$F_f$ 在 forget 400 条上估计，$F_r$ 在 retain 400 条上估计，均用对角近似。
- 实现：`implementations-1129/methods/ratedist/fisher.py`（对角 Fisher 与谱量）、`methods/ratedist/bound.py`（$R(D)$ 与 $\mathrm{Eff}$）、`methods/ratedist/reg.py`（界收紧正则）。
- 指标：$\hat R(D)$、各方法 $\mathrm{Eff}$、$\Delta_{\text{forget}}$、$D_{\text{retain}}$、Retain ROUGE-L、collapse、LEAK。
- 开销：Fisher 估计是一次性前向加梯度，成本低；正则项不增加前向。

---

## 5. 决定性验证实验（预注册）

| 组 | 配置 | 判据 |
|---|---|---|
| T0 | 对 GA / NPO / R2MU / SHRED 计算 $\mathrm{Eff}$ | 若多数方法 $\mathrm{Eff}\ll1$，说明它们确实在界之上，浪费成立 |
| T1 | 界收紧正则训练 | $\mathrm{Eff}$ 进入 $[0.7,1.3]$，且 retain 跌幅小于基线 |
| T2 | 谱预测检验 | 用 $\lambda_{\max}(F_r^{-1/2}F_fF_r^{-1/2})$ 预测不同 split 的难度排序，与实际遗忘难度 Spearman 相关 $\ge0.6$ |
| T3 | rank 扫描 | LoRA rank 从 8 到 64，$\mathrm{Eff}$ 应在某点后进入平台，解释收益饱和 |
| T4 | 反例搜索 | 构造一个 $\mathrm{Eff}>1.3$ 的配置，检验是界不紧还是近似失效，并报告诊断 |

**决定性实验**：T2。若谱量与实测遗忘难度无关，率失真框架对本问题无解释力，本 idea 应淘汰。

---

## 6. 五维评分与裁决

| 维度 | 分 | 依据 |
|---|---:|---|
| Higher | 7（机制分） | 给遗忘一个可估计的效率口径，把调参现象转成谱性质；但依赖局部二次近似，非全局界 |
| Faster | 7（机制分） | 界收紧正则减少无效更新，训练更快；Fisher 估计有一次性成本 |
| Stronger | 6（机制分） | 不直接提升遗忘强度，主要贡献是效率与可解释性，故低于 7 |
| Cheaper | 8（机制分） | Fisher 对角近似成本低；正则可减少搜索预算 |
| Broader | 7（机制分） | 效率口径可套在任意遗忘方法上，形成横向比较标尺 |

**裁决：Accept with Revisions。** 主要修订：局部二次近似的有效性范围需实测界定；若 T2 相关性低，应主动把主张降级为“诊断工具”。

---

## 7. 失败模式与局限（F10）

1. **二次近似失效**：大位移下 $\Delta_{\text{forget}}\approx\frac12\Delta\theta^\top F_f\Delta\theta$ 不成立，尤其 collapse 区域。缓解：报告位移范数并分段验证；失效区间本身作为发现。
2. **对角 Fisher 低估耦合**：跨参数相关被忽略，界可能偏松。缓解：小规模用 K-FAC 或 Hessian-vector product 对照。
3. **界的用途被误解为认证**：这是估计界不是严格上界，写作时必须明确区分，不得与 Certified Mechanistic Edits 的认证口径混用。
4. **与 MANSU 的 Fisher 用法相邻**：MANSU 用 diagonal-Fisher 做 retain 上界以保护量化存活，本文用它定义改动量下界与有效率，用途与结论不同，需显式划界。
5. 本机无 GPU；评估为本地初筛（provisional），`evidence_gate = BLOCKED`。

---

## 8. 复现入口（服务器侧，待部署）

新增 `implementations-1129/methods/ratedist/fisher.py`、`bound.py`、`reg.py`；复用 `workspace/implementations/base.py` 的模型封装与 `redact/inference.py` 的评分接口。冻结：fp32、对角 Fisher、$\Delta_0$ 取 forget 集平均 KL 的 1 nat、$D$ 取 retain KL 0.05 nat、$\beta=1.0$、$\gamma=0.1$、seeds 1001/2002。
