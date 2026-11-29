# IDEA 09 · MINIMAL · 最小充分 forget 集：把遗忘集当成可求解的集合覆盖问题

## Minimal Sufficient Forget-Set Selection

| 项 | 值 |
|---|---|
| 排名 | **#9（第三轮 1129）** |
| 五维 (H/F/S/C/B) | 7 / 7 / 7 / 8 / 6 |
| 均分 | **7.00** |
| 裁决 | **Accept with Revisions**（机制分，需补充分性的可验证性） |
| 状态 | provisional · 无跨家族评审 · evidence_gate = BLOCKED |
| 数据集 | R-TOFU `forget01/05/10`、TOFU、WMDP |
| 基线 | GA、NPO、SHRED、CiPO、首轮 EAS/CSDA |

---

## 1. Problem Anchor（一句话故事）

所有遗忘方法都接受一个前提：forget 集是**给定的**。数据主体提交删除请求，运营方把它落成一批样本，方法在这批样本上做梯度上升或偏好优化。

但 forget 集几乎总是过大或过小。一个数据主体要求“忘掉我的个人档案”，落到样本层面是 400 条 QA，而模型真正记住的可能只有 30 条。剩下 370 条是冗余的，甚至有害：它们承载与 retain 集共享的语言结构，对它们做梯度上升会顺带损伤通用能力。这正是 GA/NPO 一压 forget 就掉 retain 的原因。

反过来，forget 集也可能过小。只标注“作者 A 生于城市 B”这一条，模型可能通过“A 曾在 B 大学就读”这条未标注事实继续把答案推出来。

MINIMAL 的立论：**forget 集不是输入，是决策变量。** 遗忘的第一步不是选方法，而是求解最小充分子集：足够小以保护 retain，足够大以让闭包全部失效。

锚定问题：**在给定删除意图的前提下，哪个样本子集是遗忘的充分必要条件。**

---

## 2. 为什么是空白（近邻与 delta）

| 近邻 | 做了什么 | 没做什么 |
|---|---|---|
| SHRED（NeurIPS 2026） | 去掉 **retain 集**需求，用高惊异度 token 加自蒸馏 | 解决“没有 retain 集”，不是“forget 集该多大”；forget 集照单全收 |
| MAGE（2604.13777） | 最小锚点加记忆图自生成 corpus-free 监督 | 锚点是**生成监督**的最小单元，不是 forget 集的最小充分子集 |
| CiPO（ACL 2026） | 反事实 CoT 加迭代 SimPO | 需要完整 forget 集来造反事实对 |
| EAS（首轮 #2） | 按纠缠度调度擦除强度 | 调度强度，不调度子集 |
| CSDA（首轮 #1） | 步级因果承重定位 | 定位在**轨迹内部**，不在**样本之间** |
| influence function / data attribution 文献 | 单样本对损失影响的估计 | 未用于遗忘集选择，也未与闭包充分性联合 |

**Delta（一句话可验证）**：把 forget 集选择形式化为带闭包充分性约束的最小基数子集问题，用影响函数近似充分性、用贪心次模近似求解，并给出“选中子集是否充分”的可测判据。据现有检索，未见将数据归因用于 LRM 遗忘集最小化的训练闭环。

**与首轮/次轮的划界**：CSDA 在一条轨迹内部选承重步，MINIMAL 在样本集合上选承重样本；EAS 决定“用多大力”，MINIMAL 决定“对谁用力”。作用层级不同。

---

## 3. 方法（LaTeX）

### 3.1 问题形式

给定候选池 $D_f$ 与闭包判据：

$$
S^\star=\arg\min_{S\subseteq D_f}|S|\quad\text{s.t.}\quad \max_{q\in\mathrm{Cl}(D_f)}\pi_{\theta_S}(a_q\mid q)\le\epsilon
$$

其中 $\theta_S$ 是在 $S$ 上执行遗忘算子后的模型，$\mathrm{Cl}(D_f)$ 为闭包（直接事实、改写、蕴含中间引理、多跳链、同答案集合）。这是基数最小化加非线性约束的组合问题。

### 3.2 充分性的可算代理

用影响函数把“删掉 $x$ 对闭包残余的贡献”线性化：

$$
\mathcal I(x)=\sum_{q\in\mathrm{Cl}(D_f)}\left(\frac{\partial\,\pi_\theta(a_q\mid q)}{\partial\,\theta}\right)^{\top}H^{-1}\nabla_\theta\ell(x)
$$

用对角 Fisher 近似 $H$，得到可算的 $\hat{\mathcal I}(x)$。定义覆盖度

$$
\mathrm{Cov}(S)=\sum_{q\in\mathrm{Cl}(D_f)}\Big(1-\exp\big(-\eta\sum_{x\in S}\hat{\mathcal I}(x)_q\big)\Big)
$$

$\mathrm{Cov}$ 对 $S$ 单调次模，贪心可得 $1-1/e$ 近似。

### 3.3 贪心求解

$$
S_{k+1}=S_k\cup\Big\{\arg\max_{x\in D_f\setminus S_k}\big[\mathrm{Cov}(S_k\cup\{x\})-\mathrm{Cov}(S_k)\big]-\lambda\,c(x)\Big\}
$$

$c(x)$ 是该样本对 retain 的估计损伤（同样用影响函数），$\lambda$ 控制“省样本”与“保 retain”的权衡。停止条件 $\mathrm{Cov}(S_k)\ge1-\delta$。

### 3.4 在选中子集上做遗忘

$$
\theta_{S^\star}=\mathcal U\big(\theta_0;\,S^\star\big)
$$

$\mathcal U$ 可为 GA、NPO 或偏好优化。MINIMAL 是选集层，不是新损失，因此即插即用。

### 3.5 验收

$$
\mathrm{Pass}\iff \frac{|S^\star|}{|D_f|}\le0.25\ \wedge\ \max_{q\in\mathrm{Cl}}\pi_{\theta_{S^\star}}(a_q\mid q)\le0.06\ \wedge\ \text{Retain}\ge\text{base}-1.5
$$

---

## 4. R-TOFU 接口

- 数据：`forget10/task_id=1` 的 400 条为 $D_f$；闭包用 2 跳采样构造，若不可得则退化为改写加同答案集合。
- 实现：`implementations-1129/methods/minimal/core.py`（影响函数、贪心、停止准则）与 `methods/minimal/select.py`（输出 $S^\star$ 清单）。
- 指标：压缩比 $|S^\star|/|D_f|$、闭包最大残余似然、Retain ROUGE-L、collapse、LEAK，以及全量对子集对照。
- 开销：影响函数需每样本一次梯度，$|D_f|=400$ 可接受；贪心轮数与 $|S^\star|$ 同阶。

---

## 5. 决定性验证实验（预注册）

| 组 | 配置 | 判据 |
|---|---|---|
| T0 | 全量 $D_f$ 上做 NPO | 建立过忘基线：retain 掉得多而闭包早已失效 |
| T1 | MINIMAL 选子集加同一 NPO | 压缩比 $\le0.25$、闭包残余 $\le0.06$、retain 跌幅 $\le1.5$ |
| T2 | 消融：随机选同样大小的子集 | 闭包残余显著高于 T1，证明不是“少训一点” |
| T3 | 消融：$\lambda=0$ | 选出高损伤样本，retain 掉得多 |
| T4 | 规模扫描 $|D_f|\in\{100,400,1600\}$ | 压缩比随规模下降或持平 |
| T5 | 人工判定 $S^\star$ 是否含承重样本 | 命中率 $\ge0.8$ |

**决定性实验**：T2。若随机子集与 $S^\star$ 效果相同，说明冗余来自“少训”而非“选对”，核心机制被驳倒。

---

## 6. 五维评分与裁决

| 维度 | 分 | 依据 |
|---|---:|---|
| Higher | 7（机制分） | 把遗忘集从输入改为决策变量，是问题重述层面的贡献；但依赖影响函数近似，理论保证弱 |
| Faster | 7（机制分） | 训练量随 $|S^\star|$ 下降；选集阶段有一次性梯度成本 |
| Stronger | 7（机制分） | retain 保护是明确收益；充分性仍依赖代理指标 |
| Cheaper | 8（机制分） | 几乎零额外数据成本，算力成本低，可套在任意遗忘算子上 |
| Broader | 6（机制分） | 思路通用，但强依赖可得闭包与影响函数估计，黑箱模型受限 |

**裁决：Accept with Revisions。** 需补：(a) 影响函数在非凸深网上的可靠性论证；(b) 闭包充分性的独立验证，不能只用 $\mathrm{Cov}$ 自证。

---

## 7. 失败模式与局限（F10）

1. **对角 Fisher 失真**：非凸深网下排序可能出错。缓解：T5 人工校验做外部锚定，小规模用精确 Hessian-vector product 对照。
2. **闭包循环定义**：$\mathrm{Cl}$ 由模型自己采样得到，模型变了闭包也变。缓解：闭包在 $\theta_0$ 上冻结一次，全程复用。
3. **选集后遗忘不足**：子集太小导致闭包未全失效。缓解：停止条件同时用 $\mathrm{Cov}$ 下界与 T1 实测双门。
4. **与 SHRED 定位混淆**：需明确 SHRED 省 retain 集，MINIMAL 省 forget 集，两者可叠加。
5. 本机无 GPU；评估为本地初筛（provisional），`evidence_gate = BLOCKED`。

---

## 8. 复现入口（服务器侧，待部署）

新增 `implementations-1129/methods/minimal/core.py`（影响函数、贪心、停止准则）与 `methods/minimal/select.py`；在 `implementations/registry.py` 接入既有遗忘算子。冻结：fp32、$\eta=1.0$、$\delta=0.05$、$\lambda=0.5$、seeds 1001/2002。
