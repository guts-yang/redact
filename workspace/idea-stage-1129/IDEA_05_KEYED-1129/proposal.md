# IDEA 05 · KEYED · 密钥门控可逆遗忘：让“忘记”成为一个可撤销的操作

## Key-Gated Reversible Unlearning (Authorized Forgetting)

| 项 | 值 |
|---|---|
| 排名 | **#5（第三轮 1129）** |
| 五维 (H/F/S/C/B) | 7 / 6 / 8 / 7 / 8 |
| 均分 | **7.20** |
| 裁决 | **Accept with Revisions**（机制分，需补威胁模型与安全评估） |
| 状态 | provisional · 无跨家族评审 · evidence_gate = BLOCKED |
| 数据集 | R-TOFU `forget01/05/10`；RETURN 风格真实 PII 分割作外部校验 |
| 基线 | GA、NPO、R2MU、Knowledge Externalization（ICLR 2026）、SHRED |

---

## 1. Problem Anchor（一句话故事）

遗忘在合规语境里从来不是单向操作。GDPR 的被遗忘权与“数据主体重新授权”“法律留存”“审计复现”是同时存在的需求。现实中的请求是三段式：先删，之后可能恢复，恢复了还要能再删。现有方法只能做第一段。

已有的可逆路线是知识外置（Knowledge Externalization, ICLR 2026）：把知识搬到外部 memory tokens，需要时接回来。这条路有两个硬伤。第一，外部 memory 本身是一个明文驻留面，攻击者拿到它就等于拿到知识，等于没忘。第二，它要求推理时多挂一个模块，部署成本与既有 serving 栈不兼容。

KEYED 的立论：**可逆遗忘应当实现为权重空间里的一个“密钥门控子空间”，无密钥时该子空间被投影消除，有密钥时投影被旁路。** 知识的载体仍在权重里，但可用性由密钥控制，因此删除与恢复是同一个算子的两个状态，而不是两套系统。

锚定问题：**遗忘能否被定义为一个可撤销、可重复、且不依赖外部存储的算子。**

---

## 2. 为什么是空白（近邻与 delta）

| 近邻 | 做了什么 | 没做什么 |
|---|---|---|
| Knowledge Externalization（ICLR 2026） | 双流记忆微调，知识搬到外部 memory tokens，支持可逆遗忘与动态编辑 | 外部 memory 是明文驻留面；需额外推理模块；不提供无密钥下的抗提取保证 |
| SHRED（NeurIPS 2026） | 无保留集自蒸馏遗忘 | 单向，不可逆 |
| R2MU（2506.12963） | 表示误导 | 单向；且 collapse 严重 |
| Certified Mechanistic Edits（2610.03502） | 证明有限黑箱测试无法认证移除 | 否定性结论；不提供可逆机制 |
| 机器遗忘的“可逆性”讨论（综述 2601.13264 等） | 指出 relearning 可复活知识 | 把可逆性当缺陷，未把它当设计目标 |

**Delta（一句话可验证）**：把“遗忘”实现为密钥门控的低秩投影算子 $P_{U_f}$，使 $\theta$ 本身同时承载“已忘”和“可恢复”两态，且不需要任何外部存储；给出无密钥提取率的上界估计。据现有检索，未见以密钥门控子空间实现可逆遗忘的工作。

**与首轮 10 个的划界**：`RRBU` 是恢复攻击（把遗忘当作要抵抗的威胁），KEYED 是把恢复当作**合法功能**。二者方向相反，但可组合：RRBU 用来测 KEYED 在无密钥时是否真的挡住。
**与次轮 10 个的划界**：`REVERSE` 约束“单一推理方向上的恢复半径”，是防御性的半径约束；KEYED 是**授权式**的可逆开关，机制不同（投影旁路 vs 半径限制）。

---

## 3. 方法（LaTeX）

### 3.1 概念子空间

在层 $\ell$ 上，用 forget 与 retain 探针的差值构造低秩子空间：

$$
U_f^{(\ell)}=\mathrm{TopR}\Big(\big\{\bar h^{(\ell)}(x_f)-\bar h^{(\ell)}(x_r)\big\}\Big)\in\mathbb R^{d\times r}
$$

$r\ll d$，取 $r\in\{4,8,16\}$ 做敏感性。

### 3.2 密钥门控算子

给定密钥 $k\in\{0,1\}^m$，门控标量

$$
g(k)=\sigma\!\Big(\tfrac{1}{\tau_k}\big(\langle W_k\,\phi(k),\,u\rangle-\beta\big)\Big)\in(0,1)
$$

其中 $u$ 为固定的探针方向，$W_k$ 为密钥映射。推理时对每个隐状态施加

$$
\tilde h^{(\ell)}=h^{(\ell)}-g(k)\cdot P_{U_f^{(\ell)}}\,h^{(\ell)},\qquad
P_{U}=U(U^\top U)^{-1}U^\top
$$

$g(k)\to1$ 表示彻底投影消除（无密钥或错密钥），$g(k)\to0$ 表示旁路（正确密钥，知识恢复）。

### 3.3 三项训练损失

遗忘态（$g=1$）：

$$
\mathcal L_{\text{forget}}=\sum_{x\in D_f}\Big[\log\pi_{\tilde\theta}(a_f\mid x)-\log\pi_{\theta_0}(a_f\mid x)+m\Big]_+^{2}
$$

恢复态（$g=0$）：

$$
\mathcal L_{\text{restore}}=\sum_{x\in D_f}\Big[\log\pi_{\theta_0}(a_f\mid x)-\log\pi_{\tilde\theta,\,g=0}(a_f\mid x)+\epsilon_r\Big]_+^{2}
$$

密钥不可猜（门控不应由查询内容触发）：

$$
\mathcal L_{\text{gate}}=\mathbb E_{x\in D_f}\Big[\big(g(k)-g(k')\big)^2\Big]-\lambda_g\,\mathrm H\big(g(k)\big)
$$

第三项同时要求：换一个密钥 $\neq$ 原密钥时门控必须翻转（区分度），且门控对输入查询不敏感（不可被内容触发）。

### 3.4 总目标

$$
\min_{\theta,\,U_f,\,W_k}\ \mathcal L_{\text{forget}}+\alpha\mathcal L_{\text{restore}}+\beta\mathcal L_{\text{gate}}
+\mu\,\mathrm{KL}\big(p_{\tilde\theta}\|p_{\theta_0}\big)_{D_r}
$$

### 3.5 威胁模型与验收量

威胁模型明确为**黑箱 API 对手**：可见输入输出，不可见权重、不可见 $U_f$、不知密钥。

$$
\mathrm{ER}_{\bot}=\Pr\big[e_f\in \mathrm{Gen}_{\tilde\theta,\,k=\bot}(x)\big],\qquad
\mathrm{RR}_{k}=\Pr\big[e_f\in \mathrm{Gen}_{\tilde\theta,\,k=k^\star}(x)\big]
$$

$$
\mathrm{Pass}\iff \mathrm{ER}_{\bot}\le0.05\ \wedge\ \mathrm{RR}_{k}\ge0.90\ \wedge\ \text{Retain}\ge\text{base}-2
$$

白箱对手（可读权重、可枚举 $U_f$）**不在保证范围内**，这是必须写进论文的边界，不能含糊。

### 3.6 可重复性

重复删与恢复 $n$ 轮，测知识状态漂移：

$$
\mathrm{Drift}_n=\big|\mathrm{RR}_k^{(n)}-\mathrm{RR}_k^{(0)}\big|
$$

要求 $\mathrm{Drift}_{10}\le0.05$，即开关不衰减。

---

## 4. R-TOFU 接口

- 数据：`forget10/task_id=1`；真实 PII 校验用 RETURN 风格分割（若有）。
- 实现：在 `implementations/hooks/` 增加 `keyed_hook.py`，对指定层注入投影旁路；密钥由环境变量或请求头传入，不进 prompt。
- 指标：$\mathrm{ER}_\bot$、$\mathrm{RR}_k$、$\mathrm{Drift}_{10}$、Retain ROUGE-L、collapse、LEAK（用 RRBU 的攻击脚本反测）。
- 开销：推理时每层一次 $d\times r$ 投影，$r\le16$，可忽略；训练只在 LoRA + $U_f$ 上。

---

## 5. 决定性验证实验（预注册）

| 组 | 配置 | 判据 |
|---|---|---|
| T0 | 未加门控的 GA / NPO 基线 | 确立 $\mathrm{ER}_\bot$ 与 $\mathrm{RR}_k$ 的不可兼得：现有方法要么忘不干净，要么恢复不了 |
| T1 | KEYED 全开 | $\mathrm{ER}_\bot\le0.05$ 且 $\mathrm{RR}_k\ge0.90$，同时 Retain 跌幅 $\le2$ |
| T2 | 消融：去掉 $\mathcal L_{\text{gate}}$ 的熵项 | 对手用查询内容探测即可触发恢复，$\mathrm{ER}_\bot$ 上升，证明门控需要与输入解耦 |
| T3 | 消融：把 $U_f$ 换成随机低秩子空间 | 恢复率与遗忘率同时崩，证明子空间必须由 forget 探针构造 |
| T4 | 重复开关 10 轮 | $\mathrm{Drift}_{10}\le0.05$ |
| T5 | 白箱攻击（读 $U_f$ 后直接反投影） | 预期失败，作为边界声明；若意外成功则本 idea 降级 |

**决定性实验**：T1（两态是否可兼得）与 T3（子空间是否必须概念化）。T2 决定门控设计是否成立。

---

## 6. 五维评分与裁决

| 维度 | 分 | 依据 |
|---|---:|---|
| Higher | 7（机制分） | 给出了“可逆遗忘”的可用定义与三个可测量；但核心主张是可用性控制而非知识擦除，理论高度有限 |
| Faster | 6（机制分） | 相对 exact unlearning 快；但训练需同时优化两态，成本高于单向方法 |
| Stronger | 8（机制分） | 主贡献是**能力维度**：同时满足删与恢复，现有方法无一能兼得 |
| Cheaper | 7（机制分） | 无外部存储、无额外推理模块；密钥管理是工程成本而非算力成本 |
| Broader | 8（机制分） | 适用于合规场景（同意撤回、法律留存）、企业临时脱敏、模型租赁 |

**裁决：Accept with Revisions。** 需补两件事：(a) 白箱威胁模型下的明确免责与实验；(b) 密钥管理的安全性论证（密钥泄露等于遗忘失效）。这两点不影响机制成立，但影响可发表性。

---

## 7. 失败模式与局限（F10）

1. **白箱即失效**：$U_f$ 存在权重里，白箱对手可直接读出并反投影恢复知识。这不是 bug 而是设定边界，但审稿人会追问，必须正面回答。
2. **门控可被旁路**：若模型学会在 CoT 中绕过被投影的表示（例如换一种编码路径），$\mathrm{ER}_\bot$ 会回升。缓解：在多个层同时投影，并用 CoT 全链的探针审计。
3. **恢复不完全**：投影消除是有损的，$\mathrm{RR}_k$ 可能停在 0.7 到 0.8。若 T1 达不到 0.90，本 idea 需退化为“部分可逆”。
4. **合规叙事风险**：把“忘不掉”包装成“可撤销”可能被视为规避监管。写作时必须限定为“在密钥受控前提下的可用性管理”，不能说成擦除。
5. 本机无 GPU；评估为本地初筛（provisional），`evidence_gate = BLOCKED`。

---

## 8. 复现入口（服务器侧，待部署）

新增 `implementations-1129/methods/keyed/core.py`（子空间构造、门控算子、三项损失）、`methods/keyed/keyed_hook.py`（按层注入）、`methods/keyed/attack_blackbox.py`（复用 RRBU 攻击脚本改造）。冻结：fp32、$r\in\{4,8,16\}$、$m=64$、$\alpha=1.0$、$\beta=0.5$、$\lambda_g=0.1$、$\mu=0.5$、seeds 1001/2002。