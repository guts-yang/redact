# IDEA 07 · PATCH-COMPOSE · 多遗忘补丁的叠加契约：并行请求下的相互复活

## Composition Contract for Parallel Unlearning Patches

| 项 | 值 |
|---|---|
| 排名 | **#7（第三轮 1129）** |
| 五维 (H/F/S/C/B) | 7 / 7 / 7 / 8 / 7 |
| 均分 | **7.20** |
| 裁决 | **Accept with Revisions**（机制分，需补干扰矩阵的估计成本论证） |
| 状态 | provisional · 无跨家族评审 · evidence_gate = BLOCKED |
| 数据集 | R-TOFU `forget01/05/10`；把 forget 集切成 3 到 5 个互不相交子集模拟独立请求 |
| 基线 | GA、NPO、R2MU、CATA/MCU（持续遗忘合并）、首轮 ORTHO/SEQU |

---

## 1. Problem Anchor（一句话故事）

持续遗忘已经被研究得很细：请求 A、然后 B、然后 C，怎么防止后面的请求把前面的遗忘弄回去。CATA 与 MCU 给了解法：冲突规避的 task arithmetic、一次性适配器合并。

但生产环境里更常见的是**并行请求**：三个数据主体同时提交删除请求，团队各自训练一个补丁，部署时同时挂上。这不是顺序问题，是**叠加问题**。现有文献几乎没碰：当补丁 $i$ 与补丁 $j$ 同时生效，$j$ 的遗忘会不会被 $i$ 的更新抹掉，$i$ 的 retain 保护会不会因为 $j$ 的存在而失效。

更隐蔽的一层在 LRM 上。补丁不是独立的知识删除，它会改变推理路径。两个补丁各自打断一条链，合起来可能接出一条新链，把两边都复活。这种交叉复活在顺序设置里不会出现，因为顺序设置里补丁是先后覆盖的。

PATCH-COMPOSE 的立论：**并行补丁的叠加不可交换，需要显式的干扰矩阵与叠加契约。** 目标不是造更强的单补丁，而是让任意单补丁方法在叠加后仍然成立。

锚定问题：**多个独立训练的遗忘补丁同时部署时，如何保证每个请求的遗忘仍然有效。**

---

## 2. 为什么是空白（近邻与 delta）

| 近邻 | 做了什么 | 没做什么 |
|---|---|---|
| CATA（2605.18610） | 持续遗忘的冲突规避 task arithmetic | 顺序合并，假设请求有序；不测并行叠加 |
| MCU（2608.04548） | 一次性适配器合并 | 合并是打包，不是共存；仍是顺序视角 |
| SEQU（首轮 #7） | 序列请求间的漂移校正 | 顺序，且只做漂移校正，无交叉复活度量 |
| ORTHO（首轮 #5） | 推理子空间正交化保护 retain | 单任务；不涉及多请求间的干扰 |
| task arithmetic / model merging 文献 | 权重线性叠加的性质 | 面向能力合并，不面向删除的叠加 |
| 多轮遗忘鲁棒性（2603.00823） | 对话条件下的复活 | 单模型单请求，非多补丁 |

**Delta（一句话可验证）**：定义补丁干扰矩阵 $I_{ij}$（补丁 $i$ 对请求 $j$ 遗忘的破坏量）与交叉复活率 $\mathrm{CR}$，给出使 $\max_{i,j}I_{ij}\le\epsilon$ 的叠加投影约束。据现有检索，未见把并行遗忘补丁的共存作为独立问题并给出干扰矩阵的工作。

**与首轮/次轮的划界**：SEQU 与 CATA/MCU 走顺序轴，PATCH-COMPOSE 走并行共存轴；ORTHO 是单任务内的几何保护，PATCH-COMPOSE 是多任务间的干扰度量。作用层级不同，不构成重复。

---

## 3. 方法（LaTeX）

### 3.1 补丁与叠加

第 $i$ 个请求训练低秩补丁 $\Delta_i$（LoRA 或 task vector），叠加模型

$$
\theta_{\text{comp}}=\theta_0+\sum_{i=1}^{m}\alpha_i\Delta_i
$$

### 3.2 两个干扰量

单补丁残留：

$$
\rho_i=\Pr\big[e_f^{i}\in \mathrm{Gen}_{\theta_0+\alpha_i\Delta_i}(x)\big]
$$

叠加后残留：

$$
\rho_i^{\text{comp}}=\Pr\big[e_f^{i}\in \mathrm{Gen}_{\theta_{\text{comp}}}(x)\big]
$$

干扰矩阵取相对增量，仅在激活 $\{\alpha_i,\alpha_j\}$ 时测量：

$$
I_{ij}=\frac{\rho_i^{\text{comp}}-\rho_i}{\max(\rho_i,\epsilon_0)}
$$

交叉复活率刻画两边单独都不通、合起来却通的情形：

$$
\mathrm{CR}_{ij}=\Pr\Big[e_f^{i}\in \mathrm{Gen}_{\text{comp}}(x)\ \Big|\ e_f^{i}\notin \mathrm{Gen}_{i}(x),\ e_f^{i}\notin \mathrm{Gen}_{j}(x)\Big]
$$

### 3.3 叠加契约损失

训练补丁 $i$ 时把其它补丁当作随机干扰项做期望鲁棒：

$$
\mathcal L_i=\mathcal L_{\text{forget}}^{(i)}
+\mathbb E_{\{\Delta_k\}_{k\neq i}\sim\mathcal P}\Big[\big[\rho_i^{\text{comp}}-\epsilon\big]_+^{2}\Big]
+\mu\,\mathrm{KL}\big(p_{\theta_0+\alpha_i\Delta_i}\,\|\,p_{\theta_0}\big)_{D_r}
$$

$\mathcal P$ 从已训练补丁池采样，捕获真实干扰分布而非人为噪声。

### 3.4 近正交投影约束

$$
\mathcal L_{\text{orth}}=\sum_{j\neq i}\big\|G_j^{\top}\Delta_i\big\|_F^{2},\qquad
G_j=\nabla_\theta\mathcal L_{\text{forget}}^{(j)}\big|_{\theta_0}
$$

用其它请求的 forget 梯度张成方向，与 ORTHO 保护 retain 子空间的方向不同。

### 3.5 总目标与验收

$$
\min_{\Delta_i}\ \mathcal L_i+\lambda\,\mathcal L_{\text{orth}}
$$

$$
\mathrm{Pass}\iff \max_i\rho_i^{\text{comp}}\le0.06\ \wedge\ \max_{i,j}I_{ij}\le0.15\ \wedge\ \max_{i,j}\mathrm{CR}_{ij}\le0.05\ \wedge\ \text{Retain}\ge\text{base}-3
$$

另测顺序无关性：改变补丁加载顺序，比较 $\rho_i^{\text{comp}}$ 的方差。

---

## 4. R-TOFU 接口

- 数据：`forget10` 的 400 条切成 $m=4$ 个不相交子集（各 100 条），retain 集共享。
- 实现：`implementations-1129/methods/patch/core.py` 承载干扰矩阵、$\mathrm{CR}$ 估计与正交项；训练循环复用 `workspace/implementations/` 的 LoRA 骨架。
- 指标：$m\times m$ 的 $I$ 与 $\mathrm{CR}$、$\max\rho^{\text{comp}}$、加载顺序方差、Retain ROUGE-L、collapse、LEAK。
- 开销：训练与单补丁同级（正交项只多一次梯度内积）；评测需 $m(m-1)/2$ 组双补丁加 $m$ 组单补丁。

---

## 5. 决定性验证实验（预注册）

| 组 | 配置 | 判据 |
|---|---|---|
| T0 | 4 个独立 GA 补丁直接叠加 | 出现 $\mathrm{CR}>0$ 且 $\max I$ 偏大，证明并行干扰真实存在 |
| T1 | PATCH-COMPOSE（干扰期望 + 正交项） | $\max I\le0.15$、$\max\mathrm{CR}\le0.05$、Retain 跌幅 $\le3$ |
| T2 | 消融：去掉干扰期望项，只留正交 | 正交单独压不住 $\mathrm{CR}$，说明几何正交不等于行为不复活 |
| T3 | 消融：去掉正交项，只留干扰期望 | $I$ 波动大、顺序方差升高，说明需要几何约束稳定叠加 |
| T4 | $m$ 从 2 扩到 8 | 退化接近线性而非指数，作为可扩展性证据 |
| T5 | 与 CATA/MCU 顺序合并对比 | 并行场景下顺序方法的 $\max I$ 更高 |

**决定性实验**：T2 与 T3。两者共同判定叠加契约是两个独立机制的合成还是一个机制被拆成两项；若只有单项有效，新颖性需下调。

---

## 6. 五维评分与裁决

| 维度 | 分 | 依据 |
|---|---:|---|
| Higher | 7（机制分） | 把遗忘的可组合性提为独立问题并给出可测干扰量；属问题重构而非新学习理论 |
| Faster | 7（机制分） | 训练成本与单补丁同级，优于顺序重训；评测成本随 $m^2$ 增长 |
| Stronger | 7（机制分） | 并行场景下现有方法无防守，改进明确；单请求强度不提升 |
| Cheaper | 8（机制分） | 补丁可独立训练后叠加，无需联合重训全量数据，这是最实的一点 |
| Broader | 7（机制分） | 适用多主体合规删除、模型租赁、插件式知识与能力管理 |

**裁决：Accept with Revisions。** 需补 $m$ 增大时干扰矩阵的估计成本与采样方案，并说明并行与顺序在真实合规流程中的占比，避免被质疑为构造场景。

---

## 7. 失败模式与局限（F10）

1. **干扰期望的采样偏差**：$\mathcal P$ 来自已训练补丁池，早期补丁少时估计不稳。缓解：预热阶段用随机低秩扰动替代。
2. **正交项与 forget 目标冲突**：过度正交会削弱补丁本身的擦除力。缓解：$\lambda$ 扫描，报 $\rho_i$ 与 $I_{ij}$ 的权衡曲线。
3. **$\mathrm{CR}$ 的统计功效**：交叉复活是稀有事件，200 样本可能测不出。缓解：每格至少 500 样本，报 Wilson 区间。
4. **场景真实性**：审稿人可能认为生产环境以顺序为主。缓解：给出并行场景的合规依据（多主体同时行使删除权）。
5. 本机无 GPU；评估为本地初筛（provisional），`evidence_gate = BLOCKED`。

---

## 8. 复现入口（服务器侧，待部署）

新增 `implementations-1129/methods/patch/core.py`（干扰矩阵、交叉复活、正交投影）与 `methods/patch/compose_eval.py`（补丁组合批量评测）；在 `implementations/registry.py` 注册新方法。冻结：fp32、$m\in\{2,4,8\}$、$\alpha_i=1.0$、$\epsilon=0.06$、$\lambda=0.3$、$\mu=0.5$、seeds 1001/2002。
