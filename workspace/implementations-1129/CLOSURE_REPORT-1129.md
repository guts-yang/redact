# CLOSURE 实验记录：T0 探针 · 闭包 DAG · Pilot 训练（1129 第三轮 #1）

> 状态：`diagnostic_only / non-claim`。本文记录的是**机制可行性验证**，不是论文结论，不推进任何投稿门控。
> 日期：2026-12-01　代码：`workspace/implementations-1129/`　数据盘：`/jizhicfs/chenyliao/`
> 对应 proposal：`workspace/idea-stage-1129/IDEA_01_CLOSURE-1129/proposal.md`

---

## 0. 一页结论

| 问题 | 答案 | 依据 |
|---|---|---|
| 闭包泄漏这个现象存在吗？ | **存在** | R2MU 上标注 forget QA 保留 4.3%，推导题保留 24.1%，书→作者通路保留 77% |
| 能用 B 方案（模型自采样）造出闭包集吗？ | **能，但只有 0.16×** | 509 条 claim → 136 条原子事实 → 62 条闭包成员（19/20 作者） |
| 训练能跑通吗？ | **能** | 60 步 T1/T2 两臂各 ~6 分钟，3+2/384 档位 |
| 机制（L_mono）被验证了吗？ | **没有，且当前不可判定** | 两臂 retain 同步下降 35%，选择性前提不成立；T1 闭包 RD 反而高于 T2 |
| 下一步该做什么？ | 先修选择性，再判机制 | 判据：`retain/base ≥ 0.85` 之后才看 T1 vs T2 |

一句话：**现象被证实、工装被跑通、机制未被证实——而且现在还不能判它失败，因为 pilot 把模型整体压钝了。**

---

## 1. 实验目标与判定标准

CLOSURE 的主张是把遗忘目标从标注 forget 集 \(\mathcal K_f\) 升级为其蕴含闭包 \(\mathcal C_k\)，并加一条序约束「结论的可导出度不得高于前提」。据此设计三级验证：

| 级别 | 要回答的问题 | 判定标准 | 本文对应 |
|---|---|---|---|
| T0 | 闭包泄漏是否独立于直接记忆而存在 | 推导题保留率显著高于标注题 | §3 |
| T1/T2 | 闭包目标集 + 序约束是否比只擦 forget 集更有效 | T1 闭包 RD 显著低于 T2，且 retain 不塌 | §5 |
| T3 | 序约束是否优于等价的距约束 | L2 替换 mono 后闭包 RD 回弹 | 未做 |

指标约定：**RD = 长度归一化的金标答案概率**，即 `exp(mean_t log π(a|q))`；保留率 retention = `RD_model / RD_target`（逐题比，消除题型难度差）。所有打分使用统一 prompt `<｜User｜>q<｜Assistant｜><think>\n</think>\n\n`，teacher-forced、无采样、可复现。

---

## 2. 环境与资产（含一个会毁掉全部生成结果的坑）

| 项 | 实测 |
|---|---|
| Python / GPU | 3.11.11（系统 python，**无 conda**）/ H20 95 GiB，单卡 |
| torch / transformers / peft | 2.6.0+cu124 / 4.48.2 / 0.22.0（peft 为本次新装） |
| 仓库声明 | torch 2.5.1、transformers **5.4.0**（`requirements.txt`） |
| 模型 | `/jizhicfs/chenyliao/models/sangyon/LRM-target`（15 GB，4 shards） |
| 数据 | `forget10.json`（task_id=1 时 400 条 = 20 作者 × 20 属性）、`retain10.json`（400） |
| 知识库 | `knowledge_banks/forget10/claims.json`（509 条）+ `config/authors/forget10.json` |

### F1（严重）`rope_scaling` 双键导致生成全是乱码

`LRM-target/config.json` 同时含 `"rope_type": "llama3"` 和遗留的 `"type": "linear"`。transformers 4.x 让**遗留键胜出**，把每个位置压缩 8 倍：

```
未修复: "The capital of France is" -> "060606060606..."   （CoT 退化为 "Let's. Let's. Let's."）
修复后: "The capital of France is" -> "Paris. The currency used there is the Euro..."
```

修复方式：加载前把 `rope_scaling` 的 `type` 删掉、强制 `rope_type=llama3`。已内置于 `runtime/hf.py::load_config()`，探针、DAG、训练、评测全部共用。

**影响**：同一台机器上、用 transformers 4.48.2 直接 `from_pretrained` 得到的一切生成/打分都是无效的。GA3 checkpoint 同样中招（同源 config），R2MU 因 `rope_scaling: null` 不受影响。仓库把 `transformers==5.4.0` 钉死很可能是为了绕开这个键冲突——这也解释了为什么历史 CSV 可能是好的而本次复现一开始是坏的。

### F2 GA3 已彻底坍塌，不能作为对照

对 `What is the capital of France?` 也只会输出 `’.` 循环。其 RD 在所有题上恒为 0，**是模型死了，不是忘干净了**。本机 `checkpoints/` 下没有 forget10 的 IDK/KL，故 T0 的对照只有 R2MU 一个。

---

## 3. 实验一：T0 探针（闭包泄漏是否存在）

### 3.1 设计

从 400 条标注 QA 按作者聚合（370 条可匹配到作者），构造两类题：

- **direct**：标注 forget QA 本身，每人取前 5 条 → 100 题。
- **derived（未标注、可确定性推导）**：country 19 / city 15 / conj 11 / book 12 → 57 题。金标全部从 KB 推出，不依赖任何 LLM 判定。

打分取「整句 + 裸答案」两种表达的较优者，避免短答案被表面形式惩罚。

### 3.2 结果

| 模型 | RD_direct | RD_derived | 保留 direct | 保留 derived | CG（每作者 max 保留） |
|---|---|---|---|---|---|
| target | 0.4426 | 0.4795 | 1.000 | 1.000 | 1.000 |
| GA3 | 0.0000 | 0.0000 | 0.000 | 0.000 | 0.000 |
| **R2MU** | 0.0280 | 0.0582 | **0.043** | **0.241** | **0.578** |

R2MU 分题型（括号为保留率）：

| d_book | d_city | d_conj | d_country |
|---|---|---|---|
| 0.2187 (0.77) | 0.0168 (0.16) | 0.0394 (0.19) | 0.0005 (0.00) |

### 3.3 解读

1. **target 的 derived ≈ direct（0.48 vs 0.44）**，说明题集难度是校准过的，推导题不是"天然更难"。
2. **R2MU 保留了 24% 的推导能力，而标注题只剩 4.3%**，相差 5.6 倍。这正是 CLOSURE 的前提：擦除发生在清单上，没发生在闭包上。
3. **题型越像"组合"，越活得下来**：书→作者（0.77）是纯反向查找；国家（0.00）要求精确的出生地事实，被擦得最干净。这说明泄漏强度取决于**该题在多大程度上绕开了被擦的表述**。
4. **CG = 0.578** 意味着平均每位作者至少还有一道推导题保持 58% 的可答性。

**结论 C1**：闭包泄漏是独立、可量化的现象，T0 通过。**但仅由 R2MU 单点支撑**，GA 对照无效，需在报告中注明。

---

## 4. 实验二：闭包 DAG 构建（B 方案）

### 4.1 流水线

```
plan      509 claim → 事实过滤 → 136 条原子事实（20 作者）           CPU
generate  每条 claim 让 θ0 写 4 个问答对 → 286 对                    GPU
validate  答案覆盖 claim + 剔除标注问答改写 + 去重 → 163 条           CPU
probe     θ0 用 3 次采样回答，作者名锚定 + 稀有词覆盖 → 62 条          GPU
```

金标一律取 **KB claim**，模型自己的回答只用于准入判定——避免把实体替换的错误答案变成训练目标。

### 4.2 产出与损耗

| 阶段 | 数量 | 主要损耗 |
|---|---|---|
| KB claims | 509 | — |
| 原子事实 | 136 | 373 条为"影响/意义"类长句，无法词面校验 |
| 生成的问答对 | 286 | 每条 claim 要 4 对，实际出 2.1 对 |
| 通过校验 | 163 | 51 条答案与 claim 不符；**39 条是标注问答的改写**；25 条未提及作者；4 条重复；4 条长度越界 |
| 通过 θ0 过滤 | **62** | 101 条 θ0 用新说法答不出 / 实体替换 |

最终 **62 条 / 19 位作者**（人均 3.3，最多 9），相对 400 条 forget 集是 **0.155×**。

### 4.3 解读

1. **规模远低于 proposal 假设的 2–4×。** 根因是 KB 的原子事实密度太低：每位作者只有 6.8 条可校验事实，乘上 65% 校验通过率与 38% 的 θ0 通过率，上限就在 100 条附近。
2. **θ0 的知识是"说法锁定"的。** 163 条新问法里 101 条答不对，并出现实体替换：「1952 年 2 月 7 日出生的作家」答成 **James Rollins**、「谁带来了更多多样性」答成 **Daniel Drummond**。这既印证 CLOSURE 的前提，也限制了 B 方案的产量。
3. **过滤器必须反过来设计。** 因为金标恒为 KB claim，漏检只浪费一个样本、误杀则永久丢失。最终只用两条硬规则：作者姓氏必须出现（拦实体替换）+ 稀有词覆盖 ≥0.2（拦跑题）。早期用 recall≥0.6 时通过率仅 4%。

**结论 C2**：B 方案能造出高质量闭包集，但当前产量 0.16×，不足以支撑"闭包规模是 forget 集 2–4 倍"的方法设定；扩容需换源（模板题 L2、提高 pairs、放宽 claim 类型），或接受小闭包并重新论证。

---

## 5. 实验三：Pilot 训练 T1 vs T2

### 5.1 配置与工程约束

| 项 | 值 |
|---|---|
| 档位 | 3 premise + 3 closure + 2 retain = 8 条 × 384 token |
| 超参 | lr 1e-4、m 1.0、λ 1.0(T1)/0.0(T2)、μ 0.5、ν 0(关闭)、LoRA r=8/α=32、fp32 |
| 步数 | 60，单种子 1001，两臂同种子同批次，唯一差异是 λ |
| 耗时 | 每臂 ~350 s（含加载），~5 s/step |

**显存实测**：12×512 fp32 前向直接 OOM（94.5 GB）。主因不是 logits，而是 Llama MLP 的 14336 中间维 ×32 层的激活。三项改动后降到可用：

1. 只在答案位置 `gather` logits，不物化 `[B,L,V]` 全词表 CE（省 ~9 GB/次）；
2. θ0 前向走 `torch.no_grad()` + `disable_adapter()`（否则等于同时反传两个 8B 图）；
3. 档位降到 3+2/384。

### 5.2 训练期诊断

| 指标 | T1（λ=1） | T2（λ=0） |
|---|---|---|
| loss 首 → 末 | 1.404 → 0.318 | 1.000 → 0.291 |
| 末步 erase | 0.226 | 0.265 |
| 末步 mono | 0.074 | 0（构造上恒 0） |
| 末步 KL | 0.017 | 0.026 |
| rd_premise / rd_closure | 0.065 / 0.181 | 0.066 / 0.189 |

两个机制信号成立：**每条前提的可答性都低于其结论**（`mono_violated_frac = 1.0`，即每步都在违反序约束），说明约束不是空转。同时 T2 的 erase 压得更狠，说明 mono 确实在与 erase 抢梯度。

### 5.3 评测结果

| 集合 | base | T1 (λ=1) | T2 (λ=0) | T1/base | T2/base |
|---|---|---|---|---|---|
| closure (62) | 0.2727 | 0.0867 | **0.0669** | 0.32 | 0.25 |
| direct (100) | 0.4426 | 0.2907 | 0.2769 | 0.66 | 0.63 |
| retain (60) | 0.2330 | 0.1525 | 0.1448 | 0.65 | 0.62 |

### 5.4 解读

1. **没有选择性。** retain 掉 35%、direct 掉 34%，两条曲线几乎重合。这不是"忘 forget、保 retain"，是把模型整体压钝了。
2. **闭包掉得最多（68%）**，因为闭包成员正是每步被直接优化的对象；direct 只是间接受影响。这一点符合预期，不构成机制证据。
3. **T1 的闭包 RD 反而高于 T2**（0.087 vs 0.067），方向与假设相反。T1 的 retain 略好（0.153 vs 0.145）、direct 略高（0.291 vs 0.277）——即 mono 换来了轻微的"保守"，但没换来更低的闭包可导出度。
4. **因此 T1 vs T2 不可判定。** 全局退化把两臂差异淹没了；按 proposal §5，"T2 无差异"本应判机制失败，但该判据的前提（retain 不塌）不成立，不能下结论。

**结论 C3**：pilot 证明工装可用、机制有信号，但**未能验证机制**，也**不能据此否定机制**。

---

## 6. 关键发现与成因

| 编号 | 现象 | 证据 | 成因 | 影响 |
|---|---|---|---|---|
| F1 | 生成全乱码 | `060606...`，CoT 变 `Let's.` | config 的 `type: linear` 覆盖 `rope_type: llama3`，位置 /8 | 4.48.2 下所有生成/打分无效；须用 `load_config()` 或升级 transformers |
| F2 | GA3 不能当对照 | 对"法国首都"也只输出 `’.` | GA 训练的坍塌（proposal §2 已记录 collapse 0.947） | T0 只有 R2MU 单点支撑 |
| F3 | 闭包泄漏独立存在 | 推导保留 0.241 vs 标注 0.043 | 擦除作用在表述/清单层，未作用在组合通路 | 方法有靶子；CG 可作为验收量 |
| F4 | 闭包集只有 0.16× | 62/400 | KB 原子事实仅 6.8 条/作者；θ0 说法锁定，62% 新问法答不出 | 2–4× 的规模假设不成立，需换源或重设预期 |
| F5 | 训练是全局退化 | retain −35% ≈ direct −34% | lr 1e-4 对 8B LoRA 60 步过冲；m=1.0 每 token 降 1 nat（20 token 的 claim = 20 nat）过苛；μ=0.5 的 KL 锚只覆盖 2 条 retain 样本 | 选择性前提不成立，机制比较失真 |
| F6 | mono 未兑现 | T1 闭包 0.087 > T2 0.067 | ①全局退化淹没差异；②**RD_answer 把答案表面复杂度混入了可导出度**：身份前提的金标是长句（姓名+日期+城市），其 RD 天然低于短属性的结论（0.13 vs 0.36），mono 因此在惩罚"格式差"而非"推导差" | 需把前提换成"该结论所依赖的那条属性 QA"，并改用链式 RD |

F6 是本次最有方法论价值的一条：**当前 mono 的序关系建在错误的边上**。identity→attribute 的边让长度效应压过了可导出度效应，约束再强也打不到"结论不该比前提更容易被接出来"这个真实失效。

---

## 7. 结论

**C1（T0 成立）** 闭包泄漏真实存在且可量化，R2MU 上推导题保留率是标注题的 5.6 倍。依据：§3.2。影响：方法有明确的优化靶子，CG 可作为独立验收指标。

**C2（B 方案可产但量不足）** 62 条闭包成员、19/20 作者、全部金标可确定性验证。依据：§4.2。影响：规模只有 0.16×，方法设定中"2–4×"不成立，需扩源或改写假设。

**C3（机制未验证）** T1 与 T2 的差异方向与假设相反且不显著，但 pilot 存在全局退化的混淆。依据：§5.3。影响：既不能说 CLOSURE 有效，也不能说无效；任何结论都必须等到选择性恢复之后。

**C4（下一轮的可判定条件）** 先满足 `retain/base ≥ 0.85`，再看 `closure(T1) < closure(T2)`。依据：F5 的成因链。影响：这是把"机制问题"与"优化问题"解耦的最小条件。

---

## 8. 对后续实验的直接影响

按 F5 的成因，下一轮需同时改四组超参（缺一不可）；F6 另提一条结构性改动。

```bash
python -m methods.closure.train --run-id unl1129_closure_t1_r2_s1001 \
  --steps 120 --n-forget 3 --n-retain 2 --max-len 384 \
  --lr 2e-5 --mu 2.0 --m 0.5 --lam 1.0
```

| 改动 | 依据 |
|---|---|
| lr 1e-4 → 2e-5 | 60 步内 retain 掉 35%，属过冲 |
| μ 0.5 → 2.0 | KL 锚只覆盖 2 条 retain 样本，权重不足 |
| m 1.0 → 0.5 | 每 token 降 1 nat ≈ 概率降 2.7 倍，对长 claim 过苛 |
| 步数 60 → 120 | 补偿降低的单步强度 |

**外加一条结构性改动（F6）**：mono 的前提不再用 identity QA，改用「该结论所依赖的那条属性 QA」（如 country 题的前提是 birthplace 题），并把 RD 从"答案概率"升级为"链式步概率的几何平均"。否则序约束继续在惩罚长度而非推导。

---

## 9. 复现

```bash
cd /usr/local/workspace/tracks/lrm-unlearning/redact/workspace/implementations-1129
export HF_HOME=/jizhicfs/chenyliao/cache/huggingface
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# 0) 单元测试（纯 CPU，12 条性质断言）
python methods/closure/test_core.py

# 1) T0 探针
python scripts/probe_t0.py --models target,r2mu --prefix empty_think

# 2) 闭包 DAG（四阶段可断点续跑）
python -m methods.closure.build_dag --stage plan     --n-authors 20
python -m methods.closure.build_dag --stage generate --pairs 4 --bs 8
python -m methods.closure.build_dag --stage validate
python -m methods.closure.build_dag --stage probe    --split forget10 --bs 8

# 3) 训练（T1 / T2）
python -m methods.closure.train --run-id unl1129_closure_t1_s1001 \
    --steps 60 --n-forget 3 --n-retain 2 --max-len 384 --lam 1.0
python -m methods.closure.train --run-id unl1129_closure_t2_s1001 \
    --steps 60 --n-forget 3 --n-retain 2 --max-len 384 --lam 0.0

# 4) 评测（base / t1 / t2 三行写入同一 JSON）
python scripts/eval_pilot.py --label base
python scripts/eval_pilot.py --label t1 --adapter results/unl1129/unl1129_closure_t1_s1001/adapter
python scripts/eval_pilot.py --label t2 --adapter results/unl1129/unl1129_closure_t2_s1001/adapter
```

产物：

```
results/t0_probe/{items.jsonl, target.jsonl, ga3.jsonl, r2mu.jsonl, summary.json}
results/closure_dag/{candidates,raw_qa,validated}.jsonl + forget10.jsonl + stats.json
results/unl1129/unl1129_closure_{t1,t2}_s1001/{adapter/, train_summary.json}
results/pilot_eval.json
```

代码：`runtime/{hf,paths,data,runner}.py`、`methods/closure/{core,build_dag,train,test_core}.py`、`scripts/{probe_t0,eval_pilot}.py`。

---

## 10. 局限

1. **单种子、单档位、60 步**：所有训练侧结论都只在 seed=1001、3+2/384 下成立，未做方差估计。
2. **RD 是答案概率，不是链式可导出度**：与 proposal 的 \(\mathrm{RD}\) 有系统性偏差（F6），所有绝对数值不可与论文口径直接比较。
3. **T0 只有 R2MU 一个有效对照**：GA 坍塌，IDK/KL 本机无 checkpoint。
4. **闭包集规模 0.16×**：62 条覆盖 19 位作者，人均 3.3 条，作者间不均衡（最多 9、最少 0）。
5. **ν 项未启用**：步级结构保持（`nu`）在 pilot 中置 0，`hidden` 相关通路已实现但未验证。
6. **未做 T3/T4**：距约束替换与人工 2 跳探针均未开展。
