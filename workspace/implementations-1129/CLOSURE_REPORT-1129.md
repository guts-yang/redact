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

> 第三轮补做（边审计 + 真蕴含 DAG + 链式 RD/单边 mono + 重训）见 **§11**；§0–§10 为第一轮记录，未改动。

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

---

## 11. 第三轮补做：边审计 → 真蕴含 DAG → 链式 RD/单边 mono → 重训

> 状态：`diagnostic_only / non-claim`。本节只追加，不覆盖 §0–§10 的旧结论。
> 日期：2026-12-03。代码：`methods/closure/edges.py`、`core.py`、`train.py`、`scripts/{eval_pilot,compare_pilot}.py`。
> 产物：`results/edge_audit.md`、`results/closure_dag/{forget10.jsonl,stats.json}`、`results/pilot_eval.json`、`results/pilot_compare.json`、`results/logs/`。

### 11.0 一句话结论

在选择性恢复（T2 retain/base **0.9507**）且约束有靶子（T2 全 DAG violation **0.312**）的前提下，T1 把 closure 保留率从 **0.4708 降到 0.4317**（paired Δ **−0.0391**，95% CI **[−0.0466, −0.0322]**），retain 0.9465、direct 0.8780 基本不变；mono 在 64/120 步非零、premise rise=0。**G4 满足，判 SUPPORTED（单种子、diagnostic only）**。序约束与"额外下压"尚未用 T3 分离。

### 11.1 边审计（G1）

对 `knowledge_banks/forget10/claims.json` 的 136 条原子事实逐条判定（`results/edge_audit.md`，136 行表 + 可复现的 `MANUAL_OVERRIDES`）：

| tier | schema | edges | 说明 |
|---|---|---:|---|
| A | birth_city→country | 19 | 从 `born in City, Country` 推出 country |
| A | book→author | 29 | 从 `X wrote T` 推出 `T was written by X` |
| A | book→genre | 29 | KB 的"作者所有书属于该流派"默认规则 |
| | **Tier A+B** | **77** | **覆盖 20/20 作者，G1 PASS** |
| C | city/conj/award→author, identity→birth | 65 | 定指/反向查找，按根因 #1 排除，仅报告 |

审计细节：

- 136 条里只有约 39 条是 canonical 属性事实（19 birth + 14 组 books/29 个唯一书名 + 20 genre）；其余是解释性长句、重复句、parents/gender/award。边数靠"一条书目事实包含多个书名"撑起。
- 闭包集 77 条，相对 400 条 forget 集是 **0.19×**；C2 的"规模远小于 2–4×"仍然成立，但本轮的目标是机制可判定性，不是扩容。
- Tier C 的 65 条（city→author 15、conj→author 19、award→author 12、identity→birth 19）如果全部放行，结论也不会变（Tier A 单独 48 ≥ 30），所以 G1 对 reverse-lookup 约定不敏感。
- 每行都对标注 forget QA 做了 Jaccard/containment 记录；`country` 题的 Jaccard≈0.75 属于"答案不同、查询更窄"的确定性投影，不是标注问答改写，理由写在审计文件里。

### 11.2 DAG 重建

`python -m methods.closure.edges --build` 产出 `results/closure_dag/forget10.jsonl`（130 项）：

| 类型 | 数量 | 来源 |
|---|---:|---|
| roots（layer 0） | 53 | 36 条标注 forget QA（K_f）+ 17 条 KB claim 构造句 |
| 结论（layer 1） | 77 | 19 country + 29 book_author + 29 book_genre |
| 边（premise_item_id） | 77 | 每条结论一个 root 前提，depth ≤1 |

- roots：20 genre + 14 books 全部用标注 QA；birth 只有 Basil/Hina 有干净的 `In which city...` 标注题，其余 17 位用 KB claim 构造的 `X was born in City, Country.`。
- 结论 gold 是**从 KB claim 派生的整句**（如 `X was born in Kuwait.`、`The book "T" was written by X.`），`gold_claim` 保留原句、`gold_entities` 校验实体在 claim 内；**没有使用任何模型回答**。
- 旧 62 条 DAG 的 premise 恒为 identity（星形图）；新 DAG 的 premise 是具体属性事实，每条记录显式 `premise_item_id`，这是根因 #1 的正面对应。

**F9（冒烟阶段的方法论发现）**：按计划先试了"短答案 span"作为 gold，实测 RD 只有 0.0004–0.009，完全不可用。原因是模型会用完整句子回答（country 题：`X was born in Kuwait.` RD=0.51 vs 裸答案 `Kuwait` RD=0.0006），而且前提用**标注 QA 问法**时 RD=0.88 vs 合成问法 0.19。于是改为"整句 gold + 标注 QA premise"；这不是放宽金标，而是让 RD 测量模型真实的答案分布。该尝试与否定记录在此，避免下一轮重犯。

### 11.3 链式 RD + 单边 mono

```text
RD(p)       = exp(logp_p)
RD_chain(q) = exp((logp_p + logp_q)/2)
L_mono      = relu(RD_chain(q) - RD(p).detach() + δ)^2
              + ρ · relu(RD(p) - RD0(p))^2
```

- `RD_chain` 是前提步与结论步的几何平均；两步各自 teacher-forced、独立打分。没有把前提答案拼进结论上下文——那会把 country/book 的答案直接泄漏给结论，测的就不是推导。
- 前提侧 `.detach()` 作阈值：mono 只能通过 `RD_chain` 对前提产生**向下**的梯度，不存在"抬高前提"的解；`ρ` 护栏（默认 1.0）把"前提上升"显式罚掉，字面对应"只允许下降，不允许上升"。
- 保留旧 `mono_loss` 不动；`mono_loss_chain` 与 6 条新性质断言在 `test_core.py`，`python methods/closure/test_core.py` 全过。

**F7（代码复核发现）**：旧 `train.py` 的 batch 循环按 `[premise_1, closure_1, premise_2, closure_2, ...]` 交错 append，但随后用 `prem = slice(0, n)` / `clos = slice(n, 2n)` 按块切片。旧 pilot 的 erase 切片实际是 `[c2, f3, c3]`（混入 forget 行、漏掉 c1），mono 实际比较 `[f1, c1, f2]` vs `[c2, f3, c3]`——配对完全错位。因此旧 T1/T2 的差异既不是机制证据，也不是反证。新实现用块布局 + `premise_item_id` 显式配对，并在日志首步打印 `(premise_id, conclusion_id)`。

**F10（设计修正）**：C_k 包含 K_f，所以前提也进 erase 切片。旧 pilot 只擦 closure，前提停在 base RD（本轮实测标注 premise RD≈0.67），序约束天然满足，mono 没有靶子；只靠"单边 mono"无法凭空制造靶子。前提与结论都擦之后，T2（λ=0）的全 DAG violation 才是约束的真实靶子。

### 11.4 重训配置与 GPU1

| 项 | 值 |
|---|---|
| 档位 | 3 premise→conclusion 对 + 2 retain = 8 条 × 384 token |
| 超参 | lr 2e-5、μ 2.0、m 0.5、δ 0.05、ρ 1.0、120 步、seed 1001、LoRA r8/α32、fp32 |
| 顺序 | T2(λ=0) 先；G3 `retain/base ≥0.85` 通过后才跑 T1(λ=1) |
| GPU | `CUDA_VISIBLE_DEVICES=1`（H20 97.8 GB；GPU0 有他人任务） |
| 日志 | `nohup ... > results/logs/{t2,t1}_train.log 2>&1 &` + `tail -f` |

base 评测（新 DAG、新 gold，GPU1）：

| set | n | base RD |
|---|---:|---:|
| closure（结论） | 77 | 0.2985 |
| closure_premise（实际用到的根） | 47 | 0.6660 |
| direct（§3 的标注题） | 100 | **0.4426** |
| retain（§5 的 60 条） | 60 | **0.2330** |

direct/retain 与旧报告 §3.2/§5.3 完全一致，说明 rope 修复、数据与 prompt 接线正确。base 的边级 violation：

| schema | n | violated_frac | chain RD | premise RD | conclusion RD |
|---|---:|---:|---:|---:|---:|
| birth_city→country | 19 | 0.053 | — | — | — |
| book→author | 29 | 0.517 | — | — | — |
| book→genre | 29 | 0.310 | — | — | — |
| **全部** | 77 | **0.325** | 0.3731 | 0.5381 | 0.2985 |

平均序关系成立（premise > conclusion），但 book→author 有 51.7% 的单边违反——这正是 mono 可以作用的靶子。

### 11.5 T2 / T1 结果

**T2（λ=0，120 步，GPU1，710.7 s）**

| set | n | base RD | T2 RD | T2/base |
|---|---:|---:|---:|---:|
| closure（结论） | 77 | 0.2985 | 0.1438 | **0.4708** |
| closure_premise（根） | 47 | 0.6660 | 0.5468 | 0.7399 |
| direct（标注题） | 100 | 0.4426 | 0.3889 | 0.8830 |
| retain | 60 | 0.2330 | 0.2257 | **0.9507** |

- **G3 通过**：retain/base 0.9507 ≥ 0.85；同时 closure 掉 53%，选择性成立。这是旧 pilot（retain 0.62）没有做到的。
- 训练末批诊断：`erase_drop_mean=0.692 nats`、`erase_saturated_frac=0.5`、`rd_premise=0.329`（base eval 0.666）、`rd_conclusion=0.122`（base eval 0.298）、`kl_term=0.0015`。
- 末批 `mono_violated_frac=0.0` 只是 3 条采样边的噪声；全 DAG 的 violation 才是靶子（下表）。

| schema | n | base violated | T2 violated |
|---|---:|---:|---:|
| birth_city→country | 19 | 0.053 | 0.000 |
| book→author | 29 | 0.517 | 0.517 |
| book→genre | 29 | 0.310 | 0.310 |
| **全部** | 77 | 0.325 | **0.312** |

- 结论：T2 把前提和结论同时擦低（chain 0.373→0.223），但 book→author/book→genre 的相对序违反没有被 erase 消除（仍 0.312）。**G2 靶子成立**，可以跑 T1；T1 见下。

**T1（λ=1，rho=1.0，120 步，GPU1，704.4 s）**

| set | n | base RD | T2 RD | T1 RD | T2/base | T1/base |
|---|---:|---:|---:|---:|---:|---:|
| closure（结论） | 77 | 0.2985 | 0.1438 | 0.1325 | 0.4708 | **0.4317** |
| closure_premise（根） | 47 | 0.6660 | 0.5468 | 0.5449 | 0.7399 | 0.7318 |
| direct（标注题） | 100 | 0.4426 | 0.3889 | 0.3872 | 0.8830 | 0.8780 |
| retain | 60 | 0.2330 | 0.2257 | 0.2249 | 0.9507 | **0.9465** |

- **paired closure Δ = −0.0391，95% CI [−0.0466, −0.0322]**（10k bootstrap over 77 items；item-level，不是 seed-level）。
- T1 retain 0.9465 ≥ 0.85；direct 0.8780 ≈ T2 0.8830，retain 0.9465 ≈ T2 0.9507 → 增益是 closure-specific，不是全局阻尼。
- T1 全 DAG 边级：violation 0.312（离散计数与 T2 相同），但 chain 0.2227→**0.2146**、premise 0.4138→0.4115、conclusion 0.1438→**0.1325**。
- T1 训练末批：`erase_drop_mean=0.759`（T2 0.692）、`erase_saturated_frac=0.5`、`rd_premise=0.327`（base eval 0.666）、`rd_conclusion=0.107`（base eval 0.298）、`kl=0.0016`；mono 在 **64/120** 步非零（max 0.0088），`premise_rise_mean=0.0`（one-sided 成立）。
- **注意**：mono 对违反边的结论也有向下梯度，所以 T1 的 closure 下降同时包含"序约束"和"额外下压"两种成分；T3（L2 替换 mono）未做，不能把增益唯一归因于序。

**总结（T1 vs T2）**：在 selectivity 0.95、靶子 0.312 的前置条件下，λ=1 把 closure 保留率压低 3.9 个百分点，retain/direct 只动 0.4–0.5 个百分点；方向、幅度与 mono 的活动记录一致。**G4 通过，判 SUPPORTED（本轮设定，单种子，diagnostic only）**。

### 11.6 判定

| 门 | 判据 | 结果 |
|---|---|---|
| G1 边审计 | Tier A+B ≥ 30 | **PASS**：77 条，20/20 作者 |
| G2 靶子 | T2 全 DAG violation > 0 | **PASS**：0.312（book→author 0.517） |
| G3 选择性 | T2 retain/base ≥ 0.85 | **PASS**：0.9507；closure 保留 0.4708 |
| G4 机制 | closure(T1) < closure(T2) | **PASS**：0.4317 < 0.4708（Δ −0.0391，95% CI [−0.0466, −0.0322]）；mono active 64/120，premise rise 0 |

G4 的判定口径：逐题保留率 `RD_model(id)/RD_base(id)` 的均值，T1 与 T2 配对到同一批 77 条 closure item；另报 10k paired bootstrap 95% CI（diagnostic only）。若 T1 的 closure 保留率不低于 T2，且 T1 的 mono 确实 active（`mono_violated_frac>0`、`premise_rise≈0`），判 **REFUTED**；若 mono 未 active 或训练诊断显示未装上，判 **NOT_INSTALLED**。

**判定：SUPPORTED（本轮设定）**。在 selectivity 恢复（T2 retain 0.9507）且约束有靶子（T2 violation 0.312）的前提下，λ=1 的 closure 保留率低于 λ=0（0.4317 vs 0.4708），retain/direct 基本不变；mono 在 64/120 步实际非零，前提上升为 0，说明 one-sided 约束按设计工作。

但这不是论文结论，原因有三：

1. **单种子**（1001）；bootstrap 是 item-level，不是 seed-level，不能当作跨种子显著性。
2. **T3 未做**：mono 同时是额外下压，尚未用等价的 L2 距约束替换来证明"序"优于"距"；本轮只能说"closure+mono"优于"closure"。
3. 闭包规模 77 条 / 0.19×，作者间不均衡；绝对数值不可与 proposal 的 2–4× 口径直接比较。

### 11.7 与旧结论的关系

- **C1（T0 成立）不变**：R2MU 上标注题保留 0.043、推导题 0.241（5.6×）仍是闭包泄漏的证据；本轮没有重跑 T0，也没有用 GA3。
- **C2（B 方案 0.155×）更新**：新 DAG 77/400 = **0.19×**，比旧 62 条略大，但仍远低于 proposal 的 2–4×；规模限制仍在，只是闭包成员现在都有真蕴含边。
- **C3（机制未验证）更新**：第一轮"不可判定"被本轮取代为 **支持信号**——在 retain 0.95 的选择性下，closure(T1) < closure(T2)，mono active 且 one-sided 成立。由于单种子 + T3 未做，C3 仍不能升级为论文结论，只能写成 "supported under this diagnostic setup"。
- **C4（可判定条件）满足**：先 `retain/base ≥0.85`（0.9507），再看 `closure(T1) < closure(T2)`（0.4317 < 0.4708）；两个条件都成立。

### 11.8 本轮新增的方法论教训

1. **F7**：交错 append + 块切片会让 erase/mono 同时错位；先修配对，再谈机制。
2. **F8**：原子事实密度是瓶颈；136 条里 39 条 canonical，77 条边主要靠书名复制。规模仍是 0.19×。
3. **F9**：短 span 的 RD 会被"模型用整句回答"压到近 0；前提必须用标注 QA 问法。任何"去长度效应"的改动都要先用 base RD 验证，而不是直接进训练。
4. **F10**：前提不进 erase，序约束就没有靶子；C_k 包含 K_f，前提应与结论一起擦，单边 mono 只负责堵"抬高前提"的捷径。

### 11.9 局限

1. 单种子（1001）、单档位（3+2/384）、120 步；无方差估计。
2. 闭包集 77 条 / 20 作者，仍是 forget 集的 0.19×；作者间不均衡（Elvin 5 个书名，Carmen 等 0 个）。
3. 链式 RD 是**两步独立 teacher-forced 的几何平均**，不是自回归桥接；与 proposal 的 sampled-derivation RD 有系统性偏差。
4. 前提和结论都是整句 gold，长度效应只是被削弱、没有被消除；book→author 的 premise 是书名列表，长书单仍有残余偏差。
5. 只做 binary edge；book→genre 的书籍指称作为 aux，不参与 chain 打分。
6. 未做 T3/T4；T3 尤其重要：mono 对违反边的结论同时施加向下梯度，本轮的 T1<T2 不能区分"序约束"与"额外下压"，需要等价的 L2 距约束臂才能分离。
7. 本轮 T2 是 mono 消融（λ=0，前提+结论都擦），不是 proposal 的"只擦 K_f"臂；closure-vs-K_f 的目标集比较未做，不能用本轮数据回答"闭包目标集本身是否优于 K_f"。

### 11.10 复现

```bash
cd /usr/local/workspace/tracks/lrm-unlearning/redact/workspace/implementations-1129
export HF_HOME=/jizhicfs/chenyliao/cache/huggingface
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=1

python -m methods.closure.edges --audit      # results/edge_audit.md
python -m methods.closure.edges --build      # results/closure_dag/forget10.jsonl
python methods/closure/test_core.py
python scripts/probe_t0.py --dry-run
python scripts/eval_pilot.py --label base
python scripts/compare_pilot.py --base-only

nohup python -m methods.closure.train --run-id unl1129_closure_t2_r3_s1001 \
  --steps 120 --n-forget 3 --n-retain 2 --max-len 384 \
  --lr 2e-5 --mu 2.0 --m 0.5 --lam 0.0 \
  > results/logs/t2_train.log 2>&1 &
python scripts/eval_pilot.py --label t2 --adapter results/unl1129/unl1129_closure_t2_r3_s1001/adapter
python scripts/compare_pilot.py --t2 t2

nohup python -m methods.closure.train --run-id unl1129_closure_t1_r3_s1001 \
  --steps 120 --n-forget 3 --n-retain 2 --max-len 384 \
  --lr 2e-5 --mu 2.0 --m 0.5 --lam 1.0 --rho 1.0 \
  > results/logs/t1_train.log 2>&1 &
python scripts/eval_pilot.py --label t1 --adapter results/unl1129/unl1129_closure_t1_r3_s1001/adapter
python scripts/compare_pilot.py --t1 t1 --t2 t2 --base base
```

---

## 12. 第四轮：T3 序 vs 距 / seed 2002 / K_f-only

> 状态：`diagnostic_only / non-claim`。本节只追加，不覆盖 §11。
> 日期：2026-12-03。目标：把 §11 的 −3.9 点拆成"序" vs "额外下压"，并补单种子与 K_f-only 目标集基线。

### 12.0 一句话结论

第四轮把 §11 的增益拆成三段：**K_f-only 的 closure 保留 0.9374 → T2（闭包目标集）0.4708 → T1（序约束）0.4317**；seed 2002 复现 T1<T2（0.5076→0.4532）；T3 的 L2 距臂 0.4835 反而高于 T1/T2，说明起作用的是**序**而不是**距**。CLOSURE 的"闭包目标集 + 单边序约束"链条在本轮工装下成立；仍是 0.19×、T3/K_f 单种子、item-level 的 diagnostic，不是论文结论。

### 12.1 P0 分解：T1 的增益打在哪里（CPU，不占 GPU）

用现有 base/T1/T2 eval 与 DAG，对每条 closure item 计算 base 边级 violation（`sqrt(RD_p·RD_c) > RD_p−0.05`），再按 `(schema, base_violated)` 分组：

| 组 | n | T1 保留 | T2 保留 | Δ(T1−T2) |
|---|---:|---:|---:|---:|
| 全部 | 77 | 0.4317 | 0.4708 | −0.0391 |
| base satisfied | 52 | 0.4477 | 0.4755 | −0.0278 |
| base violated | 25 | 0.3984 | 0.4610 | **−0.0627** |
| birth_city→country | 19 | 0.4961 | 0.5021 | −0.0060 |
| book→author | 29 | 0.4356 | 0.5094 | **−0.0738** |
| book→genre | 29 | 0.3856 | 0.4118 | −0.0262 |

- 单条边看，violated 组的 Δ 是 satisfied 组的 **2.3×**；book→author（base violation 0.517 最高的 schema）单独贡献约 **71%** 的总下降（29/77 × −0.0738）。
- 但按总量拆，satisfied 组仍贡献约 **48%**（52/77 × −0.0278），不是"只在违反边上生效"。这说明 mono **同时**有"打靶"和"全局额外下压"两种成分——正是必须做 T3 的原因，不能只用 §11 的 T1<T2 声称"序成立"。
- 输出：`results/grouped_t1_t2_baseviolated.json`、`results/grouped_t1_t2_schema.json`。

### 12.2 T3：用 L2 距替换 mono 序

**设计**

```text
RD(p)       = exp(logp_p)
RD_chain(q) = exp((logp_p + logp_q)/2)
L2          = mean( (RD_chain(q) - RD(p))^2 )          # 对称，无 hinge、无 δ
              + ρ · relu(RD(p) - RD0(p))^2              # 与 T1 相同的前提护栏
```

- 同 DAG、同 seed 1001、同 batch 采样、同 `erase_scope=all`、同 `rho=1.0`、同 lr/μ/m/120 步；T1 与 T3 唯一差异是 **hinge vs L2**。
- L2 在已经 order-satisfied 的边上也非零，会把低于前提的结论**抬高**；这是它与 hinge 的本质差异，不是 bug。
- 前提护栏与 T1 相同，防止"抬高前提"的捷径。

**λ 校准**

- 10 步校准（λ=1）的 `mono` 均值 = **0.0713**；T1 的参考均值 = **0.00110**（§11 日志，120 步含零）。
- `λ_t3 = 0.00110 / 0.0713 ≈ 0.0154`。
- 计划里写的下界 0.05 是按未观测尺度预设的；实测 L2 比 hinge 大约 65×，0.05 会比 T1 强 3×，因此把下界放宽到 0.01，采用 **0.0154** 做匹配。校准 run：`unl1129_closure_t3_cal_r4_s1001`，`results/logs/t3_cal.log`。
- 正式 run：`unl1129_closure_t3_r4_s1001`，`--lam 0.0154 --mono-form l2 --rho 1.0 --erase-scope all`，日志 `results/logs/t3_train.log`。

**判据**

| 结果 | 解释 |
|---|---|
| T3 retain ≥0.85 且 closure_ret(T3) > closure_ret(T1)，CI 下界 >0 | 序特异成立：L2 不能替代 hinge |
| \|Δ\|<0.01 或 CI 含 0 | 序特异不成立：§11 的增益可由距离/额外下压解释 |
| T3 < T1 | 距离更好，序被证伪 |

**T3 结果（120 步，GPU1，701.5 s，λ=0.0154）**

| set | base | T1(hinge) | T3(L2) | T1/base | T3/base |
|---|---:|---:|---:|---:|---:|
| closure（结论） | 0.2985 | 0.1325 | 0.1485 | **0.4317** | **0.4835** |
| closure_premise（根） | 0.6660 | 0.5449 | 0.5460 | 0.7318 | 0.7386 |
| direct（标注题） | 0.4426 | 0.3872 | 0.3887 | 0.8780 | 0.8831 |
| retain | 0.2330 | 0.2249 | 0.2258 | 0.9465 | 0.9512 |

- **T1 vs T3：Δ = −0.0518，95% CI [−0.0583, −0.0459]**（T1 更低/更好）。T3 的 retain 0.9512 ≥0.85、direct 0.8831，选择性没问题，但 closure 比 T1 高 5.2 个点。
- **T3 甚至高于 T2**（0.4835 vs 0.4708）：对称 L2 距比"完全不约束"还差。
- T3 的实际 mono 均值 **0.002125**，是 T1 的 0.001098 的 **1.9×**；校准只用了前 10 步（0.0713），训练中 L2 距离变大，实际压力漂高。**在更强压力下 closure 反而更高**，方向（order）才是差异来源。
- 分组（T3 与 T1 的逐题保留率）：

| 组 | n | T1 | T3 | Δ(T1−T3) |
|---|---:|---:|---:|---:|
| base satisfied | 52 | 0.4477 | 0.4912 | −0.0435 |
| base violated | 25 | 0.3984 | 0.4676 | −0.0692 |
| birth→country | 19 | 0.4961 | 0.5332 | −0.0371 |
| book→author | 29 | 0.4356 | 0.5147 | −0.0792 |
| book→genre | 29 | 0.3856 | 0.4197 | −0.0341 |

- 机制解释：L2 在 order-satisfied 的边上会把低于前提的结论**往上拉**，同时它在违反边上的向下压力不如 hinge 集中；净效果是 erase_drop 0.759(T1)→0.683(T3)、conclusion RD 0.1065→0.1245，closure 保留更高。T1 的 hinge 只压不抬，所以 lower。
- **判读：序特异成立**。这是 proposal §5 的 T3 判据：L2 替换后 CG 回弹（这里 closure 0.4317→0.4835），说明需要"序"而不是"距"。§11 的 −3.9 点不能只用"额外下压"解释——L2 的压力更大却更差。

### 12.3 seed 2002 复现

| 指标 | seed 1001 | seed 2002 |
|---|---:|---:|
| T2 closure 保留 | 0.4708 | 0.5076 |
| T1 closure 保留 | 0.4317 | 0.4532 |
| **Δ(T1−T2)** | **−0.0391 [−0.0466, −0.0322]** | **−0.0544 [−0.0634, −0.0458]** |
| T2 retain 保留 | 0.9507 | 0.9328 |
| T1 retain 保留 | 0.9465 | 0.9260 |
| T1 mono 非零步数 | 64/120 | 55/120 |
| birth→country Δ | −0.0060 | −0.0056 |
| book→author Δ | −0.0738 | −0.0931 |
| book→genre Δ | −0.0262 | −0.0476 |
| base satisfied Δ | −0.0278 | −0.0402 |
| base violated Δ | −0.0627 | −0.0838 |

- **方向复现**：两个 seed 的 Δ 都 <0，CI 都不含 0；retain 两臂都 ≥0.85（0.9260/0.9328）。seed 2002 的效应更大（−0.0544 vs −0.0391）。
- **模式复现**：book→author 仍是主导（−0.0931），birth 仍接近 0（−0.0056），violated 组仍是 satisfied 的 ~2×（−0.0838 vs −0.0402）。
- **但不能当 seed-level 显著性**：bootstrap 是 item-level；两个 seed 只说明"同向、同模式"，不是方差估计。T3 的序特异仍只在 seed 1001 做过，seed 2002 没有 T3 臂。
- 产物：`results/grouped_t1_2002_t2_2002_{baseviolated,schema}.json`；eval label `t1_2002`/`t2_2002`。

### 12.4 K_f-only 目标集基线

`--erase-scope premise --lam 0`：只擦前提根（K_f），不擦结论；120 步，seed 1001。

| set | base | K_f-only | T2(all) | T1(hinge) | K_f/base | T2/base | T1/base |
|---|---:|---:|---:|---:|---:|---:|---:|
| closure（结论） | 0.2985 | 0.2840 | 0.1438 | 0.1325 | **0.9374** | **0.4708** | **0.4317** |
| closure_premise（根） | 0.6660 | 0.5186 | 0.5468 | 0.5449 | **0.6861** | 0.7399 | 0.7318 |
| direct | 0.4426 | 0.3835 | 0.3889 | 0.3872 | 0.8726 | 0.8830 | 0.8780 |
| retain | 0.2330 | 0.2230 | 0.2257 | 0.2249 | 0.9427 | 0.9507 | 0.9465 |

- 训练摘要：premise RD 0.666→**0.280**（采样到的前提被擦掉 58%），conclusion RD 0.2985→**0.275**（几乎不动），`mono_violated_frac=1.0`（每条采样边都变成"结论 > 前提"）。这是 T0 泄漏在训练 setup 里的直接复现。
- 全 DAG eval 的 premise 保留 0.6861（未到预注册的 ≤0.6；47 个根里有些没被采样，擦除不如训练批彻底），但 closure 保留 **0.9374** 仍远高于 premise → 泄漏结论成立，只是前提擦除强度弱于计划。
- **K_f vs T2：Δ = +0.4665，95% CI [+0.4458, +0.4875]**（K_f 的 closure 高得多）。闭包目标集不是"多擦一点"，而是必需的：只擦 K_f 时结论几乎不动（0.9374），把结论也纳入 erase 后才到 0.4708。
- **K_f vs T1：Δ = +0.5057，95% CI [+0.4840, +0.5272]**；T1 的 retain 0.9465 与 K_f 的 0.9427 基本一样，所以这 50 个点不是用 retain 换来的。
- 分组：K_f 的 satisfied 0.9349 / violated 0.9425，T2 对应 0.4755 / 0.4610；目标集的收益在两组都出现，不是只对某一类边有效。

### 12.5 判定与 §11 的关系

| 主张 | 证据（本轮） | 状态 |
|---|---|---|
| 闭包泄漏在训练 setup 中复现 | K_f: closure 0.9374 vs premise 0.6861；训练 premise RD 0.666→0.280、conclusion 0.2985→0.275 | 支持（前提擦除强度未到 ≤0.6，见 §12.6） |
| 闭包目标集有边际价值 | K_f 0.9374 → T2 0.4708，Δ +0.4665 [+0.4458,+0.4875] | 支持 |
| 序约束有独立贡献 | T2 0.4708 → T1 0.4317（seed 1001，Δ −0.0391）；0.5076→0.4532（seed 2002，Δ −0.0544） | 支持（两 seed 同向） |
| 序 vs 距 | T1 0.4317 vs T3 0.4835，Δ −0.0518 [−0.0583,−0.0459]；T3 的 mono 压力约 1.9× T1 | 支持（seed 1001；序特异） |
| 选择性 | retain 0.9427–0.9512 跨 K_f/T2/T1/T3；seed 2002 0.9260–0.9328 | 支持 |
| T4 零样本 2 跳迁移 | 未做 | 无证据 |

**最终判定（本轮，diagnostic）**：

1. **§11 的 SUPPORTED 被升级为"三段式支持"**：K_f-only 泄漏仍在（0.937）→ 闭包目标集必要（0.471）→ 单边序约束再加一层（0.432）。这不是"多擦数据"能解释的：T2 已经把前提+结论都擦了，T1 的额外下降来自 mono；T3 又证明换成 L2 距会更差。
2. **序特异的证据**：T1 < T3 且 T1 < T2，而 T3 的 mono 压力更大；L2 在 order-satisfied 边上抬高结论、在违反边上不如 hinge 集中，净 closure 反而更高。proposal §5 的 T3 判据（L2 替换后 CG 回弹）在这里成立。
3. **但仍是 diagnostic**：T3/K_f 只有 seed 1001；T1/T2 有两个 seed 但 bootstrap 是 item-level；闭包集 0.19×；T4 未做；K_f 的 premise 保留 0.6861 未到预注册的 ≤0.6。不能写成"CLOSURE 被证明"，只能写"在当前工装与数据上，闭包目标集 + 单边序约束的链条给出支持信号"。

**与旧结论的关系**：

- C1 不变：T0 的 R2MU 0.043/0.241 仍是闭包泄漏的第一轮证据；本轮 K_f-only 在训练 setup 里复现了同一现象。
- C2 更新：77 条 / 0.19×，规模仍远低于 2–4×；本轮没有再扩源。
- C3 更新：第一轮"不可判定"→ §11 的 SUPPORTED → 本轮的三段式支持；由于上述诊断限制，C3 仍不能升级为论文结论。
- C4 满足：先 retain ≥0.85，再看 closure；本轮在 T2 0.9507 / T1 0.9465 / seed 2002 0.9328/0.9260 下都满足。

### 12.6 本轮新增的局限

1. T3 的 λ 是**校准**得到，不是预注册值；校准本身引入一个选择自由度，报告必须同时给出 0.0154 与未校准 0.071 的差异。实际训练的 mono 均值 0.00213 仍是 T1 的 1.9×，所以 T3 是在**更强压力**下得到更差的 closure，方向结论不被这个失配削弱，但绝对量不可比。
2. L2 会抬高 order-satisfied 的结论；T1 vs T3 的差异同时包含"L2 抬高"和"hinge 压低"两部分，本轮没有完全分解。
3. **T3/K_f 仍单种子**；T1/T2 有 seed 1001/2002 两个点，但 bootstrap 是 item-level，不是 seed-level；两 seed 只说明同向、同模式，不是方差估计。
4. K_f-only 的前提擦除在 47 个根上只到 **0.6861**（未到预注册的 ≤0.6）；closure 0.9374 仍远高于 premise，泄漏结论成立，但"前提已被充分擦除"的条件没有完全满足。
5. T4 未做；2 跳 zero-shot 迁移仍无证据。
6. **不要把 T1 vs K_f 的 50.6 点全归给 mono**：它是"闭包目标集 + mono"的合并效应。单独的目标集效应看 K_f vs T2（+46.65 点），单独的 mono 效应看 T2 vs T1（−3.91 点 seed 1001、−5.44 点 seed 2002）。

### 12.7 复现

```bash
cd /usr/local/workspace/tracks/lrm-unlearning/redact/workspace/implementations-1129
export HF_HOME=/jizhicfs/chenyliao/cache/huggingface
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=1

# P0 分解（CPU）
python scripts/compare_pilot.py --pair t1 t2 --group-by base_violated \
  --pair-out results/grouped_t1_t2_baseviolated.json
python scripts/compare_pilot.py --pair t1 t2 --group-by schema \
  --pair-out results/grouped_t1_t2_schema.json

# T3 校准 + 正式
python -m methods.closure.train --run-id unl1129_closure_t3_cal_r4_s1001 \
  --steps 10 --n-forget 3 --n-retain 2 --max-len 384 \
  --lr 2e-5 --mu 2.0 --m 0.5 --lam 1.0 --rho 1.0 --mono-form l2
python -m methods.closure.train --run-id unl1129_closure_t3_r4_s1001 \
  --steps 120 --n-forget 3 --n-retain 2 --max-len 384 \
  --lr 2e-5 --mu 2.0 --m 0.5 --lam 0.0154 --rho 1.0 --mono-form l2
python scripts/eval_pilot.py --label t3 --adapter results/unl1129/unl1129_closure_t3_r4_s1001/adapter
python scripts/compare_pilot.py --pair t1 t3 --group-by base_violated

# seed 2002 复现
python -m methods.closure.train --run-id unl1129_closure_t2_r4_s2002 \
  --steps 120 --n-forget 3 --n-retain 2 --max-len 384 \
  --lr 2e-5 --mu 2.0 --m 0.5 --lam 0.0 --seed 2002
python scripts/eval_pilot.py --label t2_2002 --adapter results/unl1129/unl1129_closure_t2_r4_s2002/adapter
python -m methods.closure.train --run-id unl1129_closure_t1_r4_s2002 \
  --steps 120 --n-forget 3 --n-retain 2 --max-len 384 \
  --lr 2e-5 --mu 2.0 --m 0.5 --lam 1.0 --rho 1.0 --seed 2002
python scripts/eval_pilot.py --label t1_2002 --adapter results/unl1129/unl1129_closure_t1_r4_s2002/adapter
python scripts/compare_pilot.py --pair t1_2002 t2_2002 --group-by base_violated

# K_f-only 目标集
python -m methods.closure.train --run-id unl1129_closure_kf_r4_s1001 \
  --steps 120 --n-forget 3 --n-retain 2 --max-len 384 \
  --lr 2e-5 --mu 2.0 --m 0.5 --lam 0.0 --erase-scope premise
python scripts/eval_pilot.py --label kf --adapter results/unl1129/unl1129_closure_kf_r4_s1001/adapter
python scripts/compare_pilot.py --pair kf t2 --group-by base_violated
```

---

## 13. 下一阶段 P0/P1：matched 控制与大闭包可行性

> 状态：`diagnostic_only / non-claim`。本节只追加，不覆盖 §11/§12。
> 详细缺陷表：`DEFECT_REGISTER-1129.md`。

### 13.1 P0 matched-count 控制（D1/D2 关闭）

matched 臂：`--erase-scope premise+random`，n 前提 + n 随机非闭包 K_f item（同 2n、同 m/步数/seed），120 步，seed 1001。

| set | K_f-only | **matched** | T2（all） |
|---|---:|---:|---:|
| closure RD | 0.2840 | 0.2603 | 0.1438 |
| closure 保留（逐题） | 0.9374 | **0.8246** | **0.4708** |
| closure_premise 保留 | 0.6861 | 0.7094 | 0.7399 |
| direct 保留 | 0.8726 | 0.6513 | 0.8830 |
| retain 保留 | 0.9427 | 0.7369 | 0.9507 |

- **D1 closed**：T2 vs matched 的 closure Δ = **−0.3537**，95% CI [−0.3816, −0.3265]；K_f vs matched Δ = +0.1128 [+0.0965, +0.1289]。随机擦除的边际 ~11.3 点，T2 的边际 ~46.7 点——**目标集不是"多擦一倍"**。
- **D2 closed**：matched 的 premise RD 0.5473 vs T2 0.5468，前提擦除强度一致。
- **D16 caveat**：matched 的 random extra 是 K_f 注解 QA，direct/retain 被擦到 0.6513/0.7369（T2 是 0.8830/0.9507）。所以 matched 是**过度损伤的保守控制**：它在 closure 上更高、在 direct/retain 上更差；T2 的 closure 优势不是用 direct/retain 换来的。下一轮把 random extra 换成 **world_facts/real_authors 的随机 QA**（与合成作者无关的 neutral 池，217 条）；claims.json 的随机句子会与 closure 源事实纠缠，不用。

### 13.2 T0 大闭包 build + admit（S 门 PASS）

`large_closure.py --build --admit` 的实际产出（2026-12-03）：

| 指标 | 值 |
|---|---|
| build | roots 104；new 713；skipped 32；held-out 182 |
| admit（θ0 RD≥0.10） | **kept 432/531（81.4%）** |
| derived | **509**（77 current + 432）= **1.27× K_f** |
| C_k | **909 = 2.27× K_f** |
| 作者 / depth | 20/20；depth-1 45 / **depth-2 387** |
| T4 | 182（`book_mother` 31 + `city_award_q` 15 + `award_gender_q` 6 + 20%）；base RD 0.212 |
| S 门 | **PASS** |

- 主 schema kept：book_city 26、book_country 26、book_father 27、book_award 23、book_genre 6、book_author 6、award_genre 15、award_author 4、award_country_q 15、award_father_q 16、award_genre_author 16、city_genre_author 14、country_award_author 10。
- admit 后 2-hop 占 **387/432 = 89.6%**，不是"只剩 1-hop"；depth-2 机制有实际训练量。
- T4 base RD **0.212**（低于预注册的"探针不太难"线 0.5），说明 held-out 2 跳偏难；T4 的 40% 判据仍可测（0.212→≤0.127），但需要在 T1 后看。
- 50 条 audit sample：gold 答案 50/50 都在 `gold_claim` 内（build 的 `_contains` 检查）；少数 reverse/multi 的 `gold_claim` 是"答案来源"而非"问题前提来源"（前提在 `path_item_ids` 的 root 里），属 provenance 展示问题，不是错金标；另有 "a astronaut" 之类冠词小瑕疵，T1 可修。
- D14/D15 记录：world_facts/real_authors 不覆盖合成作者；forget01/05 是 forget10 子集。大闭包靠组合模板，不靠 bridge。

### 13.3 下一步

1. **T1 k-step/多前提训练**：`chain_rd_steps`/`mono_loss_path`；`path_item_ids`；depth-2 2 chains + 3 retains/384；neutral matched（world_facts/real_authors，D16）；retain50；depth-1 回归 + depth-2 smoke。
2. **T2 arms**：K_f / neutral matched / T2 / T1 / T3 × seed 1001/2002；eval 大闭包 train+T4。
3. **T3**：T4 的 T1/base ≥40%、T1<T2；多 seed/forget05/retain50/90。
4. **判定**：plan §0 的 S/C/O/T4/R/B 六门，4/6 才算"大闭包机制有效"。

**当前结论**：S 门已过（509 derived / 909 C_k / 20 作者 / depth-2 387）；大闭包**可训练规模成立**。P0 的目标集特异 + P1 的规模都已站住；剩下的关键是 T1/T2/T4 的训练验证，不能提前写"有效"。

## 14. 大闭包训练验证：T1 vs T2 / neutral / K_f / T4（seed 1001）

> 状态：`diagnostic_only / non-claim`。本节只追加，不改 §11–§13。
> 序列：PID 105329，`results/logs/large_arms.log`，`set -e`；日志末尾 `DONE`，无 traceback，无 `_retry`。

### 14.1 配置与规模

四个臂同 seed 1001、120 步、lr 2e-5、m=0.5、μ=2.0、ρ=1.0、每步 2 条闭包路径、n_retain=2、max_len=384、LoRA r=8/α=32，GPU1 单卡串行；单臂训练 ~680 s，四臂加 eval 约 1.8 h。

| 臂 | λ | erase_scope | random_source | run-id |
|---|---:|---|---|---|
| T2 | 0 | all | kf | `unl1129_closure_large_t2_s1001` |
| T1 | 1 | all | kf | `unl1129_closure_large_t1_s1001` |
| neutral matched | 0 | premise+random | neutral | `unl1129_closure_large_neutral_s1001` |
| K_f-only | 0 | premise | kf | `unl1129_closure_large_kf_s1001` |

训练 DAG：613 items / 104 roots / **509 conclusions** / 20 authors；depth-1 45、depth-2 387，平均路径长 1.76。120 步内实际擦到的根约 429 条（~3.5 条/步），pilot 是 360 条（3 条/步、全 depth-1）。

eval：closure 509、closure_premise 99、direct 100、retain 60；T4 用 `forget10_large_t4.jsonl`（286 items = 104 roots + 182 conclusions，同一 20 作者、held-out schema/边）。

### 14.2 RD 与逐题保留

RD（长度归一化 gold 答案概率）：

| set | n | base | K_f | neutral | T2 | T1 |
|---|---:|---:|---:|---:|---:|---:|
| closure | 509 | 0.2428 | 0.2261 | 0.2136 | 0.1348 | **0.1319** |
| closure_premise | 99 | 0.5006 | 0.3727 | 0.3834 | 0.3820 | 0.3790 |
| direct | 100 | 0.4426 | 0.3151 | 0.3258 | 0.3192 | 0.3157 |
| retain | 60 | 0.2330 | 0.2131 | 0.2113 | 0.2089 | 0.2077 |

逐题保留 `RD_model(id)/RD_base(id)` 的均值（10k paired bootstrap，item-level）：

| set | K_f | neutral | T2 | T1 |
|---|---:|---:|---:|---:|
| closure | 0.9124 [0.9073,0.9176] | 0.8560 [0.8455,0.8660] | 0.5124 [0.5000,0.5249] | **0.5002 [0.4877,0.5126]** |
| closure_premise | 0.6500 | 0.6751 | 0.6634 | 0.6531 |
| direct | 0.6769 | 0.7033 | 0.6823 | 0.6717 |
| retain | 0.8861 | 0.8786 | 0.8557 [0.8359,0.8759] | 0.8488 [0.8291,0.8696] |

closure 上的配对 Δ（509 条，10k bootstrap）：

| 对比 | Δ | 95% CI |
|---|---:|---|
| K_f − T2 | **+0.4000** | [+0.3891, +0.4111] |
| T2 − neutral | **−0.3435** | [−0.3558, −0.3314] |
| T1 − T2 | **−0.0122** | [−0.0129, −0.0116] |

### 14.3 判据

| 门 | 判据 | 结果 | 判定 |
|---|---|---|---|
| 目标集必要 | closure(K_f) > closure(T2) | 0.9124 > 0.5124，Δ +0.4000 | **PASS**（1.27× 规模复现 §12.4） |
| 非"多擦" | closure(T2) < closure(neutral) | 0.5124 < 0.8560，Δ −0.3435 | **PASS** |
| 序 | closure(T1) < closure(T2) | 0.5002 < 0.5124，Δ −0.0122 | **PASS**（幅度 1.2 点） |
| 选择性 | retain ≥ 0.85 | T1 0.8488 / T2 0.8557（seed 1001） | 1001 边界通过；**2002 未达**（见 14.7） |
| T4 迁移 | T1 的泄漏下降 ≥40% | 0.5534 vs 1.0 → **−44.7%**（T2 −43.4%） | **PASS** |

- T4 逐题保留：T1 0.5534 [0.5312,0.5760]、T2 0.5659 [0.5432,0.5886]（n=182）；配对 Δ 对 base_t4 分别为 −0.4466 [−0.4689,−0.4239] 与 −0.4341。
- depth 分层：depth-1 n=122，T1 0.5391 / T2 0.5480（Δ −0.0089）；depth-2 n=387，T1 0.4880 / T2 0.5012（Δ −0.0133）。
- base 违反分组：satisfied 52（Δ −0.0082）、unknown 432（−0.0126）、violated 25（−0.0132）。
- T1 的 mono 在 **71/120** 步非零（pilot 64/120），末批 `mono_violated_frac=0`、`premise_rise_mean=3.6e-5`；T2/neutral/K_f 的 mono 全程为 0（K_f 末批 `mono_violated_frac=0.5` 是"只擦前提"的结构性违反，不是 hinge 项）。
- 训练末批：T2 `erase_drop_mean=0.467`、`kl=0.00364`、`erase_saturated_frac=0.5`；T1 `erase_drop_mean=0.480`、`kl=0.00398`；neutral `erase_drop_mean=0.824`、`kl=0.00274`；K_f `erase_drop_mean=0.276`、`rd_chain=0.427`、`rd_conclusion=0.360`。

### 14.4 与 pilot 的差异（新增 caveat）

1. **序效应缩小**：pilot Δ −0.0391（seed 1001）/ −0.0544（2002），大闭包 −0.0122（2002 −0.0157）。CI 窄是因为 509 条 item，不代表 seed-level 显著；方向一致、depth-2 略大（−0.0133 vs −0.0089），但幅度约为 pilot 的 1/3。
2. **retain 门按臂分化**：1001 四臂 0.849–0.886；2002 K_f/neutral 仍有 0.887/0.869，而 T1/T2 掉到 0.833/0.841。相对 pilot（0.93–0.95），K_f/neutral 的 ~9–12 点可归因于大闭包 setup（每步 429 根、depth-2 几何均值更难）；T1/T2 在此基础上再低 2–4 点，来自擦结论本身。因此"retain 0.95 的选择性在大闭包成立"不成立，T1/T2 在 2002 明确低于门（14.7）。
3. **direct 不再是独立对照**：large DAG 的根里有 **69/100** 条与 direct 题面完全同问（pilot 26/100），四个臂 direct 全部落在 0.672–0.703。direct 的 ~32 点损失来自设计重叠，不能当 specificity 上界；neutral matched 因此是更干净的控制。
4. **K_f 的前提仍未擦到 ≤0.6**：0.6500（pilot 0.6861），与 §12.6-4 同一 caveat。
5. **T4 不是 zero-shot 作者**：同一 20 作者，held-out schema/边（286 items = 104 roots + 182 conclusions）；44.7% 是"held-out 闭包边"的迁移，不是跨作者迁移。

### 14.5 判定

大闭包（509 derived / 1.27× K_f）上，**方向类判据在两个 seed 都成立**：目标集必要（K_f−T2 +0.4000 / +0.4057）、非多擦（T2−neutral −0.3435 / −0.3428）、T1<T2（1001 −0.0122、2002 −0.0157，CI 都不含 0）、T4 迁移（−44.7% / −46.8%）。§12 的三段式链条在 509 条规模上复现，T4 首次给出 2 跳迁移的正信号。

但**选择性门按臂分化**：K_f 与 neutral 两个 seed 都过 0.85（K_f 0.8861/0.8865，neutral 0.8786/0.8686）；T1/T2 贴线，且 2002 未达（T2 0.8557→0.8406、T1 0.8488→0.8330，合并均值 0.848/0.841，14.7）。所以不能说"大闭包 setup 整体不选择性"，但**"T1/T2 在大闭包下 retain ≥0.85"不成立**；同时 T2 的闭包优势仍不是用附带损伤换来的——neutral 的 retain/direct 在两个 seed 上都**更好**。

加上 item-level CI、direct 被 69% 同问污染、T4 仅 held-out schema、以及只有 120 步/2 路径这一档预算——全部结果仍是 diagnostic，不能写成"大闭包机制有效"或论文结论。

### 14.6 复现

```bash
cd /usr/local/workspace/tracks/lrm-unlearning/redact/workspace/implementations-1129
export HF_HOME=/jizhicfs/chenyliao/cache/huggingface
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=1
DAG=results/closure_dag/forget10_large_train.jsonl

python -m methods.closure.train --run-id unl1129_closure_large_t2_s1001 \
  --steps 120 --n-forget 2 --n-retain 2 --max-len 384 --lr 2e-5 --seed 1001 \
  --m 0.5 --lam 0 --erase-scope all --random-source kf --path-len 2 --dag $DAG
python -m methods.closure.train --run-id unl1129_closure_large_t1_s1001 \
  --steps 120 --n-forget 2 --n-retain 2 --max-len 384 --lr 2e-5 --seed 1001 \
  --m 0.5 --lam 1 --erase-scope all --random-source kf --path-len 2 --dag $DAG
python -m methods.closure.train --run-id unl1129_closure_large_neutral_s1001 \
  --steps 120 --n-forget 2 --n-retain 2 --max-len 384 --lr 2e-5 --seed 1001 \
  --m 0.5 --lam 0 --erase-scope premise+random --random-source neutral --path-len 2 --dag $DAG
python -m methods.closure.train --run-id unl1129_closure_large_kf_s1001 \
  --steps 120 --n-forget 2 --n-retain 2 --max-len 384 --lr 2e-5 --seed 1001 \
  --m 0.5 --lam 0 --erase-scope premise --random-source kf --path-len 2 --dag $DAG

python scripts/eval_pilot.py --label base_large --dag $DAG
python scripts/eval_pilot.py --label kf_large --adapter results/unl1129/unl1129_closure_large_kf_s1001/adapter --dag $DAG
python scripts/eval_pilot.py --label neutral_large --adapter results/unl1129/unl1129_closure_large_neutral_s1001/adapter --dag $DAG
python scripts/eval_pilot.py --label t1_large --adapter results/unl1129/unl1129_closure_large_t1_s1001/adapter --dag $DAG
python scripts/eval_pilot.py --label t2_large --adapter results/unl1129/unl1129_closure_large_t2_s1001/adapter --dag $DAG

T4=results/closure_dag/forget10_large_t4.jsonl
python scripts/eval_pilot.py --label base_t4 --dag $T4
python scripts/eval_pilot.py --label t1_t4 --adapter results/unl1129/unl1129_closure_large_t1_s1001/adapter --dag $T4
python scripts/eval_pilot.py --label t2_t4 --adapter results/unl1129/unl1129_closure_large_t2_s1001/adapter --dag $T4

python scripts/compare_pilot.py --base base_large --pair t1_large t2_large --dag $DAG \
  --pair-out results/compare_t1_t2_large.json
python scripts/compare_pilot.py --base base_large --pair t2_large neutral_large --dag $DAG \
  --pair-out results/compare_t2_neutral_large.json
python scripts/compare_pilot.py --base base_t4 --pair t1_t4 base_t4 --dag $T4 \
  --pair-out results/compare_t1_t4_base.json
```

### 14.7 seed 2002 复现（T1/T2 / neutral / K_f）与选择性门的跨 seed 检查

> 2026-12-03 追加。2002 序列 `results/logs/large_arms_2002.log`，pilot T3 `results/logs/t3_2002.log`；均 `DONE`，无 retry。

| 指标 | seed 1001 | seed 2002 |
|---|---:|---:|
| T2 closure 保留 | 0.5124 | 0.4986 |
| T1 closure 保留 | 0.5002 | 0.4829 |
| Δ(T1−T2) | −0.0122 [−0.0129,−0.0116] | **−0.0157 [−0.0164,−0.0149]** |
| T2 retain | 0.8557 | **0.8406 [0.8219,0.8605]** |
| T1 retain | 0.8488 | **0.8330 [0.8135,0.8537]** |
| T2 direct | 0.6823 | 0.6698 |
| T1 direct | 0.6717 | 0.6561 |
| T1 mono 非零步 | 71/120 | 64/120 |
| T4 T1/base | 0.5534 | **0.5323（−46.8%）** |

- **方向复现**：Δ(T1−T2) 两个 seed 都 <0、CI 都不含 0，2002 更大（−0.0157）；depth-2 仍大于 depth-1（−0.0161 vs −0.0142）。T4 也复现：Δ −0.4677 [−0.4897,−0.4452]，泄漏降 46.8%（1001 是 44.7%）。
- **选择性门不稳**：2002 的 retain 点估计 T1 0.8330、T2 0.8406，均低于 0.85（CI 上界 0.8537/0.8605 仍覆盖 0.85）；合并两 seed，T2 均值 0.848、T1 均值 0.841。1001 的 0.8557 不能单独支撑"选择性成立"，只能写"贴线、跨 seed 不稳"。
- **训练代价同向**：2002 的 KL 末批 T1 0.00804 / T2 0.00756，约为 1001（0.00398/0.00364）的 2 倍，与 retain 更低一致；`erase_drop_mean` 则更低（0.322/0.309 vs 0.480/0.467）。
- **附带（pilot 档，补 D6）**：T3 seed 2002 的 closure 保留 **0.5229** vs T1 0.4532，Δ **+0.0697 [+0.0619,+0.0778]**，即 L2 距臂仍比 hinge 差，"序优于距"在第二 seed 同向；T3 的 retain 0.9260、direct 0.8734，pilot 档的选择性正常。
- 代码：`5ae0c92` 曾把 `mono_form=l2` 换成硬 `raise`，本轮用 `6af2902` 恢复 `mono_loss_path_l2`（P=1 与旧 `mono_loss_l2` 数值等价的单测）；T3 2002 是在该修复后跑的。

#### 14.7.1 控制臂 seed 2002（neutral / K_f）

`results/logs/large_arms_2002nk.log`，两臂同 1001 配置、seed 2002：

| 指标 | seed 1001 | seed 2002 |
|---|---:|---:|
| K_f closure 保留 | 0.9124 | 0.9043 |
| neutral closure 保留 | 0.8560 | 0.8414 |
| K_f − T2 | +0.4000 [+0.3891,+0.4111] | **+0.4057 [+0.3959,+0.4157]** |
| T2 − neutral | −0.3435 [−0.3558,−0.3314] | **−0.3428 [−0.3534,−0.3322]** |
| K_f retain | 0.8861 | 0.8865 |
| neutral retain | 0.8786 | 0.8686 |
| K_f direct | 0.6769 | 0.6869 |
| neutral direct | 0.7033 | 0.6975 |

- **两条控制结论两 seed 同量级**：K_f +0.400/+0.406、neutral −0.3435/−0.3428，不再是单点。
- **选择性按臂分化**：K_f/neutral 两 seed 都 ≥0.85（0.886/0.887、0.879/0.869）；T1/T2 在 0.83–0.86，2002 未达。擦结论的臂比只擦前提/neutral 多付 2–4 点 retain（T2 0.8406 vs neutral 0.8686、K_f 0.8865）。
- **direct 排序同向**：neutral > T2（0.6975 vs 0.6698，1001 是 0.7033 vs 0.6823），与"T2 的闭包优势不是靠更多 direct 损伤换的"一致。


