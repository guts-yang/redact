# CLOSURE 缺陷登记表（下一阶段 P0）

> `diagnostic_only / non-claim`。记录 CLOSURE 1129 现有实验的已知缺陷、证据、修复与关闭条件。
> 对应报告：`CLOSURE_REPORT-1129.md` §11（round 3）/§12（round 4）；本表随 P0 更新。

## 0. 状态摘要

| 类别 | 数量 | 说明 |
|---|---:|---|
| 已修复（代码/设计） | 3 | F7 batch 交错、F9 短 span RD、F10 前提未进 erase |
| **P0 已关闭** | **2** | **D1 目标集特异、D2 前提擦除匹配（matched 控制）** |
| 已记录、转后续阶段 | 8 | D4/D5/D7–D13 |
| 环境/数据事实（不修） | 2 | D14 bridge 池不可用、D15 split 嵌套 |
| 本轮新增 caveat | 1 | D16 matched 控制过度损伤 direct/retain（保守控制） |

## 1. 已修复（round 3/4）

| id | 缺陷 | 证据 | 修复 |
|---|---|---|---|
| F7 | batch 交错 append 后按块切片，erase/mono 配对错位 | 旧 `train.py` 的 `[f1,c1,f2,c2,...]` + `slice(0,n)`；旧 T1>T2 不可解释 | 块布局 `[premise|conclusion|retain]` + `premise_item_id` 显式配对；日志首步打印 pairs |
| F9 | 短答案 span 的 RD 近 0（模型用整句回答） | `Kuwait` RD 0.0006 vs `X was born in Kuwait.` 0.51；标注 QA 前提 0.88 vs 合成问法 0.19 | 整句 gold + 标注 QA premise；`gold_claim` 保留 |
| F10 | 前提不在 erase 切片，mono 无靶子 | 旧 pilot 只擦 closure；base premise RD≈0.67 | C_k 含 K_f，前提与结论一起擦（`erase_scope=all`） |

## 2. P0 本轮关闭项

| id | 缺陷 | 证据 | 修复 | 关闭条件 | 状态 |
|---|---|---|---|---|---|
| D1 | 目标集增益=多擦一倍 | K_f closure 0.9374 vs T2 0.4708；T2 擦 2n、K_f 擦 n | `--erase-scope premise+random`：n 前提 + n 随机非闭包 K_f item，同 m/步数/seed；T2 vs matched | matched 跑完；T2 < matched，paired 95% CI 上界 <0 → 目标集特异；否则降级为"多擦" | **closed**：Δ −0.3537 [−0.3816,−0.3265] |
| D2 | 前提擦除强度不匹配 | K_f premise 保 0.686 vs T2 0.740 | matched 臂同样擦 n 前提；报告 premise 保留差 | premise 保留差 ≤0.05，或明确记录 | **closed**：matched 0.5473 vs T2 0.5468 |
| D3 | T3 λ 校准失配 | 实际 mono 均值 0.00213 ≈1.9× T1 的 0.00110 | `mono_activity` 日志解析；报告实际均值；大闭包用归一化 λ | 报告同时给出校准值与实际值；大闭包 λ 归一化 | mitigated（已记录） |
| D6 | T3/K_f 单 seed | 各 1 seed | T1/T2 已两 seed；T3/K_f 补 2002（P3） | 两个 seed 同向 | partial（T1/T2 两 seed；T3/K_f 待补） |

## 3. 转后续阶段（P1–P3）

| id | 缺陷 | 证据/影响 | 计划 |
|---|---|---|---|
| D4 | DAG 只有 depth-1 | `depth_max=1`；无 2 跳 | P1/P2 `path_item_ids`、depth-2/多前提 |
| D5 | 只有 binary premise | `premise_item_id` 单值 | P2 `path_item_ids: list`，旧记录兼容 |
| D7 | eval 覆盖小 | 284 items；大闭包 400–800 | P1/P2 分层抽样 + 最终全量；≤10 min/模型 |
| D8 | 审计手工 | `edges.py` 的 `CANON_*` 手写 20 作者 | P1 自动抽取 + 50 条随机样本 precision≥95% |
| D9 | book premise 是长书名列表 | 残余长度/歧义 | 已用标注 QA 答案；报告偏差；per-title 备选 |
| D10 | retain 锚只有 2 条 | retain10 2 条/步 | P2 用 retain50，n_retain=3–4 |
| D11 | K_f premise 未到 ≤0.6 | 0.686 | 记录阈值未达；控制臂匹配；不硬调 |
| D12 | T4 缺失 | 无 held-out 2 跳 | P3 held-out（整 schema + 20%） |
| D13 | 大闭包 eval 成本 | 400–800 items | P2 分层抽样/流式 |

## 4. 环境/数据事实（不修，记录）

| id | 事实 | 证据 | 影响 |
|---|---|---|---|
| D14 | bridge 池不可用 | `world_facts_perturbed` 117 条、`real_authors_perturbed` 100 条；不含 20 位合成作者的城市（Kuwait 1 条、Astana/Karachi/... 0） | 不再尝试 world_facts/real_authors 当 bridge；大闭包靠合成作者自身的组合模板 |
| D15 | split 嵌套 | forget01 = forget10 前 2 作者；forget05 = 前 10 作者；QA 数 40/200/400 | 只作小规模复现，不当独立扩样；扩样靠 held-out derived |
| D16 | matched 控制的 random extra 是 K_f 注解 QA；大闭包下 direct 与 DAG 根同问 | 小闭包：matched direct 0.6513、retain 0.7369 vs T2 0.8830/0.9507；大闭包：neutral matched direct 0.7033、retain 0.8786 vs T2 0.6823/0.8557，closure 0.8560 vs T2 0.5124 | **closed（2026-12-03）**：neutral matched 的 direct/retain 均不低于 T2，closure 仍高 34.35 点 → T2 的闭包优势不是用 direct/retain 换来的。附带：large DAG 根含 69/100 条与 direct 题面完全同问（pilot 26/100），四臂 direct 全在 0.672–0.703，direct 在大闭包下不再是独立对照，控制以 neutral 为准 |

## 5. P0 验证记录（2026-12-03）

matched run `unl1129_closure_matched_r5_s1001`（120 步，λ=0，`--erase-scope premise+random`，seed 1001）：

| set | K_f-only | matched | T2（all） |
|---|---:|---:|---:|
| closure RD | 0.2840 | 0.2603 | 0.1438 |
| closure 保留（逐题） | 0.9374 | **0.8246** | **0.4708** |
| closure_premise 保留 | 0.6861 | 0.7094 | 0.7399 |
| direct 保留 | 0.8726 | 0.6513 | 0.8830 |
| retain 保留 | 0.9427 | 0.7369 | 0.9507 |

- **D1 closed**：T2 vs matched 的 closure Δ = **−0.3537**，95% CI [−0.3816, −0.3265]；T2 在擦同样 2n 个 item 的情况下远低于 matched。K_f vs matched Δ = +0.1128 [+0.0965,+0.1289]（随机擦除的边际 ~11.3 点，T2 的边际 ~46.7 点）。
- **D2 closed**：matched 的 premise RD 0.5473 vs T2 0.5468，几乎一致。
- **D16 caveat**：matched 的 random extra 是 K_f 注解 QA，direct/retain 被擦到 0.6513/0.7369（T2 是 0.8830/0.9507）。所以 matched 是一个**过度损伤的保守控制**：它在 closure 上更高、在 direct/retain 上更差，T2 的 closure 优势不是用直接/retain 换来的。后续改用 **world_facts/real_authors 的 neutral QA**（217 条，与合成作者无关）；claims.json 会与 closure 源事实纠缠，不用。
- **D16 closed（大闭包 neutral matched，2026-12-03）**：`unl1129_closure_large_neutral_s1001`（λ=0，`premise+random`，neutral 池，seed 1001，120 步）closure 保留 **0.8560** vs T2 **0.5124**，Δ **−0.3435 [−0.3558,−0.3314]**；direct **0.7033** vs T2 0.6823、retain **0.8786** vs T2 0.8557——neutral 在两个附带集上都**更好**，所以 T2 的闭包优势不是用 direct/retain 换来的。seed 2002 同向（0.8414 vs 0.4986，Δ −0.3428 [−0.3534,−0.3322]；retain 0.8686 vs 0.8406）。
- **D16 附带发现（direct 污染）**：large DAG 的根含 **69/100** 条与 direct 题面完全同问（pilot 26/100）；四臂 direct 全在 0.672–0.703（K_f 0.677、neutral 0.703、T2 0.682、T1 0.672），direct 在大闭包下不再是独立对照，specificity 以 neutral matched 为准。
