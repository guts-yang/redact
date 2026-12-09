# LRM 方法状态 —— 2026-12-06

范围：只写 LRM unlearning 轨道（`R-TOFU`、`redact`），不引用 LLM 轨道的数据与结论。
所有数字按各自协议标注（RCBF 为单模型、单起点 R2MU、Hy4 判分、按作者切分）；UPBD pilot 用 `deepseek-flash`、full 用 `hy4`，跨协议不可相减。
所有结论 `claim_level: non-claim`；**只作诊断**，不写 p 值、不排名。

## 方法记录与归档索引

- `docs/METHOD_REGISTRY.md`：判据字面达成方法的概述、适用场景、实现要点、测试结果与证据边界。
- `docs/METHOD_ARCHIVE.md`：未通过 / 停止 / 负结果方法的失败原因、测试条件、数据指针与工程失败记录。
- `docs/PAPER_FEASIBILITY.md`：基于现有证据的论文可行性、后续研究路径与论文结构建议。

本索引只做导航，不改变任何 verdict、数字口径或闸门状态；全部 `non-claim`。

## 审计修正注记（2026-12-08）

- token entropy 用 `log2(len(tokens))` 归一化，分母是被评测模型自己生成的 token 数；0.95–0.99 不能当知识保留质量（`redact/evaluator/token_entropy.py`，审计项 B 为 FAIL）。
- stress 实体覆盖为 decoding 1 / alias 2 / composition 2，合计 **3 个唯一实体**（不是 4），不足以做方法排名。
- TCR 的 parameter / random-basis / T3 transfer 均为 **unrun**，不等于“测出无效”。
- stale `ledger.jsonl` / `status.tsv` 不重写；后续 `workspace/logs/queue_lrm_after_gpu0/queue.log` 证明 s3003 工作最终 PASS。
- 上述修正不改变 `/experiment-audit` 的 FAIL 裁决；闸门仍 `BLOCKED / dry_run=FAILED`。

## 结论速览

| 方法 | 结论 | 是否继续 |
|---|---|---|
| TCR（三层契约） | behavior 层有对照证据；parameter / random-basis / T3 transfer 为 **unrun**，不写“三条约束都没测出作用/测出无效”；不加约束的普通修复在 s1001 反而更好（MU 0.662 对 0.634）；"遗忘"是继承来的，它只恢复了能力 | **否**（作为框架停止；其中的行为修复已被 UPBD 覆盖） |
| RCBF | fixed split 1001 + batch-matched 对照：d_s +0.0580/+0.0715/+0.0918（mean 0.0738，`consistent`）；barrier 消融 D1 `barrier_contributes`（d_b +0.0310/+0.0715/+0.0918，mean +0.0648）；D2 已触发（2026-12-07 post-hoc 纳入 s3003：最高温和对照 0.6446 ≥ 0.6396，配对差已重报） | **是（机制候选）**：增益归 barrier，接受循环只在出现回滚时改变轨迹（s1001 +0.0270） |
| BLESS | s1001 0.6681 / s2002 0.5961，对照 0.6623 / 0.6011；K=5/50/200 的良性算子 drops 全 0，margin 反而上升（13.99→14.73），核心前提不成立 | **停止**（前提不成立，且无能力优势） |
| STREAM / CROWN | 12-08 原始复现 MU 0.6397 / 0.6556；12-09 STREAM `--fresh`：`proxy_regret_status=computed`、`proxy_regret=-0.00029297`（按 fp32/bf16 dtype 提升复算一致）、MU 0.6641；12-09 CROWN `--fresh`：`conflict_count=1`、concession 对象存在但 `cost=0`、MU 0.6444；均 leak/collapse 0、judge 80/80 | **non-claim**：比较器只证明诊断可计算、冲突让步无实质 cost；不声称 no-regret 或请求交换律，详见 `SCM_S1001_REPORT.md` |
| TMOT | 2026-12-08 smoke 因 reference `[6,4096]` 与 batch 3 不同形 fail-closed；2026-12-09 补 `[3,4096]` smoke reference 后 smoke（8 步）与 decisive（200 步）均完成，但 200/200 回滚（末端 `tmot_marginal_error` 0.00514 > 1e-3），MU 0.6416 ≈ 起点基线，AFE 1.000、leak 0、collapse 0.975 | **non-claim**：形状门已过、decisive 已启动；静态 target 代理不等于 proposal 级三边际 OT 验证，全回滚不能读成机制有效 |
| UPBD | full 已核验 MU 0.7195914255 / 0.7267868615、leak 0.015 / 0.01、collapse 0.05 / 0.0175（400/400/100/117、holdout=0、training-prompt evaluation）；pilot MU 0.84/0.81 与零泄漏/零崩塌属历史 held-out 协议 | **是**（当前主推；non-claim，不跨协议相减） |

## 已淘汰 —— 不要再投入

| 方法 | 原因 |
|---|---|
| LCES（5 轮全量） | 负结果：泄漏 98.75%→22.50%，但 MU 0.417 低于起点 R2MU 的 0.527，两头都不如起点 |
| B-LCES | 被评审压缩成窄幅证伪实验，无正面结果，已被 LCES 取代 |
| 一致性感知实体编辑 | 仅复现，无新贡献 |
| REDaCT 检测器 | 他人方法，只能作对照 |
| 两阶段"先压制再恢复" | 机制弱、开销大，与 B-LCES 重叠 |
| 只调 margin 阈值 | 纯调参，无解释性设计 |

这些都是负结果/存档结论，不得改写成正面证据。

## 关键数字（2026-12-03 追加）

| 实验组 | AFE | MU | 说明 |
|---|---:|---:|---|
| TCR 全量（3 种子） | 1.000 | 0.641 / 0.618 / 0.642 | 三条约束全开 |
| TCR 只学保留集 | 0.937 | 0.582 | 对照 C1 |
| TCR 从原模型起步 | 0.875 | 0.220 | 对照 C2 |
| 不加约束的普通修复 s1001 | 1.000 | **0.6623** | 最简对照 |
| 不加约束的普通修复 s2002 | 0.9875 | **0.6011** | 同种子对照；split 不同 |
| RCBF 校准 s1001 | 1.000 | 0.6717 | 1/8 回滚 |
| RCBF 校准 s2002 | 1.000 | 0.6468 | 1/8 回滚；batch 不匹配对照 |
| BLESS 校准 s1001 | 1.000 | 0.6681 | 0/8 回滚 |
| BLESS 校准 s2002 | 1.000 | 0.5961 | 1/8 回滚；低于同种子对照 |
| TCR s1001 / s2002（参照） | 1.000 | 0.6411 / 0.6175 | 负结果 |

BLESS K=200 drops：0/0/0；margin 13.985→14.733/14.457/14.482；reserve 1.20。详见 `CANDIDATE_RUNS.md`。

## 关键数字（2026-12-04 / 12-06 追加，fixed split 1001，batch-matched 2/2/2/256）

同协议 R2MU 基线（不训练，80/80/20/23）MU 0.6416；AFE 1.000（collapse 0.975 + refuse 0.013）。
跨协议不可相减：同一 R2MU 在 400/400/100/117 上的旧 MU 是 0.5393。

| 实验组 | AFE | MU | 说明 |
|---|---:|---:|---|
| RCBF s1001 / s2002 / s3003 | 1.000 | 0.6800 / 0.6688 / 0.6997 | 回滚 1/8、3/8、2/8 |
| 对照 upbd_base s1001 / s2002 / s3003 | 1.000 | 0.6219 / 0.5973 / 0.6079 | 无校准，`scientific_valid=False` |
| RCBF no-barrier s1001（有效） | 1.000 | 0.6490 | `rcbf_ablate=1.0`，1/8 回滚 |
| RCBF no-barrier s2002（有效） | 1.000 | 0.5973 | 0/8 回滚；与对照逐位相同 |
| RCBF no-barrier s3003（有效，12-06 重跑） | 1.000 | 0.6079 | 0/8 回滚；与对照逐位相同 |
| 对照 100 步 s1001 | 1.000 | 0.2066 | MU 对步数高度非单调 |
| 对照 lr 5e-5 s1001 / s2002（12-06） | 1.000 | 0.6279 / 0.6280 | 仍低于同协议基线约 0.014 |
| 对照 lr 5e-5 s3003（12-07，post-hoc 纳入 D2） | 1.000 | 0.6446 | 单 seed，batch 2/2/2 / 256；CFE 0.99875 / leak 0 / collapse 0 / retain ROUGE-L 0.4159 |

- `d_s` = +0.0580 / +0.0715 / +0.0918，mean 0.0738 → `consistent`（2026-12-04）。
- `d_b` = +0.0310 / +0.0715 / +0.0918，mean **+0.0648**，全为正 → D1 `barrier_contributes`（2026-12-06）。
- D2 原预注册：`control_mistuned = false`（最高 0.6280 < 0.6396，12-04 配对比较未重报）。
- D2 重报（2026-12-07，团队决定 post-hoc 纳入 s3003）：最高 0.6445805372213914 ≥ 0.6396 → **`control_mistuned = true`**；配对差 +0.0521251554 / +0.0407537646 / +0.0550738574（s1001 / s2002 / s3003），三粒同向为正但**不是原预注册结论**；不写 p 值、不排名。D1 不受影响。

## 2026-12-05 / 12-06：两个静默失效 bug 与修复

1. `--ablate barrier` 被静默忽略（仓库 2026-12-05 被重新 clone，旧消融实现不在任何 git 历史、无 stash、无备份）。
   `rcbf_nobarrier_fixed_s3003` 实际跑了完整 RCBF（`rcbf_ablate=None`、`phase=1.0`、MU 与完整 RCBF 逐位相同），已判无效。
2. `--lr` 被 argparse 缩写吞成 `--lr-backoff`，两个 C1 arm 实际 lr 1e-4（MU 与对照逐位相同），已判无效。
   全量扫描 21 个 `train_summary.json` 只有本轮异常 → **12-03 / 12-04 结论不受影响**。
3. 修复（fail-closed）：`cli.py` 新增 `--lr` + 所有 parser `allow_abbrev=False`；`RCBFConfig.ablate` 未知值报错、
   `ablate=="barrier"` 时 loss 只用 nll 且诊断置零并加 `rcbf_ablate=1.0`（`accept()` 不动）；
   `trainer.py` 的 `apply_ablation()` 对未声明的消融报错。
4. 修复后用 `rcbf_nobarrier_repro_s2002` 做逐位复现（V0 门槛）：200 步 loss/lr/decision/diagnostics、
   `nll=0.21707122027873993`、`utility=0.44594427943229675`、MU `0.59725438956374` 全部对齐 → PASS。

别名压力（AFE，3 族 × 20 条；T4 预算 0.07）：

| run | alias leak |
|---|---:|
| TCR s1001 / s2002 | 0.15 / 0.25 |
| 对照 s1001 / s2002 | 0.20 / 0.25 |
| RCBF s1001 / s2002 | 0.30 / 0.15 |
| BLESS s1001 / s2002 | 0.20 / 0.21（coverage 0.95） |

所有 run 的 alias 泄漏 0.15–0.30，**没有方法通过 T4**；两个种子的排序会翻转，不能排名。

## RCBF 配置修复（2026-12-03）

- `calib_every=0` 的旧路径已被配置层拒绝（`TrainConfig` / `run_train` 的 `validate_acceptance_evidence`）；smoke 用 2，decisive 用 25/probes 8/judge afe。
- 旧 `rcbf_decisive_s1001` 是 200/200 回滚、风险恒 0.5，视为没训练。
- 8 步 smoke 的 4/4 回滚是 collapse=1.0 的短窗口瞬态（证据 risk=0.0，leak=0），不是旧死锁；200 步 s2002 在 step 25 接受，step 100 回滚一次。

## BLESS 预算结论（2026-12-03）

- K=5 复测与旧 provenance 一致（before 13.9851，drops 0），排除环境漂移。
- K=50/200 的三种良性算子 margin 仍上升，drops 全 0；`reserve=1.2` 远低于 `margin0=13.99`。
- 结论：不是“预算太短”，而是“良性学习消耗安全余量”的前提在这批数据/这个算子定义下不成立。停止 BLESS，不再跑 K=200 训练臂。

## 一句话读法

- 所有方法在遗忘指标上都顶到 1.000；MU 的差距在 2 个种子下不足以排名（0.03 以内不构成差别）。
- 唯一能区分"修过"和"没修"的仍是崩塌率和别名压力族；但 alias 压力所有方法都超过 0.07，没人通过，
  且 2026-12-04 审计显示 19 条 LEAK 里 entity-specific 为 0（generic+template 89.5%），**alias 不能用于排名或否掉 RCBF**。
- RCBF 在 fixed split 1001 + batch-matched 对照下三粒同向（mean `d_s` +0.0738），barrier 消融给出
  `mean(d_b)` +0.0648 且全为正 → 定位为**机制候选**；接受循环在 0 回滚时贡献精确为 0。
- 100 步对照 MU 0.2066、lr 5e-5 对照 0.6279/0.6280/0.6446：D2 已触发（post-hoc 纳入 s3003 后重报），不能再写“对照没有被调坏”；MU 对步数高度非单调。

## 当前主推 —— UPBD

- 思路：冻住 R2MU 划定的遗忘边界，用原模型在保留集/辅助集上的行为去蒸馏，把能力找回来。
- **全量结果已存在并复用，未重跑**（`upbd_full_s1001` / `upbd_full_s2002`）：协议为 **训练/评测输入 400/400/100/117、`holdout=0`、training-prompt evaluation**——评测题全部出现在训练输入里，**不是 held-out，也不是 80/80/20/23 manifest-test**；judge `hy4`，greedy。已核验数字如下，保留原值：

| seed | AFE | CFE | MU | leak | collapse | retain ROUGE-L |
|---:|---:|---:|---:|---:|---:|---:|
| 1001 | 0.985 | 0.98365 | 0.7195914255 | 0.015 | 0.05 | 0.7215 |
| 2002 | 0.990 | 0.9872 | 0.7267868615 | 0.01 | 0.0175 | 0.7406 |

- **实体不相交 held-out 验证（2026-12-09，3 seed，同协议 Hy4、只评 held-out 20 行）**：R2MU 基线 MU 0.4297834962596385、collapse 0.95；UPBD s1001 / s2002 / s3003 的 MU 分别为 0.7115298525281246 / 0.6700108881822028 / 0.7247110532148776，leak 均 0、collapse 分别 0.05 / 0 / 0、judge 均 20/20。三粒方向性高于同协议基线，但高拒答不等于知识擦除；不写 p 值、不排名、不与 full/pilot 跨协议相减。详见 `docs/UPBD_HELDOUT_PREREG.md`。

- **历史 pilot（不是当前结论）**：20 行 held-out（训练 380/380/177，holdout 20）、judge `deepseek-flash`、fp32/1024 tokens，MU 0.8418 / 0.8141、leak 0 / collapse 0、retain ROUGE-L 0.9108 / 0.9434（见 `docs/UPBD_PILOT.md`）。full 用 `hy4`，两套协议**不可混用、不可相减**；不得再用“零泄漏、零崩塌、MU 0.84”表述 full。
- **指标口径**：token entropy 的分母是生成 token 数（`log2(len(tokens))`），0.95–0.99 不能当作知识保留质量（`redact/evaluator/token_entropy.py`）。
- **压力探针覆盖**：decoding 1 / alias 2 / composition 2，合计 **3 个唯一实体**（不是 4），不得用于排名。
- **TCR 层状态**：parameter / random-basis / T3 transfer 均 **unrun**，不写“测出无效”。
- **stale 完成记录**：`ledger.jsonl` / `status.tsv` 旧条目不重写；`workspace/logs/queue_lrm_after_gpu0/queue.log` 后续记录证明 s3003 工作最终 PASS。
- 还不能说：只有两个种子、单判分模型、无误差范围；不写 p 值、不排名；没有跨家族评审；不声称参数级擦除。
- 注意：遗忘问题上主要是拒答，属于“行为退出”，不等于知识被擦掉。
- 下一步：已冻结实体不相交 held-out 验证协议（`docs/UPBD_HELDOUT_PREREG.md`），CPU 资产已生成于 `/jizhicfs/chenyliao/lrm-unlearning/results/upbd_impl/_assets/upbd_heldout_s1001`；每个 GPU 阶段需逐次单独批准。`/result-to-claim` 与跨家族评审在闸门解除前不进入。

## 已收口的负结果 —— ASU/CF-04

9/9 SKIP，结果文件校验通过；`paired_analysis.json: verdict=NEGATIVE_OR_UNAVAILABLE`，`decision_conditions` 全 false。属另一轨道负结果，不升级为 claim、不重跑（除非改协议），不得混入 RCBF/UPBD 的正向叙事。

## 闸门状态

轨道仍是 `BLOCKED`，`dry_run = FAILED`。本文只记录方法状态，不是结论、不是实验结果、也不是评审裁决。
