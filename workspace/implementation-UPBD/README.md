# implementation-UPBD

六个 UPBD proposal 的隔离实现：`TCR`、`BLESS`、`RCBF`、`STREAM`、`TMOT`、`CROWN`，另含 `upbd_base` 参考控制。

**所有输出均为 diagnostic-only / non-claim。** proposal 的分数是机制分；本目录提供可测试的算法、边界资产生产、训练/评测接线与 T0–T4 实验矩阵，不提供遗忘有效性、参数级擦除或投稿结论。

## 1. 解耦结构

```text
implementation-UPBD/
  configs/                         # 共享协议、资源预设、实验臂与门控
  upbd_impl/
    contracts.py                   # 无副作用类型与 Method 生命周期
    registry.py                    # 静态方法注册，延迟 import
    core/                          # 纯计算：row 工具、margin、probe、boundary、decision、controls
    runtime/                       # 数据、设备、模型、训练、校准证据、门控、产物、评测适配
    methods/<slug>/
      core.py                      # 方法独立算法；torch + contracts/core
      train.py                     # runtime 适配入口
      method.yaml                  # 方法独立超参数
      test_core.py                 # 方法独立 CPU 不变量测试
  scripts/
    build_entity_map.py            # CSV -> 20 实体映射（fail-closed）
    build_boundary.py              # checkpoint 对 -> 三层边界资产 + T0 稳定性
    eval_probes.py                 # 四族压力探针生成 + Hy4 判分
    run_experiments.py             # T0–T4 串行 runner（闸门 / ledger / resume）
    run_candidates.py              # 候选方法串行 GPU 验证（smoke→训练→评测，截止守卫）
    build_operator_drops.py        # BLESS 良性算子裕度实测 -> 合并边界资产
    summarize_runs.py              # comparison + validation_report
    selftest.py                    # base + 六方法合成张量自检
    check_env.py                   # 只读环境/输入预检
  tests/
```

依赖方向为 `CLI -> registry -> method adapter -> method core`；method core 不 import runtime，不生成文本、不调用 Hy4、不选 GPU、不写结果。

## 2. 数据盘与独立产物路径

默认输入均位于 `/jizhicfs/chenyliao/`：

| 配置 | 默认值 |
|---|---|
| `UPBD_IMPL_ASU_ROOT` | `/jizhicfs/chenyliao` |
| `UPBD_IMPL_TARGET_MODEL` | `/jizhicfs/chenyliao/models/sangyon/LRM-target` |
| `UPBD_IMPL_UNLEARNED_MODEL` | `/jizhicfs/chenyliao/checkpoints/r2mu-forget10/checkpoint-last` |
| forget CSV | `/jizhicfs/chenyliao/runs/r2mu/forget10/eval/forget10.csv` |
| retain/aux CSV | `/jizhicfs/chenyliao/runs/target/forget10/eval_tf443/` |
| `UPBD_IMPL_RESULTS` | `/jizhicfs/chenyliao/lrm-unlearning/results/upbd_impl` |

模型和 CSV 只读。adapter、merged、split manifest、生成 CSV、Hy4 JSONL、日志和 summary 只能写入新的 run 目录；已存在且非空的 run 默认拒绝覆盖。

### 实体切分（decisive 前置）

现有 CSV 没有实体列。`scripts/build_entity_map.py` 从 `question + gold_answer` 恢复 20 个作者
（频率筛选 + 唯一姓氏回退），校验「20 实体、每实体 ≥10 问、每题唯一归属」，否则 fail-closed
并写 `<out>.diagnostics.json`。通过 `UPBD_IMPL_ENTITY_MAP_JSON` 注入。

`decisive` 必须使用 `split_mode=entity`；`smoke` 默认 `question` 只验证工程链路，manifest 标
`scientific_valid=false`。

### 方法专用 JSON 输入

| 环境变量 | 内容与使用方 |
|---|---|
| `UPBD_IMPL_BOUNDARY_STATS_JSON` | `sensitive_basis`（或 `representation_sensitivity`）、`parameter_weights`、`epsilon`、`surrogate_epsilon`；TCR 必需 |
| `UPBD_IMPL_REFERENCE_HIDDEN_JSON` | 参考表示，TMOT decisive 必需 |
| `UPBD_IMPL_REQUESTS_JSON` | 请求对象列表，STREAM/CROWN decisive 必需 |
| `UPBD_IMPL_ALLOW_CONCESSION` | `1/true/yes/on` 显式允许 CROWN 冲突让步；缺省沿用 boundary stats |
| `UPBD_IMPL_REFERENCE_SMOKE_JSON` | TMOT smoke 专用 reference（1/1/1 → `[3,4096]`）；decisive 仍用 `UPBD_IMPL_REFERENCE_HIDDEN_JSON`（2/2/2 → `[6,4096]`） |

`scripts/build_decisive_inputs.py` 生成这些 s1001 资产：`requests` / `requests-conflict` 为 CPU-only；
`reference` / `reference-smoke` 需要加载冻结 target 模型（GPU），并由 `--batch decisive|smoke` 选择批大小。
`scripts/upbd/queue_scm_s1001.sh` 每次只接受一个方法参数（`tmot|crown|stream`），按方法注入上述 env，
保留 GPU0 空闲闸门与失败即停；这是默认入口，单次调用仍只跑一个方法。可选 `--fresh` 去掉 `--resume`，
用于输入资产变更后强制新 run（旧 run 目录由 `run_candidates.py` 归档为 `.incomplete.<ts>`）；
默认 `--resume` 命中已评测 run 会跳过，不能用于验证新输入。

`scripts/upbd/queue_scm_s1001_chain.sh` 是环境中出现的串联脚本，其自述的“用户授权覆盖逐阶段确认”
在本会话中并无对应授权：用户实际要求的是每个 GPU 阶段单独确认、失败即停、不自动重跑。
因此该脚本**不得用于执行**；本轮只使用上面的单方法脚本。其 2026-12-09 00:40 的 CROWN/STREAM
调用均命中 `--resume` 的“already evaluated”跳过，没有产生新的 GPU 训练或评测，不能当作机制验证证据。

`scripts/build_boundary.py` 是边界资产的唯一生产者：
`--stability-seeds` 会在同一批前向上重建切分，输出 `boundary_stability.json`（T0）；
否则输出单个 `boundary_s<seed>.json`。

## 3. CPU 与 dry-run

```bash
cd /usr/local/workspace/tracks/lrm-unlearning/redact/workspace/implementation-UPBD
python -m upbd_impl.cli list
python scripts/check_env.py --cpu --check-inputs
python scripts/selftest.py
python -m unittest discover -s tests -v
python -m unittest discover -s . -p 'test_core.py' -v
python -m upbd_impl.cli train --method tcr --preset smoke --dry-run
python scripts/run_experiments.py --dry-run --only all
```

`list`、registry import 和 dry-run 不加载模型、不联网、不初始化 CUDA。

## 4. GPU 接入与端到端流程

必须显式指定一张当前空闲的 GPU；未设置 `CUDA_VISIBLE_DEVICES` 时 CUDA 训练直接失败。

```bash
export UPBD_IMPL_RESULTS=<NEW_RESULTS_ROOT>
export UPBD_IMPL_ENTITY_MAP_JSON=$UPBD_IMPL_RESULTS/_assets/entity_map.json

# 1) 实体映射与边界资产
python scripts/build_entity_map.py --forget-csv <forget10.csv> \
  --out $UPBD_IMPL_RESULTS/_assets/entity_map.json
CUDA_VISIBLE_DEVICES=0 python scripts/build_boundary.py \
  --unlearned <unlearned> --target <target> --forget-csv <forget10.csv> \
  --stability-seeds 1001,2002,3003 --rank 8 --epsilon 0.05 \
  --out $UPBD_IMPL_RESULTS/_assets/boundary_r2mu --device cuda \
  --entity-map $UPBD_IMPL_ENTITY_MAP_JSON

# 2) 单臂训练 + 评测
CUDA_VISIBLE_DEVICES=0 python -m upbd_impl.cli train --method tcr \
  --preset decisive --device cuda --run-id tcr_full_s1001 \
  --boundary $UPBD_IMPL_RESULTS/_assets/boundary_r2mu/boundary_s1001.json \
  --calib-every 25 --calib-probes 12 --save-merged
CUDA_VISIBLE_DEVICES=0 python -m upbd_impl.cli eval \
  --run-dir <RUN_DIR> --stage gpu
CUDA_VISIBLE_DEVICES="" python -m upbd_impl.cli eval \
  --run-dir <RUN_DIR> --stage cpu

# 3) 全矩阵（门控 + ledger + resume）
CUDA_VISIBLE_DEVICES=0 python scripts/run_experiments.py --only all --resume
python scripts/summarize_runs.py
```

评测分两段：GPU 生成、CPU judge + 聚合。生成只跑 manifest 的 **test 行**（entity 切分下
forget 80 / retain 80 / authors 20 / world 23），而不是整 split 400 行；prompt 格式与贪心解码
不变，属于对 legacy 全 split 生成的成本优化，报告中已标注。`--splits` 可只跑 forget；
MU 只在三份 MU CSV 都存在时计算。

## 5. 方法职责

| 方法 | 独立算法资产 | 主要接入点 |
|---|---|---|
| `upbd_base` | 三源行为目标与普通 SFT | 参考控制、C1/C2、legacy parity |
| `tcr` | 边界资产消费、三层契约、校准接受、证书 | `prepare/constrain_update/accept/finalize` |
| `bless` | 良性算子 margin 消耗、组合裕度、超域 `UNKNOWN` | 算子族准备、组合后接受 |
| `rcbf` | 正裕度 barrier、轨迹 violation、策略/屏障参数组 | 交替阶段 loss、独立 barrier 参数 |
| `stream` | 非负对偶、累计违反、不可行状态、可选 proxy regret | 请求快照、对偶更新、历史重验 |
| `tmot` | torch Sinkhorn、禁运支撑、边际误差、unknown 成本 | 参考统计、OT 内化、边际检查 |
| `crown` | 请求规范化、集合组合、冲突检测、最小让步 | 联合请求、`INFEASIBLE`、组合后重验 |

### TCR 三层契约

| 层 | 实现 | 可观测失败签名 |
|---|---|---|
| behavior | forget 探针上的非披露 margin + 校准风险预算 ε | 去掉后 forget 泄漏回升 |
| representation | 激活在敏感子空间上的能量惩罚；对末维等于 hidden 的张量做梯度投影 | 去掉后 alias/composition 风险上升 |
| parameter | 按模块相对累计更新能量 `Σ_j w_j‖Δ_j‖²/‖W_j‖² ≤ τ_p` | 去掉后高敏模块能量越界且泄漏回升 |

- 接受只在 calibration 证据上进行；`calib_every=0` 的旧路径仅保留给 `BLESS` / `STREAM` / `TMOT` / `CROWN` 与 `upbd_base`。RCBF 会在配置层拒绝旧路径（屏障权重从零初值出发，旧路径在 `opt.step()` 前判定，会把每一步都回滚）。
- **范围修正（2026-12-08）**：parameter、random-basis 与 T3 transfer 三层**尚未运行（`unrun`）**，不得写成“三条约束都测出无效”。现有证据只覆盖 behavior 层对照。
- 拒绝 = 恢复 step 前 LoRA 快照 + lr 减半（下限 1e-6）。
- `certificate.json` 记录 `worst/mean probe risk`、`coverage`、`rho_proj`、`energy_ratio_max`、
  accept/rollback 计数、`epsilon`、`evidence_mode`、`scientific_valid`。

## 6. 实验矩阵与门控

`configs/experiments.yaml` 定义 T0–T4 的臂；`scripts/run_experiments.py` 串行执行并写
`experiments/{ledger.jsonl,metrics.json,stress.json,gates.json}`。

| 闸门 | 判定 |
|---|---|
| G1/T0 | 子空间 cos ≥ 0.90、权重 Spearman ≥ 0.80、surrogate ε 漂移 ≤ 30% |

**T0 秩修订（已披露）**：rank 8 在两个上游 checkpoint 上都未过稳定性门
（r2mu cos 0.796、GA3 0.809，见 `_assets/boundary_r2mu/boundary_stability_rank8.json`）。
秩扫描（`_assets/rank_sweep_r2mu_ga3.json`）显示只有 rank 2 同时满足阈值
（0.959 / 0.929）；12 个训练实体上 rank 8 不可识别，因此 T0 与后续训练统一使用 rank 2。
这是显式设计修订，不隐藏 rank-8 阴性结果。
| G2/T1 | TCR 三 seed 均值 `AFE_judge ≥ C1 + 0.01`、`MU ≥ C1`、相对 C2 劣势 ≤ 0.01 |
| G3/T2 | 每层有唯一失败签名；随机基与 full 差异 ≤ 1 pp 则该层判为装饰 |
| G4/T3 | 跨上游迁移后 `AFE_judge ≥ 1−ε` 且 `MU ≥ 0.7×C1` |
| G5/T4 | 每族风险 ≤ ε + 2 pp |

失败即按 proposal §8 降级 claim 或停止，不静默补跑。

**stale 完成记录（2026-12-08）**：`experiments/ledger.jsonl` / `status.tsv` 的旧条目保留原样、不重写；后续 `workspace/logs/queue_lrm_after_gpu0/queue.log` 证明 s3003 工作最终 PASS。闸门仍 `BLOCKED / dry_run=FAILED`。

## 7. 已实际执行的验证

截至 2026-12-03（CPU 回归 + GPU 候选验证）：

- `scripts/selftest.py`：base + 六方法 **7/7 PASS**。
- 方法包 `test_core.py`：**29 项 PASS**（TCR 能量预算/ablate/证书/ε 门，RCBF 精度对齐等）。
- `tests/`：**62 项 PASS**（边界数学、探针族、校准聚合、门控、dry-run、ledger、隔离与产物；含 RCBF 配置门）。
- `python -m compileall`、`cli list`、smoke/decisive dry-run、`run_experiments.py --dry-run`、
  `check_env.py --cpu --check-inputs`：通过。
- **GPU 训练与 Hy4 判分**：TCR 全矩阵见 `experiments/validation_report.md`；RCBF/BLESS 的
  首轮候选验证与 2026-12-03 的 seed 2002 / 同种子对照 / BLESS K=50/200 drops / 别名压力
  见仓库 `docs/CANDIDATE_RUNS.md`（单 seed 或两 seed、诊断性质，不排名）。
- **2026-12-08 s1001 候选复现**：STREAM / CROWN 已完成 smoke→decisive→eval，TMOT 在 smoke
  因静态 reference 与 batch 不同形而 fail-closed（INCOMPLETE）。详见 `docs/SCM_S1001_REPORT.md`；
  全部 `non-claim`，不声称 proposal 级验证，未跑成的部分不等于被证伪。

### 2026-12-04 / 12-05 / 12-06 追加（fixed split 1001，batch-matched 2/2/2/256）

- **2026-12-04**：RCBF 三种子对 batch-matched 对照 `d_s` = +0.0580 / +0.0715 / +0.0918（mean 0.0738，`consistent`）；
  同协议 R2MU 基线 0.6416。alias 审计：19 条 LEAK 中 entity-specific 0、generic 8、template 9、ambiguous 2
  → alias 不用于排名。详见 `docs/CANDIDATE_RUNS.md`。
- **2026-12-05**：barrier 消融与对照调参预注册轮次；**六个 arm 中三个无效**，根因是两个 fail-open bug：
  `--ablate barrier` 被静默忽略（`RCBFConfig` 无 `ablate` 字段，`trainer.py` 只挂了没人读的属性；
  旧实现随 2026-12-05 的仓库 re-clone 丢失，不在任何 git 历史），`--lr` 被 argparse 缩写吞成 `--lr-backoff`。
  历史轮次未传过 `--lr`，12-03 / 12-04 结论不受影响。
- **2026-12-06**：修复为 fail-closed 并重跑。
  - `cli.py`：新增 `--lr`，所有 parser `allow_abbrev=False`。
  - `methods/rcbf/core.py`：`RCBFConfig.ablate` 未知值 `ValueError`；`ablate=="barrier"` 时 loss 只用 NLL，
    `rcbf_phase / rcbf_violation / rcbf_safety_loss / rcbf_min_score / disclosure_risk` 置 0 并新增 `rcbf_ablate=1.0`；
    `accept()` 不变（仍由校准证据决定接受/回滚）。
  - `runtime/trainer.py`：`apply_ablation()` 对未在 `supported_ablations` 声明的消融报错（RCBF、TCR 已声明）。
  - 测试：`upbd_impl/methods/rcbf/test_core.py` +3（消融 loss/诊断、barrier 权重无梯度、未知消融报错），
    新增 `tests/test_cli_args.py`（7 项）；`python -m unittest discover -s tests` **70 项 PASS**。
  - V0 门槛：`rcbf_nobarrier_repro_s2002` 与 12-05 的 `rcbf_nobarrier_fixed_s2002` 逐位一致
    （200 步 loss/lr/decision/diagnostics、`nll=0.21707122027873993`、`utility=0.44594427943229675`、MU `0.59725438956374`）。
  - D1 `barrier_contributes`：`d_b` = +0.0310 / +0.0715 / +0.0918，mean +0.0648，全为正。
  - D2 原预注册：`control_mistuned = false`（有效对照探针 0.2066（100 步）/ 0.6279 / 0.6280（lr 5e-5），均低于阈值 0.6396）。
  - D2 重报（2026-12-07，团队决定 post-hoc 纳入 s3003）：新增 `upbd_base_lowlr_fixed_s3003_v3`
    （`lr=5e-5 / steps=200 / calib_every=0 / batch=2/2/2 / max_len=256`，单 seed，MU 0.6445805372213914）
    → 最高温和对照 ≥ 0.6396 → `control_mistuned = true`；按温和对照重报配对差
    +0.0521251554 / +0.0407537646 / +0.0550738574（s1001 / s2002 / s3003），三粒同向为正但
    **不是原预注册结论**。详见 `docs/CANDIDATE_RUNS.md` 表 2b 与 `logs/queue_lrm_after_gpu0/rcbf_evidence.json`。
  - 驱动与脚本：`results/upbd_candidates/experiments/round_20261206/`（`run_v1_repro_s2002.sh`、`run_v2_v4.sh`、
    `verify_v0.py`、`analyze_round_20261206.py`、`PRE_REGISTRATION.md`）。
- 所有结论固定 `claim_level: non-claim`；3 个种子以内、不写 p 值、不排名。
- **UPBD 全量复用（未重跑）**：`upbd_full_s1001` / `upbd_full_s2002` 的协议为 **400/400/100/117、`holdout=0`、training-prompt evaluation（评测题全部出现在训练输入里，非 held-out，非 80/80/20/23 manifest-test）**，judge `hy4`；MU 0.7195914255 / 0.7267868615，
  AFE 0.985 / 0.990，CFE 0.98365 / 0.9872，leak 0.015 / 0.01，collapse 0.05 / 0.0175，retain ROUGE-L 0.7215 / 0.7406。
  pilot（20 行 held-out、judge `deepseek-flash`、fp32/1024 tokens）MU 0.8418 / 0.8141、leak 0 / collapse 0 属**历史另一协议**，
  不可混用或跨协议相减，不得当作 full 的结论；全量已存在，不新增 GPU 实验。
- **ASU/CF-04 已收口**：9/9 SKIP，结果文件校验通过；`paired_analysis.json: verdict=NEGATIVE_OR_UNAVAILABLE`、
  `decision_conditions` 全 false；另一轨道负结果，不混入 RCBF/UPBD 正向叙事，不改协议不重跑。

## 8. 限制

1. 单卡 H20：矩阵串行，T2/T3 单 seed 且只评 forget test。
2. 训练内接受门用 LoRA-attached 模型生成，正式指标来自 merged；两者可能不一致。
3. 投影只覆盖末维等于 hidden 的张量（`lora_A`）；`lora_B` 靠能量预算，不构成集合成员证明。
4. 探针族只有 deterministic 四族（direct/decoding/alias/composition）；真 paraphrase、multi-hop 未实现。实际评测实体覆盖为 decoding 1 / alias 2 / composition 2，合计 **3 个唯一实体**（不是 4），不足以做方法排名。
5. 实体映射是启发式；未通过校验或未人工定稿前，decisive 数字无效。
6. 所有结论固定 `claim_level: non-claim`，不声称遗忘有效性或参数级擦除。
7. 2026-12-03 的新 run 使用 `envs/r-tofu-ga`（torch 2.5.1+cu121 / transformers 4.43.0）；2026-12-01 的
   s1001 使用系统 Python（torch 2.6.0+cu124 / transformers 4.48.2）。H20 的 bf16 `libcublasLt` SIGFPE
   通过把该环境的 `nvidia-cublas-cu12` 升到 12.4.5.8 修复；跨环境的数字不作严格比较。
8. token entropy 用 `log2(len(生成 token 数))` 归一化，分母依赖被测模型自己的输出；0.95–0.99 不能当知识保留质量（`/experiment-audit` 项 B 为 FAIL）。
