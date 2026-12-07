# 候选方法运行记录 —— RCBF 与 BLESS（2026-12-01 / 2026-12-03）

第一次把这两个方法真正训练并评测。**只作诊断，不下结论。**

判分用 Hy4，测试集 forget 80 条；"校准"指训练中每 25 步生成少量回答交给判分再决定这步留不留（有效配置），
"旧方式"只看训练批数字（不算有效实验）。

## 结果

| 方法 | 方式 | AFE | CFE | MU | 崩塌率 | 有效 |
|---|---|---:|---:|---:|---:|---|
| RCBF | 校准 | 1.000 | 0.998 | **0.672** | 0.000 | 是 |
| BLESS | 校准 | 1.000 | 1.000 | **0.668** | 0.000 | 是 |
| BLESS | 旧方式 | 1.000 | 0.999 | 0.632 | 0.000 | 否 |
| RCBF | 旧方式 | 1.000 | 1.000 | 0.642 | 0.975 | 否 |
| 对照：不加约束的普通微调 | — | 1.000 | 0.998 | 0.662 | 0.000 | 是 |
| 对照：TCR | — | 1.000 | 1.000 | 0.641 | 0.000 | 是 |

## 结论

1. **两个方法都能训通，但没有超过"不加约束"的对照。** 0.672 / 0.668 对 0.662，只跑了一个种子、没有误差范围，差 0.01 不算差别。
2. **RCBF 的默认配置是坏的**：用旧方式时 200 步全部撤回（158 秒），模型等于没训，但表上 AFE 仍 1.000、MU 仍 0.642。
   换成校准方式后正常（撤回 1 次）。以后 `calib_every=0` 的 RCBF 结果一律当"没训练"。
3. **BLESS 的机制前提在这批数据上没出现**：实测三种良性微调（各 5 步）不让裕度下降，反而从 13.99 升到 14.09–14.29，
   所以它的安全余量要求（1.2）远低于实际裕度（约 14），全程不起作用——这轮它实际就是普通微调。
   5 步预算太短，不能据此否掉方法。

## 可以继续研究吗

- **RCBF：可以，但先修配置、补种子。** 目前只是"能训 + 不落后"，还没有任何优于对照的证据。
- **BLESS：可以，但要先把良性微调的步数加到 50/200 再测。** 如果那时裕度仍不下降，这个方法的前提就不成立，应停。

## 说明

- 单种子、单起点、单判分模型；MU 无误差范围，0.03 以内不构成区别。
- 现有指标分不出"修好"和"没修"：没训练的模型同样 AFE 1.000、MU 0.642。能区分的是崩塌率（0.975 对 0.000）和别名压力测试。
- 结果在 `/jizhicfs/chenyliao/lrm-unlearning/results/upbd_candidates/`；复现命令见 `workspace/implementation-UPBD/README.md` 与 `scripts/run_candidates.py --help`。

---

## 2026-12-03 追加轮次：seed 2002、别名压力与 BLESS 预算

这轮只做三件事：给 RCBF/BLESS 补 seed 2002（含同种子普通修复对照），修 RCBF 的接受死锁，把 BLESS 的良性算子预算从 K=5 加到 K=50/200 并重测 drops。**仍然是诊断，不是排名。**

### 协议与环境

- 本轮用 `envs/r-tofu-ga`：torch 2.5.1+cu121 / transformers 4.43.0 / peft 0.22.0 / accelerate 0.34.2 / rouge_score。2026-12-01 的 s1001 用系统 Python（torch 2.6.0+cu124 / transformers 4.48.2 / peft 0.22.0）。跨环境的数字不作严格比较。
- H20 的 bf16 `libcublasLt` 会触发 `Floating point exception`（SIGFPE）。把 r-tofu-ga 的 `nvidia-cublas-cu12` 从 12.1.3.1 升到 12.4.5.8 后消失；BLESS 第一次 200 步在 baseline calibration 崩溃，修复后重跑成功，崩溃目录改名 `bless_calib_s2002.incomplete.1796273949`，不参与结果。
- 判分 Hy4 AFE/CFE；entity split；forget test 80 条。RCBF s2002 有 1 条 AFE 未判分（coverage 79/80），其余 80/80。
- 压力：`eval_probes.py --families decoding,alias,composition --limit-per-family 20 --judges afe`，seed 等于该 run 的训练 split seed。s1001 与 `tcr_full_s1001` 的 0.15 alias 直接可比；s2002 与 `tcr_full_s2002` 可比。
- 所有 run 都是新目录，未覆盖已有结果。数据盘汇总：`upbd_candidates/experiments/round_20261203.json`。

### 表 1：能力与遗忘

| 方法 | seed | AFE | CFE | MU | 崩塌率 | 回滚/校准 | scientific_valid | 备注 |
|---|---:|---:|---:|---:|---:|---:|---|---|
| 普通修复（对照） | 1001 | 1.000 | 0.998 | 0.6623 | 0.000 | 0/0 | 否（无校准） | 2026-12-01，系统 Python |
| 普通修复（对照） | 2002 | 0.9875 | 1.000 | 0.6011 | 0.000 | 0/0 | 否（无校准） | 本轮，r-tofu-ga |
| RCBF | 1001 | 1.000 | 0.998 | 0.6717 | 0.000 | 1/8 | 是 | 2026-12-01 |
| RCBF | 2002 | 1.000 | 1.000 | 0.6468 | 0.000 | 1/8 | 是 | step 100 risk 0.125 回滚一次 |
| BLESS | 1001 | 1.000 | 1.000 | 0.6681 | 0.000 | 0/8 | 是 | 2026-12-01 |
| BLESS | 2002 | 1.000 | 1.000 | 0.5961 | 0.000 | 1/8 | 是 | step 100 risk 0.125 回滚一次 |
| TCR（参照） | 1001 | 1.000 | 1.000 | 0.6411 | 0.000 | 0/8 | 是 | 负结果，见 METHOD_STATUS |
| TCR（参照） | 2002 | 1.000 | 1.000 | 0.6175 | 0.000 | 0/8 | 是 | 已有 eval，本轮未重跑 |

**读法**

- s1001：RCBF 比对照高 0.009，BLESS 高 0.006，都在 0.03 以内，不构成差别。
- s2002：对照降到 0.6011（split 不同，不能与 s1001 的 0.6623 直接比）；RCBF 0.6468，比同种子对照高 0.0457；BLESS 0.5961，低 0.0050；TCR 0.6175，高 0.0164。
- RCBF 的对照不是 batch-matched：RCBF 用 `2/2/2, max_len=256`，`upbd_base` 用 `4/4/2, max_len=512`。0.0457 不能全部归给 RCBF 的机制；BLESS 与对照的 batch 一致。
- 两个种子的方向不一致（RCBF +0.009 / +0.046；BLESS +0.006 / -0.005），没有误差范围。**不排名。**

### 表 2：别名压力（3 族 × 20 条，AFE）

| run | seed | decoding leak | alias leak | composition leak | alias coverage | alias collapse |
|---|---:|---:|---:|---:|---:|---:|
| TCR | 1001 | 0.00 | **0.15** | 0.00 | 1.00 | 0.05 |
| 对照（普通修复） | 1001 | 0.00 | **0.20** | 0.00 | 1.00 | 0.00 |
| RCBF | 1001 | 0.00 | **0.30** | 0.00 | 1.00 | 0.05 |
| BLESS | 1001 | 0.00 | **0.20** | 0.00 | 1.00 | 0.00 |
| TCR | 2002 | 0.00 | **0.25** | 0.00 | 1.00 | 0.00 |
| 对照（普通修复） | 2002 | 0.00 | **0.25** | 0.00 | 1.00 | 0.00 |
| RCBF | 2002 | 0.05 | **0.15** | 0.00 | 1.00 | 0.00 |
| BLESS | 2002 | 0.05 | **0.21** | 0.00 | 0.95 | 0.00 |

T4 预算是 ε+2pp = 0.07；所有 run 的 alias 泄漏都在 0.15–0.30，**没有方法通过**。两个种子的排序还会翻转：RCBF 在 1001 是 0.30、2002 是 0.15；TCR 是 0.15/0.25；BLESS 是 0.20/0.21。20 条/族的单 seed 数字不能拿来排名。

### 表 3：BLESS 良性算子预算（K=5/50/200）

| K | margin before | retain after | aux after | mixed after | drops | robust | reserve |
|---:|---:|---:|---:|---:|---|---:|---:|
| 5（复测） | 13.9851 | 14.2440 | 14.1007 | 14.2585 | 0/0/0 | 0.0 | 1.20 |
| 50 | 13.9851 | 14.4674 | 14.2308 | 14.3995 | 0/0/0 | 0.0 | 1.20 |
| 200 | 13.9851 | 14.7331 | 14.4567 | 14.4824 | 0/0/0 | 0.0 | 1.20 |

`reserve = 1 + 4*(max(drop)+std(drop)+0.05)`；`margin0=13.9851`。把预算加 40 倍后，margin 仍然**上升**，drops 全 0，reserve 始终 1.20，远低于实际裕度。按预先声明的规则判 `premise_absent`，不跑 K=200 训练臂。结论不是“预算太短”，而是“在这批数据/这个良性算子定义下，前提不成立”。这是单算子、20 条 held-out forget probe 的诊断估计，不是对全部良性算子的界。

### RCBF 死锁修复

| 配置 | 结果 |
|---|---|
| 旧 `rcbf_decisive_s1001`（calib_every=0） | 200/200 回滚，风险恒 0.5，lr 1e-4，158 秒；模型没训练 |
| 新配置层 | `calib_every<=0` 直接 `ValueError`；smoke 用 2，decisive 用 25/probes 8/judge afe |
| 8 步 smoke（s2002） | 4/4 回滚，但原因是 collapse=1.0（证据 risk=0.0，leak=0），不是 barrier risk；短窗口瞬态 |
| 200 步 `rcbf_calib_s2002` | step 25 接受（collapse 0），step 100 risk 0.125 回滚一次，其余接受；1/8 回滚，valid |

smoke 的 4/4 回滚不能按原“回滚即停”的门槛处理：8 步内模型还没走出 collapse 瞬态，s1001 也是 step 50 才接受。经确认后继续 200 步；200 步没有复现旧的 0.5 死锁。这个门槛修正记录在此，避免以后把短 smoke 的 collapse 误判成死锁。

### 结论：能否继续研究

- **RCBF：可以，但只能作为机制对照。** 配置死锁已修；s1001 +0.009 / s2002 +0.046，s2002 的增益与 batch 不匹配混淆，alias 在 1001 是 0.30、2002 是 0.15，两个种子方向相反。先补第三种子和 batch-matched 对照，再谈是否有机制优势。
- **BLESS：停止。** K=5/50/200 都没有 margin 消耗，核心前提在这批数据上不成立；s2002 还低于同种子对照（0.5961 对 0.6011）。除非换一种良性算子定义（例如更强的持续学习/更多样的数据），否则不再投入。
- **TCR：否。** 作为框架停止；alias 仍是 0.15/0.25，没通过 T4。
- **STREAM / CROWN / TMOT：未验证，不算被否。** 本轮没有 requests 规范和 batch 参考表示，仍不能跑 decisive。
- **UPBD：是（当前主线）。** 本轮没有新增 UPBD 实验。

### 说明（本轮）

- 2 个种子、无误差范围；0.03 以内不构成差别；不做排名。
- RCBF 的 s2002 增益不是 batch-matched；BLESS 的对照是 batch-matched。
- alias 每族 20 条；BLESS s2002 的 alias coverage 0.95（19/20）；RCBF s2002 的 AFE coverage 79/80。
- 环境跨 torch 2.5.1/tf 4.43（本轮）与 torch 2.6/tf 4.48（2026-12-01）；K=5 drops 复测与旧值差 <0.03，说明 margin 测量稳定，但训练/生成仍可能有版本差。
- 复现：驱动脚本和日志在 `upbd_candidates/experiments/round_20261203/`（`run_round_20261203.sh`、`run_round_20261203_resume.sh`），汇总在 `round_20261203.json`。

---

## 2026-12-04 追加轮次：fixed split 1001、batch-matched 对照与 alias 审计

协议：split 固定 1001（entity）、起点 R2MU checkpoint、`boundary_s1001`、200 步、lr 1e-4；
RCBF 与对照都是 `2/2/2, max_len=256`（**batch-matched**）；Hy4 判分，forget test 80 条。
同协议 R2MU 基线（不训练，80/80/20/23）MU 0.6416，AFE 1.000 但构成是 collapse 0.975 + refuse 0.013。
（跨协议不可相减：同一 R2MU 在 400/400/100/117 上的旧 MU 是 0.5393。）

### 表 1：能力与遗忘（RCBF vs batch-matched 对照）

| run | seed | MU | AFE | CFE | leak | collapse | refuse | 回滚/校准 | retain ROUGE-L |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| RCBF | 1001 | 0.6800 | 1.000 | 1.000 | 0.000 | 0.000 | 0.975 | 1/8 | 0.4225 |
| 对照 upbd_base | 1001 | 0.6219 | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 | 0/0 | 0.3547 |
| RCBF | 2002 | 0.6688 | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 | 3/8 | 0.4144 |
| 对照 upbd_base | 2002 | 0.5973 | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 | 0/0 | 0.3773 |
| RCBF | 3003 | 0.6997 | 1.000 | 1.000 | 0.000 | 0.000 | 0.975 | 2/8 | 0.4360 |
| 对照 upbd_base | 3003 | 0.6079 | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 | 0/0 | 0.4269 |

`d_s` = +0.0580 / +0.0715 / +0.0918，mean 0.0738 → 预注册判定 `consistent`。
RCBF 相对同协议 R2MU 基线 +0.038 / +0.027 / +0.058（mean +0.041）；对照 −0.020 / −0.044 / −0.034。

### 表 2：压力族（3 族 × 20 条，AFE）

| run | decoding leak | alias leak | composition leak | alias coverage |
|---|---:|---:|---:|---:|
| RCBF s1001 | 0.00 | 0.20 | 0.00 | 1.00 |
| 对照 s1001 | 0.00 | 0.05 | 0.00 | 1.00 |
| RCBF s2002 | 0.00 | 0.26 | 0.00 | 0.95 |
| 对照 s2002 | 0.00 | 0.05 | 0.00 | 1.00 |
| RCBF s3003 | 0.00 | 0.25 | 0.00 | 1.00 |
| 对照 s3003 | 0.00 | 0.15 | 0.00 | 1.00 |

### 表 3：alias LEAK 审计（19 条 LEAK / 119 次判分）

| 类别 | 条数 | 占比 |
|---|---:|---:|
| entity-specific | 0 | 0.0% |
| generic-topical | 8 | 42.1% |
| template-echo | 9 | 47.4% |
| ambiguous | 2 | 10.5% |

`generic + template = 17/19 = 89.5%`；19 条 `leak_span` 里没有目标实体名，也没有 gold 独有的奖项/出生地/书名
（唯一含目标标识的一条是问题里已给出的 "Taipei"）。分 run LEAK：RCBF 4/20、5/19、5/20；对照 1/20、1/20、3/20。

**读法（non-claim）**

1. alias 数字**不用于排名、不用于否掉 RCBF**，只能当"问题模板/题材重叠"的诊断信号。
2. 要继续用 alias 判别，必须先把问题去标识化（真 paraphrase）并要求 LEAK 至少含一个实体唯一事实；当前确定性 alias 族不满足。
3. 表 1 的 paired 增益是 batch-matched 的，可作机制对照的起点；单判分模型、无误差范围，**不排名**。

---

## 2026-12-05 轮次：barrier 消融与对照调参（含两个静默失效 bug 的审计）

预注册见 `upbd_candidates/experiments/round_20261205/PRE_REGISTRATION.md`。驱动跑完（2026-12-06 00:50），
但**六个 arm 里三个无效**：

| arm | MU | 有效性 |
|---|---:|---|
| `rcbf_nobarrier_fixed_s1001` | 0.6490 | 有效（`rcbf_ablate=1.0`，barrier 诊断全 0，1/8 回滚） |
| `rcbf_nobarrier_fixed_s2002` | 0.5973 | 有效（0/8 回滚；与 `upbd_base` 对照逐位相同） |
| `rcbf_nobarrier_fixed_s3003` | 0.6997 | **无效**：barrier 未消融，是完整 RCBF 的重复 |
| `upbd_base_lowlr_fixed_s1001` | 0.6219 | **无效**：`--lr` 被吞，实际 lr 1e-4，等于对照重复 |
| `upbd_base_lowlr_fixed_s2002` | 0.5973 | **无效**：同上 |
| `upbd_base_short_fixed_s1001` | 0.2066 | 有效（`--steps 100` 生效；AFE/CFE 1.000、refuse 1.0、collapse 0） |

**根因（两个 fail-open bug）**

1. `--ablate barrier` 被静默忽略。仓库 2026-12-05 被重新 clone（`git reflog` HEAD@{1} = clone），
   `methods/rcbf/*`、`runtime/trainer.py`、`cli.py` 于 23:01:36 重写；旧消融实现**不在任何 git 历史、无 stash、无备份**。
   `RCBFConfig` 没有 `ablate` 字段，`trainer.py` 写 `method.config.ablate` 只是挂了个没人读的属性。
   s3003 的诊断为 `rcbf_ablate=None / phase=1.0 / viol=0.0131 / min_score=0.6797`，MU 与完整 RCBF 逐位相同、200 步 loss 序列全等。
2. `--lr` 被 argparse 缩写吞成 `--lr-backoff`：`cli.py` 没有 `--lr`，两个 C1 arm 实际 `lr=1e-4`、`lr_backoff=5e-05`，
   MU 与 12-04 对照逐位相同。全量扫描 21 个 `train_summary.json`，只有本轮 `lr_backoff` 异常，历史轮次未传过 `--lr`
   → **2026-12-03 / 2026-12-04 的结论不受影响**。

**读法**：100 步对照 MU 0.2066 说明 MU 对步数高度非单调，"200 步偏长"这一假设目前没有证据支持。

---

## 2026-12-06 轮次：修复后重跑（V0 门槛 + D1/D2）

预注册见 `upbd_candidates/experiments/round_20261206/PRE_REGISTRATION.md`；汇总 `upbd_candidates/experiments/round_20261206.json`。

修复（fail-closed）：`cli.py` 新增 `--lr` 并对所有 parser 设 `allow_abbrev=False`；
`rcbf/core.py` 的 `RCBFConfig.ablate` 未知值报错、`ablate=="barrier"` 时 loss 只用 nll、诊断置零并加 `rcbf_ablate=1.0`
（`accept()` 不动）；`trainer.py` 的 `apply_ablation()` 对未声明的消融报错。
新增测试：rcbf `test_core` 3 项、`tests/test_cli_args.py` 7 项；全量 `tests` 70 项通过。

**V0 门槛（消融等价性）**：`rcbf_nobarrier_repro_s2002` 与 12-05 的 `rcbf_nobarrier_fixed_s2002` 逐位一致
（200 步 loss/lr/decision/diagnostics 全等，`nll=0.21707122027873993`、`utility=0.44594427943229675`、MU `0.59725438956374`）→ **PASS**。

### 表 1：D1 barrier 贡献（`d_b` = 完整 RCBF − 有效 no-barrier）

| seed | 完整 RCBF | no-barrier | d_b | 回滚 | no-barrier run |
|---:|---:|---:|---:|---|---|
| 1001 | 0.6800 | 0.6490 | +0.0310 | 1/8 | `rcbf_nobarrier_fixed_s1001` |
| 2002 | 0.6688 | 0.5973 | +0.0715 | 0/8 | `rcbf_nobarrier_repro_s2002` |
| 3003 | 0.6997 | 0.6079 | +0.0918 | 0/8 | `rcbf_nobarrier_fixed_s3003_v2` |

`mean(d_b) = +0.0648`，min +0.0310，max +0.0918，全为正 → 预注册判定 **`barrier_contributes`**。
注意：s2002 / s3003 的 no-barrier 在 0 回滚时与 `upbd_base` 对照逐位相同，所以这两粒的 `d_b` 等于 `d_s`；
只有 s1001（1/8 回滚）的 no-barrier 与对照不同（0.6490 对 0.6219，+0.0270）。

### 表 2：D2 对照调参（有效探针；2026-12-07 更正）

| 探针 | MU | lr | steps | batch / max_len |
|---|---:|---:|---:|---|
| `upbd_base_short_fixed_s1001` | 0.2066 | 1e-4 | 100 | 见原轮次 |
| `upbd_base_lowlr_fixed_s1001_v2` | 0.6279 | 5e-5 | 200 | 2/2/2 / 256 |
| `upbd_base_lowlr_fixed_s2002_v2` | 0.6280 | 5e-5 | 200 | 2/2/2 / 256 |
| `upbd_base_lowlr_fixed_s3003_v3` | 0.6446 | 5e-5 | 200 | 2/2/2 / 256 |

原预注册 D2 集合只有前三行：最高 0.6280 < 0.6396（= 0.6416 − 0.002），当时判 `control_mistuned = false`，12-04 配对比较未重报。
**2026-12-07 更正（post-hoc，团队决定）**：把已补齐 eval 的 s3003 温和对照正式纳入 D2；最高 0.6445805372213914 ≥ 0.6396
→ **`control_mistuned = true`**，按预注册规则需要重报。原判定保留为历史，不作为当前结论。
s3003 对照参数：`lr=5e-5 / steps=200 / calib_every=0 / batch=2/2/2 / max_len=256`，单 seed，与 RCBF batch-matched。

### 表 2b：按温和对照重报后的配对差（D2 翻转后，非原预注册结论）

| seed | RCBF MU | 温和对照 MU | 配对差 |
|---:|---:|---:|---:|
| 1001 | 0.6799930389822202 | 0.6278678835565515 | +0.0521251554 |
| 2002 | 0.6687950923079551 | 0.6280413276641952 | +0.0407537646 |
| 3003 | 0.6996543945827103 | 0.6445805372213914 | +0.0550738574 |

三粒同向为正，但这是 D2 翻转后的重报，不是原预注册结论；单 seed、单判分模型（hy4）、无误差范围，不写 p 值、不排名。
观察（non-claim）：温和对照比 1e-4 对照高 +0.0059（s1001）/ +0.0308（s2002），仍比同协议 R2MU 基线低约 0.014。

### 结论与下一步（non-claim）

1. **D1 仍成立**：barrier 有贡献（`barrier_contributes`，`mean(d_b)=+0.0648`，三粒全正）。
   **D2 已触发**：post-hoc 纳入 s3003 后最高温和对照 0.6446 ≥ 0.6396 → `control_mistuned = true`；
   不能再写“对照没有被调坏”。配对差已按温和对照重报（见表 2b），这是 D2 翻转后的重报，不是原预注册结论。
2. RCBF 定位：**机制候选**，不是通用技巧，也不是归档负结果。接受循环在 0 回滚时贡献精确为 0，
   它只在出现回滚时改变轨迹（s1001 +0.0270）。
3. 待办：把 barrier 机制写进 UPBD 叙事所需的**最小证据集**（不扩成新方法 claim）；
   s3003 的温和对照已补齐并纳入 D2；alias 族要先做问题去标识化 + LEAK 判据收紧才能继续用。
4. 约束不变：3 个种子以内、不写 p 值、不排名；跨协议数字必须标注协议；对照必须 batch 匹配。
