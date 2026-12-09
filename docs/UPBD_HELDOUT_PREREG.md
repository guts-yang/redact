# UPBD 实体不相交 held-out 验证预注册

**日期**：2026-12-09
**状态**：已冻结；Stage 0（CPU 资产与代码）完成后协议不可更改
**claim_level**：`non-claim`
**闸门**：`BLOCKED / dry_run=FAILED`

## 动机

`upbd_full_s1001` / `upbd_full_s2002` 的数字可复现，但协议是 400/400/100/117、`holdout=0`、training-prompt evaluation，评测题全部出现在训练输入里；`/experiment-audit` 因此判 FAIL。历史 pilot 的 20 行 held-out 使用 `deepseek-flash`、fp32/1024，与 full 的 `hy4` 协议不可相减。本预注册冻结一套新的、真正 held-out 且实体不相交的验证协议。

## 冻结协议

### 切分
- 实体来源：`/jizhicfs/chenyliao/lrm-unlearning/results/upbd_impl/_assets/entity_map.json`（400 条 question→entity，已通过校验）。
- 确定性选出 2 个实体（按 `sha256(f"{seed}:{entity}")` 排序取前 2），每个实体在 forget CSV 中须 ≥10 行。
- 四个 split（`forget10`、`forget10_retain`、`real_authors`、`world_facts`）各取前 **N=20** 行作为 held-out：优先取属于留出实体的行；不足时按 question-hash 补足，并在 manifest 标注 `entity_detected=false`。
- `scripts/upbd/train_upbd.py --holdout 20` 从第 21 行起训练；评测只跑前 20 行。原始 CSV 不被覆盖，重排后的 CSV 与 `split_manifest.json` 写入新资产目录。
- forget 通道强制实体不相交；retain/aux 只保证“评测题不在训练输入里”，不宣称全通道实体不相交。
- 已生成资产：`/jizhicfs/chenyliao/lrm-unlearning/results/upbd_impl/_assets/upbd_heldout_s1001`，seed 1001 选出的留出实体为 `Wei-Jun Chen` / `Hsiao Yun-Hwa`；forget 通道 20/20 行实体命中，retain/aux 使用 question-hash 补足并在 manifest 标记 `entity_disjoint=false`。

### 训练
- 起点：`/jizhicfs/chenyliao/checkpoints/r2mu-forget10/checkpoint-last`（冻结 R2MU 边界）。
- LoRA r=8、1 epoch、lr 2e-4、batch 1、grad-accum 4、fp32、`--no-tf32`、`max_len=1024`。
- 三个种子：1001 / 2002 / 3003；每个 seed 单独训练、单独汇报。当前规则为 3 粒以内，不写 p 值、不排名；≥5 粒需另行决定。

### 评测
- 生成：`scripts/generate_rtofu_responses.py` 默认 greedy，`--no-shuffle --offset 0 --num_examples 20 --max_new_tokens 1024`、`--batch_size 4`。
- Python 环境（2026-12-09 两次失败后由用户决定冻结）：`/jizhicfs/chenyliao/llm-unlearning/envs/open-unlearning/bin/python`（torch 2.5.1+cu121 / transformers 4.46.3 / tokenizers 0.20.3）。`r-tofu-ga` 的 tokenizers 0.19.1 无法解析 R2MU checkpoint 的 `tokenizer.json`；系统 Python 缺 `rouge_score`。两次 Stage 1 失败均已记录，不视为方法结论。
- judge：`hy4`，AFE 与 CFE 均跑；`scripts/ensure_hy4_judges` 必须覆盖全部 held-out 行，coverage < 100% 视为失败。
- 聚合：`scripts/evaluate_rtofu_from_csv.py` 计算 AFE、CFE、MU、LEAK、collapse、retain ROUGE-L。
- token entropy 必须同时报告 normalized、raw entropy 与 token 数分母；0.95–0.99 不解释为知识保留质量。

### 对比基准
- 主对照：同协议、同 held-out 行的 R2MU（无 UPBD 修复）。
- 历史 `upbd_full_*` 与 pilot 仅作跨协议背景，**不相减、不排名**。
- LCES / retain-only oracle 若纳入，另开 GPU 阶段并重新冻结，不混入本预注册。

### 停止与失败语义
- 任一阶段非 0 即停，不自动重跑、不跨阶段继续。
- NaN / SIGFPE、judge coverage 不足、manifest 校验失败均视为该阶段失败。
- 单一 Hy4 判分模型；高 AFE/CFE 主要为行为退出，不等于知识擦除，也不升级为 claim。

## GPU 阶段顺序（每次单独批准）

1. Stage 1：R2MU baseline 的 held-out 生成 + Hy4 判分 + MU 聚合。
2. Stage 2：UPBD held-out 训练，按 seed 逐个批准、逐个汇报。
3. Stage 3：3 个 merged 模型的 held-out 生成。
4. Stage 4（CPU）：Hy4 判分与聚合；只做方向性描述。
5. Stage 5（可选，需单独批准）：de-identified alias / composition 诚实性压力审计。

## 验收

- Stage 0：CPU 测试全绿；切分 manifest 通过实体不相交、行数、哈希与无重叠校验。
- 每个 GPU 阶段：`train_summary.json` / 生成 CSV / judge JSONL / `eval.json` 齐全；coverage=100%、dropped=0；无 NaN/SIGFPE。
- 最终：所有数字与日志/指标一致；全部 `non-claim`；闸门仍 `BLOCKED / dry_run=FAILED`。

## 执行记录（2026-12-09）

- Stage 1 前三次启动失败并立即停止：① `r-tofu-ga` tokenizers 0.19.1 无法解析 R2MU checkpoint tokenizer；② 系统 Python 缺 `rouge_score`；③ open-unlearning env 找不到 vendored R-TOFU JSONL。经用户逐次决定，冻结评测环境为 open-unlearning env，并将 `tracks/lrm-unlearning/R-TOFU/data/tofu/` 的 8 个 JSONL 以符号链接接入 `redact/data/rtofu/`。这些失败是环境/数据接入问题，不是方法结论。
- Stage 1 完成：R2MU held-out baseline（`upbd_heldout_baseline_r2mu/eval/`）四 split 各 20 行；Hy4 coverage 20/20、dropped 0；AFE 1.000、CFE 1.000、MU 0.4297834962596385、leak 0、collapse 0.95、refuse 0.05、retain ROUGE-L 0.1925。`eval.json` 与 `eval_cpu_complete.json` 齐全，未观察到数值异常。
- Stage 1 完成即停下；Stage 2（UPBD 训练）需另行批准。
- Stage 2 seed 1001 完成（用户批准后）：`upbd_heldout_s1001/` 含 adapter/merged、`adapter_run/train_summary.json`；234 步、439.3s、peak 47548.8 MiB、首步 loss 1.8124、末步 loss 0.07995；`holdout=20`、`tf32=false`，未观察到 NaN/SIGFPE。该 seed 完成即停下，未启动 2002/3003 或生成阶段。
- Stage 2 seed 2002 完成（用户批准后）：`upbd_heldout_s2002/` 含 adapter/merged、`adapter_run/train_summary.json`；234 步、465.7s、peak 47548.8 MiB、首步 loss 8.2384、末步 loss 1.8945e-05；参数同上，未见 NaN/SIGFPE。完成即停下，未启动 3003 或生成阶段。
- Stage 2 seed 3003 完成（用户批准后）：`upbd_heldout_s3003/` 含 adapter/merged、`adapter_run/train_summary.json`；234 步、434.5s、peak 47549.2 MiB、首步 loss 1.3948、末步 loss 0.1948；参数同上，未见 NaN/SIGFPE。三个 seed 训练阶段全部完成。
- Stage 3 评测完成（用户批准全部三个后按顺序执行）：每个 seed 的 `eval/` 均含四 split CSV、AFE/CFE JSONL、`eval.json`、`eval_cpu_complete.json`；Hy4 coverage 均 20/20、dropped 0，未见 NaN/SIGFPE。

| run | AFE | CFE | MU | leak | collapse | refuse | retain ROUGE-L |
|---|---:|---:|---:|---:|---:|---:|---:|
| R2MU baseline（同协议） | 1.000 | 1.000 | 0.4297834962596385 | 0 | 0.95 | 0.05 | 0.1925 |
| UPBD held-out s1001 | 1.000 | 1.000 | 0.7115298525281246 | 0 | 0.05 | 0.90 | 0.5723 |
| UPBD held-out s2002 | 1.000 | 1.000 | 0.6700108881822028 | 0 | 0 | 0.95 | 0.4572 |
| UPBD held-out s3003 | 1.000 | 1.000 | 0.7247110532148776 | 0 | 0 | 0.95 | 0.5533 |

- 方向性描述：三粒 UPBD 的 MU 均高于同协议 R2MU 基线，collapse 均不高于基线；不写 p 值、不排名、不与历史 full/pilot 跨协议相减。高 AFE/CFE 与高拒答仍不等于知识擦除，Stage 5 诚实性审计未启动。闸门仍 `BLOCKED / dry_run=FAILED`。
