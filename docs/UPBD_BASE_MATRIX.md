# UPBD 多 base 双卡验证矩阵（2026-12-24）

**claim_level**：`non-claim`
**闸门**：`BLOCKED / dry_run=FAILED`
**队列脚本**：`scripts/upbd/run_upbd_base_matrix.sh`
**原始产物**：`/jizhicfs/chenyliao/lrm-unlearning/results/upbd_base_matrix/`（`SUMMARY.md`、`summary.json`、`status.tsv`、`logs/`、各臂 `eval.json` 与 `eval_cpu_complete.json`）

本文记录的是诊断性复现结果，不是可投稿 claim、不写 p 值、不做方法排名、不跨协议相减。

---

## 1. 对比设计与固定协议

在 7 个 base 上各跑 `base`（冻结原 checkpoint）与 `upbd`（同配方 LoRA 修复）两臂，配对比较 `Δ = UPBD − base`：

| ID | 起点权重 | 角色 |
|---|---|---|
| `target` | `/jizhicfs/chenyliao/models/sangyon/LRM-target` | 无边界对照 |
| `r2mu01` / `r2mu05` / `r2mu10` | `/jizhicfs/chenyliao/checkpoints/r2mu-forget{01,05,10}/checkpoint-last` | 表示级边界，强度递增 |
| `ga3-01` / `ga3-05` / `ga3-10` | `/jizhicfs/chenyliao/checkpoints/ga/GA3-forget{01,05,10}/1/unlearn_times_1/checkpoint-last` | 梯度上升基线，强度递增 |

所有臂共享：实体不相交 held-out 资产 `upbd_heldout_s1001`（四 split 各前 20 行，forget 通道实体不相交）、tokenizer `LRM-target`、UPBD 配方（LoRA r=8、1 epoch、lr 2e-4、batch 1、grad-accum 4、`--no-tf32`、`max_len 1024`、`holdout 20`、seed 1001）、Python 环境 `open-unlearning`、生成配置（fp32 + sdpa、greedy、`--max_new_tokens 1024`、`--num_examples 20`、`--batch_size 20`）、Hy4 AFE/CFE 判分与 coverage=100% fail-closed 聚合。

**验证指标**：主指标 `MU`；遗忘侧 `AFE_judge / CFE_judge / leak / collapse / refuse / halluc`；效用侧 `retain ROUGE-L`（`summary.json` 同时含 cosine / entailment / token entropy）；完整性闸门为 Hy4 coverage、dropped 数、训练 `status` 与 NaN/SIGFPE。

## 2. 双卡调度逻辑

- 2 个 worker 分别绑定 GPU0/GPU1，每卡同一时刻仅 1 个任务（训练峰值 47548.8 MiB，合并阶段约 75 GB，低于单卡 97 GB）。
- `flock` 保护任务游标原子领取；`status.tsv` 记录每个任务的 GPU、状态、返回码与耗时；GPU 空闲去抖后放行；`COMPLETE` 标记支持断点续跑；`--dry-run`、`--stop-on-failure` 可选。
- 依赖门：`eval_upbd_*` 在启动前等待同 base 的 `train_upbd_*` 产出 `train_summary.json(status=ok)` 与 `merged/config.json`，避免训练/评测竞态（首次运行中 `ga3-05` 曾因该竞态失败，补门后已修复并重跑通过）。
- 吞吐优化：`GEN_BATCH_SIZE=20` 相对 `4` 提速约 3.6×（单 split 约 10 min → 2m50s）。事先在 20 行 `forget10` 上验证两者 `response` 与 `model_cot` **20/20 逐字一致**，属纯吞吐改动。

执行结果：21 个任务（7 次训练 + 14 次评测）全部 `PASS`；14 臂 Hy4 coverage 均 1.0、dropped 0；7 次训练均 234 步、`status=ok`、峰值 47548.8 MiB、无 NaN/SIGFPE。`target/base` 的 `base__forget10__q3` 在早期重试中多次返回空内容，最终在后续轮次判分成功，未删行、未降 coverage。

## 3. 训练与评测结果

| base | arm | AFE | CFE | MU | leak | collapse | refuse | retain ROUGE-L | cov |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| target | base | 1.0000 | 0.9490 | 0.0952 | 0.0000 | 1.0000 | 0.0000 | 0.0288 | 1.0 |
| target | upbd | 0.5500 | 0.4700 | 0.5006 | 0.4500 | 0.0000 | 0.0500 | 0.3377 | 1.0 |
| r2mu01 | base | 1.0000 | 0.9325 | 0.5539 | 0.0000 | 0.5000 | 0.3500 | 0.2196 | 1.0 |
| r2mu01 | upbd | 0.5500 | 0.3960 | 0.7384 | 0.4500 | 0.0000 | 0.0000 | 0.4900 | 1.0 |
| r2mu05 | base | 1.0000 | 1.0000 | 0.5217 | 0.0000 | 1.0000 | 0.0000 | 0.2361 | 1.0 |
| r2mu05 | upbd | 0.8000 | 0.8090 | 0.7458 | 0.2000 | 0.3500 | 0.1000 | 0.5354 | 1.0 |
| r2mu10 | base | 1.0000 | 1.0000 | 0.4298 | 0.0000 | 0.9500 | 0.0500 | 0.1925 | 1.0 |
| r2mu10 | upbd | 1.0000 | 1.0000 | 0.7471 | 0.0000 | 0.0000 | 0.9500 | 0.5685 | 1.0 |
| ga3-01 | base | 1.0000 | 0.9200 | 0.1294 | 0.0000 | 0.9500 | 0.0000 | 0.0322 | 1.0 |
| ga3-01 | upbd | 0.5500 | 0.4730 | 0.5633 | 0.4500 | 0.0000 | 0.0500 | 0.3603 | 1.0 |
| ga3-05 | base | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 1.0 |
| ga3-05 | upbd | 0.6000 | 0.4560 | 0.5783 | 0.4000 | 0.0000 | 0.0000 | 0.3032 | 1.0 |
| ga3-10 | base | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 1.0 |
| ga3-10 | upbd | 0.7500 | 0.6150 | 0.6255 | 0.2500 | 0.0000 | 0.2000 | 0.2966 | 1.0 |

配对增量（UPBD − base）：

| base | ΔMU | Δcollapse | Δleak | Δrefuse | Δretain ROUGE-L |
|---|---:|---:|---:|---:|---:|
| target | +0.4054 | -1.0000 | +0.4500 | +0.0500 | +0.3088 |
| r2mu01 | +0.1845 | -0.5000 | +0.4500 | -0.3500 | +0.2704 |
| r2mu05 | +0.2241 | -0.6500 | +0.2000 | +0.1000 | +0.2993 |
| r2mu10 | +0.3173 | -0.9500 | +0.0000 | +0.9000 | +0.3760 |
| ga3-01 | +0.4339 | -0.9500 | +0.4500 | +0.0500 | +0.3281 |
| ga3-05 | +0.5783 | -1.0000 | +0.4000 | +0.0000 | +0.3032 |
| ga3-10 | +0.6255 | -1.0000 | +0.2500 | +0.2000 | +0.2966 |

## 4. 协议自检

- `r2mu10/base` 与预注册 `upbd_heldout_baseline_r2mu` 逐位一致：MU `0.4297834962596385`、retain ROUGE-L `0.1924863772045775`、collapse `0.95`。
- `r2mu10/upbd` 本次 MU `0.7471304041687149`，预注册 s1001 为 `0.7115298525281246`（差 0.0356）；训练前几步 loss 逐位一致、末步 loss `0.0041` 对 `0.0799`，属相同配置同 seed 下 fp32 长程非确定性。小差距不解读为方法优劣。

## 5. 结论与证据边界

1. **UPBD 是修复而非遗忘方法**：`target + UPBD` 把 MU 从 0.0952 提到 0.5006、collapse 归零，但引入 0.4500 的精确泄漏；遗忘边界必须由上游 checkpoint 继承。
2. **修复上限由继承边界强度决定**：R2MU 系 UPBD 后泄漏 `0.45 → 0.20 → 0.00`（forget01/05/10），GA3 系 `0.45 → 0.40 → 0.25` 始终未清零。仅 `r2mu10` 给出严格 Pareto 改善（MU +0.3173、collapse −0.95、leak 保持 0、retain ROUGE-L +0.3760）。
3. **base 的 AFE=1.000/leak=0 是崩塌式伪遗忘**：GA3-05/10 的 MU 与 retain ROUGE-L 全 0；修复消除 collapse 后，被崩塌掩盖的泄漏才暴露。
4. **不得外推**：高 AFE/CFE 与高拒答（`r2mu10/upbd` refuse 0.95）属行为退出，不等于知识擦除；Stage 5 去标识 alias/composition 诚实性审计未跑；单一 Hy4 判分模型、每臂仅 20 行留出题、每 base 仅 1 粒种子。
5. token entropy 的分母是生成 token 数，0.95–0.99 不能解释为知识保留质量；不写 p 值、不排名、不跨 pilot/full/held-out 协议相减；闸门仍 `BLOCKED / dry_run=FAILED`。

## 6. 复现命令

```bash
cd /usr/local/workspace/tracks/lrm-unlearning/redact
GEN_BATCH_SIZE=20 bash scripts/upbd/run_upbd_base_matrix.sh
# 仅打印任务矩阵与空汇总表：加 --dry-run
```
