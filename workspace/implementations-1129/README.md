# implementations-1129 — CLOSURE（第三轮 IDEA #1）

对 `workspace/idea-stage-1129/IDEA_01_CLOSURE-1129/proposal.md` 的复现代码与实验记录。
**当前状态：`diagnostic_only / non-claim`**，机制尚未验证，勿引用为结论。

**实验记录见 [`CLOSURE_REPORT-1129.md`](CLOSURE_REPORT-1129.md)**（T0 探针 / 闭包 DAG / pilot 训练的全部数据、成因与结论）。

## 目录

```
runtime/                公共层（HF 接线，延迟导入）
  hf.py                 加载器 + 批生成；内含 rope_scaling 修复（关键，见报告 F1）
  paths.py              UNL1129_* 环境变量与默认路径
  data.py               数据读取、prompt 构造、编码/拼批
  runner.py             训练循环、LoRA、按答案位置 gather 的省显存前向
methods/closure/
  core.py               RD / erase hinge / mono 序约束 / retain KL / CG 证书（纯 torch）
  build_dag.py          闭包 DAG 四阶段：plan → generate → validate → probe
  train.py              训练入口（四项损失）
  test_core.py          12 条性质断言，纯 CPU
scripts/
  probe_t0.py           T0 探针：标注题 vs 推导题的保留率
  eval_pilot.py         base / T1 / T2 三集打分
results/                t0_probe / closure_dag / unl1129 / pilot_eval.json
```

## 最快上手

```bash
export HF_HOME=/jizhicfs/chenyliao/cache/huggingface
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python methods/closure/test_core.py                       # CPU，秒级
python scripts/probe_t0.py --models target,r2mu           # T0 复现
python -m methods.closure.train --steps 8 --n-forget 3 --n-retain 2 --max-len 384
```

## 三条硬约束（踩过，别再踩）

1. **必须用 `runtime.hf.load_model()`**：`LRM-target` 的 config 有 `rope_type=llama3` + 遗留 `type=linear` 双键，transformers 4.x 会让后者胜出，位置压缩 8 倍，生成全是乱码。
2. **显存**：12×512 fp32 前向会 OOM（94.5 GB，主因是 MLP 中间激活）。当前安全档位是 3+2/384；`runner.forward_positions` 已避开全词表 CE，θ0 前向必须 `no_grad`。
3. **环境必须有 `peft`**：训练（LoRA）与评测（adapter 合并）都依赖它。本机已装 0.22.0，与 transformers 4.48.2 兼容；仓库 `requirements.txt` 里没有它。
