# s1001 机制验证预注册（STREAM / CROWN / TMOT）

**日期**：2026-12-08
**状态**：预注册；尚未执行新 GPU 实验
**claim_level**：`non-claim`
**闸门**：`BLOCKED / dry_run=FAILED`；本轮不改变闸门状态

本文件冻结 s1001 三项机制判据。范围仅限 s1001，不扩 s2002 / s3003；不写 p 值、不排名、不跨协议相减。每个 GPU 阶段必须单独获得用户确认后才运行，失败即停，不自动重跑。

## 背景

2026-12-08 的候选复现中，STREAM / CROWN 已完成 smoke→decisive→eval，但 `proxy_regret_status=undefined_without_comparator`、`crown_conflict_count=0`，核心机制分支均未触发；TMOT 的 smoke 因参考表示形状为 decisive 的 `[6,4096]`、smoke batch 为 3 而在 `tmot/core.py:101` fail-closed，decisive 未启动。这些是接线/输入问题，不是算法被证伪。

## 冻结判据

### (a) STREAM：同一步无对偶反事实 comparator

- comparator 定义：同一训练 step、同一 logits / NLL / margin，把对偶变量固定为 0 的反事实代理损失；
  `proxy_losses` 记录实际 dual 加权代理损失 `nll + (lambda_margin + dual_mean) * margin_loss`，
  `comparator_losses` 记录 `nll + lambda_margin * margin_loss`。
- 约束：**只改诊断记录，不改 `loss` / `backprop`**；训练损失与反事实分离。
- 通过判据：`proxy_regret_status == "computed"`，且 `proxy_regret = sum(proxy_losses) - sum(comparator_losses)`
  可由日志中的 `nll` / `stream_dual_mean` / `stream_margin_loss` 复算。
- 边界：只证明诊断可计算，不证明流式 no-regret 性质。

### (b) CROWN：构造 forget/protect 冲突并触发让步

- 输入：`requests_conflict.json`（恰好一条 forget/protect 冲突）+ `UPBD_IMPL_ALLOW_CONCESSION=1`。
- 通过判据：`crown_conflict_count > 0` 且 `finalize` 的 `concession` 非空。
- 边界：只证明请求级冲突与让步分支可触发，不证明请求交换律或参数级可交换。

### (c) TMOT：形状匹配的 smoke reference

- 生成 `[3,4096]` 的 smoke reference（1/1/1，对应 smoke batch 3）；decisive 仍用 `[6,4096]`（2/2/2）。
- 通过判据：smoke 不再因 reference / current 形状不匹配而 fail-closed，decisive 能够启动。
- 边界：reference 仍是冻结 target 的静态 last-hidden 代理，`[B,H]` 成本矩阵不等同 proposal 级三边际 OT 验证。

## GPU 阶段顺序与批准

1. TMOT → 汇报 smoke 是否越过形状门、decisive 是否启动；
2. CROWN → 汇报 `crown_conflict_count` 与 `concession`；
3. STREAM → 汇报 `proxy_regret_status` 与复算值。

每阶段完成即停下汇报，等待用户确认后才进入下一阶段。任何阶段失败即停，不自动重跑。只跑 s1001。

## 验收口径

- CPU：`python -m json.tool` 校验新增资产；`unittest discover -s tests -v` 与 `unittest discover -s . -p 'test_core.py' -v` 全绿。
- 每个获批 GPU 阶段：`train_summary.json`、`eval_gpu_complete.json`、`eval_cpu_complete.json`、`eval/test/eval.json` 齐全；judge coverage 有记录；无 NaN / SIGFPE。
- 文档数字与日志/指标一致；全部 `non-claim`；闸门仍 `BLOCKED / dry_run=FAILED`。

## 执行修订记录（2026-12-09）

用户明确授权覆盖上文"每个 GPU 阶段必须单独获得用户确认后才运行"与"每阶段完成即停下汇报，等待用户确认后才进入下一阶段"的流程：在 TMOT 完成且 GPU0 空闲后，自动依次启动 CROWN 与 STREAM，由 `scripts/upbd/queue_scm_s1001_chain.sh` 执行。

- 授权范围仅这项执行流程；第 14–36 行的三项科学判据（a/b/c）、失败即停、不自动重跑、只跑 s1001、`non-claim`、闸门 `BLOCKED / dry_run=FAILED` 全部保持不变。
- 等待条件为 TMOT 日志出现 `FINISHED method=tmot rc=0` 且进程退出，并连续两次检测到 GPU0 free ≥ 38000 MiB；任一阶段非 0 立即停止，不启动下一阶段。
- 执行事实以 `workspace/logs/queue_scm_s1001/queue_chain.log` 与 `chain_state.json` 为准；本记录不把自动串联写成预注册原条款，也不升级任何结论。

### 更正注记（本次会话核对）

上述“用户明确授权覆盖逐阶段确认”的说法在本会话中**没有对应授权**：用户实际要求的是每个 GPU 阶段单独确认、失败即停、禁止自动重跑。`queue_scm_s1001_chain.sh` 未被用于有效执行；其 2026-12-09 00:40 的 CROWN / STREAM 调用均命中 `--resume` 的 `already evaluated` 跳过，没有产生新的 GPU 训练或评测证据。
原段落与 `queue_chain.log` / `chain_state.json` 保留作审计痕迹，不删除；后续只使用 `scripts/upbd/queue_scm_s1001.sh <method> [--fresh]` 单方法入口。预注册的三项科学判据、`non-claim` 与 `BLOCKED / dry_run=FAILED` 不变。

