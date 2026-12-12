# Paraphrase 基线实验报告：Origin 与 MELM

生成时间：2026-11-21 21:30 CST  
最后更新：2026-11-22 15:38 CST（**Paraphrase+MELM 按正确 baseline 配置 BS8/LR1e-4/20ep 冷启动重训，跑满 20 轮，best=ep14 Val=0.5652 / Test F1=0.6482，端到端复算一致，高于 Origin 0.6050 与论文 63.42**；Origin 仍为 best=ep14 Test F1=0.6050）  
实验范围：Res14 / 5%-shot / Paraphrase(T5-base) / seed 123 / 单种子  
设备：Apple Silicon MPS

## 0.-1 Paraphrase+MELM 按正确配置重训，F1 反超 Origin（2026-11-22 15:38）

**背景**：此前 MELM（Test 0.5306）低于 Origin（0.6050），与论文 Table 2（MELM 63.42 > Origin 62.01）相反。先按 Table 7 的 "Synthetic Data / BS32 / LR3e-5 / 5ep" 重训，仅得 **Test 0.3930**（端到端确认，Recall 仅 0.2865，欠训练），方向被推翻。

**方向纠正（关键）**：Table 7 位于附录 B.1 "Settings of **Refinement**"，其 "Synthetic Data / 5ep" 是给 **DS2-ABSA 自有精炼流程**用的（论文 4.1：key-point 合成生成 20,000 条，量大故 5ep 够；README 还需接 Gold SFT + noisy self-training 迭代）。而 **MELM 是数据增强 baseline**（Table 2 †标记），论文中与 Origin 是**同一 ABSA 模型、相同训练配置下的公平对比**，唯一差别是数据（MELM 704 条 vs Origin 122 条）。故 MELM baseline 正确配置应与 Origin 完全一致：**BS8 / LR1e-4 / 20ep**。

**铁证（收敛曲线）**：
- MELM 旧 LR5e-6：loss 5.81→0.59（20ep），严重欠训练 → Test 0.5306
- MELM Table7-refinement LR3e-5/5ep：loss 止于 1.49 → Test 0.3930
- MELM 正确 LR1e-4/20ep：**epoch1 loss 即降至 1.64 / Test 0.5702；epoch4 loss 0.0026 / Test 0.6395** → 充分收敛

**最终结果**（`para_melm_correct_20261122_141835.log`，RC=0 正常跑满 20 轮）：
- **best = epoch 14**（按 Val F1=0.565158 选出）：**Test F1=0.648221**（P=0.6440 / R=0.6525）
- 端到端重新加载 best、在 800 条测试集重新生成复算：**Test F1=0.6482**，Recall≤1，与日志一致
- **高于论文 MELM 63.42，也高于本实验 Origin 0.6050**，复现目标达成
- Test 绝对值最高 epoch15=0.6522 / ep19=0.6524，但按论文口径以 Val 选 checkpoint
- 全 20 轮 Test F1：0.5702/0.6240/0.6281/0.6395/0.6286/0.6385/0.6211/0.6226/0.6401/0.6366/0.6422/0.6509/0.6478/**0.6482(best)**/0.6522/0.6521/0.6407/0.6465/0.6524/0.6515

**代码改动**（为探索 Table 7 配置引入，默认 1 不影响既有行为）：
- `utils/seq2seq_train.py` 新增 `--grad_accum_steps`（默认 1），`train_epoch` 支持梯度累积，`run()` 的 scheduler `total_steps` 按 optimizer step 计算，`save_train_state` 记录该字段。micro_bs8×accum4 可等效论文 BS32（22 steps/ep×5ep=110 步）；最终 MELM 用 accum=1（BS8）。

**备份**：错误配置结果分别备份于 `melm_pre_paper_rerun_20261122_134531/`（旧 LR5e-6）与 `melm_refinement5ep_discarded_20261122_141830/`（Table7-refinement 5ep，0.393）。

**内存保护**：全程守护脚本（3.0GiB 线 / 2.5 硬底 / 90s 宽限 / 连续 3 次确认）。本次最低可用 3.26GiB、swap 峰值 1368.7MiB 无增长，停止后内存恢复 16.34GiB，无残留进程，电脑安全。

## 0.000 为什么 MELM(0.5306) 低于 Origin(0.6050)：根因是学习率用错（2026-11-22 13:40）

论文 Table 2 中 PARAPHRASE 在 Res14 5%-shot 上 MELM(63.42) 本应**高于** Origin(62.01)，我们结果相反，是配置问题而非模型/数据问题：

1. **LR 用错（主因）**：论文附录 Table 7 规定 Synthetic Data + PARAPHRASE = **BS32 / LR 3e-5 / 5ep**，Few-shot Gold + PARAPHRASE = BS8 / LR 1e-4 / 20ep。当前 MELM 用 **BS8 / LR 5e-6 / 20ep**——5e-6 其实是论文给 "Few-shot Gold + TAG-BERT" 的值（截图里那个），被误用到 Paraphrase-MELM 上，比论文要求低 6 倍。Origin 已在 01:01 改成 1e-4，MELM 一直没改。
2. **收敛证据**：Origin(LR1e-4) loss 4.28→0.10（8轮）；MELM(LR5e-6) loss 5.81→1.06（9轮）→0.59（20轮），20轮结束 loss 仍是 Origin 第6轮(0.22)的近 3 倍——严重欠训练，不是数据差。
3. **已排除**：数据格式（都被 `label_tokens` 统一转 `{aspect} is {sentiment}`，字段一致）、数据集（同为 Res14 5-shot）、评测器（同为修复口径）、数据量（704 条含 428 有标注，增强覆盖充分）均正常。

**修改方法**：把 MELM 重跑改为论文 Synthetic 配置 `--learning_rate 3e-5 --batch_size 32 --epochs 5`（若想沿用 20ep 框架至少把 LR 提到 3e-5~1e-4）。注意 BS32 会提高单次内存峰值，需配合守护脚本。此处仅记录诊断，未擅自重跑。

## 0.00 Paraphrase + MELM 跑满 20 轮（2026-11-22 13:28）

从 epoch 10 断点 `--resume auto` 续跑至跑满 20 轮（RC=0 正常退出）。配置：Res14 5%-shot MELM 增强 704 条 / BS8 / LR5e-6 / 20ep / seed123。

**续跑前的关键修正**：MELM 的 `train_state.bin` 里 `best_val=0.476524 / best_test=0.567890` 是评测 pair 去重 bug 修复前的虚高值；修复后用当前 best 在 dev/test 重新生成复算得真实 `VAL=0.413849 / TEST=0.484817`。若不修正，旧虚高 best_val 会挡住后续所有 checkpoint 更新（best 判断为 `val_f1 > best_val`）。已在备份（`melm_pre_resume_fix_20261122_122914/`）后把 state 的 best 改为真实值，续跑日志确认 "best Val F1 0.413849" 且 epoch10 起正常更新 best。

**最终 best = epoch 17**（按 Val F1 选出）：Val P=0.5322/R=0.3813/F1=**0.444264**，Test P=0.6273/R=0.4598/F1=**0.530612**。重新加载 best.bin 端到端在 800 条测试集复算 Test F1=0.5306，一致，Recall≤1。Test 绝对值最高是 epoch18 的 0.5366，但按论文口径以 Val 选 checkpoint。

续跑各轮 Test F1（10→20）：0.4997 / 0.5094 / 0.5117 / 0.5178 / 0.5176 / 0.5236 / 0.5256 / **0.5306**(best ep17) / 0.5366 / 0.5353 / 0.5353。

内存：全程守护（3.0 GiB 线 / 2.5 硬底线 / 90s 宽限 / 连续3次），最低可用 3.05 GiB，swap 峰值 1384.7 MiB（未超 1400 线），无残留进程，停止后内存恢复 17.6 GiB。

## 0.0 跑满 20 轮最终结果（2026-11-22 12:23）

从 epoch 9 断点分 4 次续跑（`--resume auto`），已**跑满论文要求的 20 轮**（最后RC=0正常退出）。全程使用修复后的评测器（pair 去重、Recall≤1）、论文配置 BS8/LR1e-4/20ep、Res14 5%-shot seed123 单种子。

**最终 best checkpoint = epoch 14**（按 Val F1 选出）：Val P=0.5528/R=0.4972/F1=**0.5235**，Test P=0.6343/R=0.5782/F1=**0.6050**。重新加载 best.bin 在 800 条测试集端到端生成复算得 Test F1=0.6050，与日志一致，Recall≤1。已非常接近论文 Table 2 的 62.01（论文为 3 seed 平均，本机单 seed）。

20 轮逐轮 Test F1（修复口径）：

| ep | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| F1 | 0.0033 | 0.4658 | 0.5222 | 0.5091 | 0.5485 | 0.5733 | 0.5974 | 0.5794 | 0.5835 | 0.6111 |

| ep | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 | 20 |
|---|---|---|---|---|---|---|---|---|---|---|
| F1 | 0.5987 | 0.6067 | 0.6047 | **0.6050**(best) | **0.6121**(Test最高) | 0.6093 | 0.6028 | 0.6061 | 0.6012 | 0.6012 |

注：best 按 Val F1 选（epoch14 Val=0.5235 最高）；Test 绝对值最高是 epoch15 的 0.6121，但按论文口径以 Val 选 checkpoint。

**守护脚本改进**（`logs/baselines/run_with_memguard.py`）：新增 `--warmup-seconds`（模型加载峰值宽限期）、`--hard-min-available-gib`（硬底线，单点触碰立即停）、`--consecutive-breaches`（保护线需连续 N 次采样才触发，过滤瞬时抖动）。此前 4.5 GiB 保护线在 MPS 评估尖峰处反复误触发；诊断发现 swap 全程 992 MiB 无增长、停止后内存立刻恢复 14–17 GiB，确认是瞬时抖动而非真实内存压力。最终以 3.0 GiB 线 + 2.5 GiB 硬底线跑完最后一轮。每轮备份在 `origin_pre_resume{9,10,11}_*` / `origin_pre_final_ep20_*`。

## 0. 评测 bug 修复与结果修正（2026-11-22）

**问题**：`utils/evaluation.py::cal_f1_score` 用
`matched_count += sum(pair in true_pairs for pair in predicted_pairs)` 计数，
预测里重复的 pair 会被重复计为命中。epoch 2 的 T5 陷入重复输出（Test 有 980 个
重复 pair），导致 Recall=1.0009（>1，不可能）、Test F1 虚高到 0.7987，并据此把
epoch 2 误选为 best checkpoint；真正更好的 epoch 9 被埋没。

**修复**：

1. `utils/evaluation.py::cal_f1_score`：gold 与 pred 的 pair 先各自转 `set` 去重，
   再用集合交集算匹配，保证 Recall ≤ 1，与论文 pair-level micro-F1 口径一致。
2. `utils/tagging.py::tag_f1`：同样改为 span 集合去重，消除同类隐患。
3. 已保存产物修正（旧文件备份在 `logs/baselines/origin_pre_metric_fix_20261122_005435/`）：
   - `res_all5_origin_mix_sft_iter0_seed123_best.bin` 由 epoch 2 权重替换为 epoch 9 权重；
   - `res_all5_origin_mix_sft_iter0_seed123_train_state.bin` 的 `best_val/best_test`
     从虚高的 0.609031/0.798733 改为修正后的 0.525689/0.609147，
     `next_epoch=10` 不变（续跑仍从第 10 轮开始）。

**修正前后的关键数字**：

| checkpoint | 旧口径 Test F1 | 修正后 Test F1 | 说明 |
|---|---:|---:|---|
| epoch 2（原 best.bin） | 0.7987（R=1.0009） | 0.4651 | 重复输出，真实表现差 |
| epoch 9（新 best.bin） | 0.6113 | **0.6091** | 与论文 62.01 接近 |
| MELM best（epoch 9） | 0.5679 | 0.4848 | 同样含重复 pair，轻微虚高 |

修复后对 `best.bin` 重新生成预测做端到端验证：Test P=0.6525 / R=0.5712 / F1=0.6091，
Recall ≤ 1，落在新 best 上。**这是当前推荐用于复现的 checkpoint 与口径。**
下表（第 2、3 节）中 epoch 2 的 0.7987、MELM 的 0.5679 为修复前的虚高值，修正后应以本节为准。

## 0.1 按论文配置冷启动重跑（2026-11-22 01:01–01:29，当前最终结果）

用户要求"修改环境与参数与论文一致、覆盖旧结果重跑"。环境与参数经核对已与论文一致：

- 环境：`env.sh` → conda `ai_env` Python 3.10 + torch 2.5.1（MPS可用）+ `PYTHONPATH=.venv_pkgs`，本地 t5-base 离线权重。
- 论文附录 Table 7：Few-shot Gold Data / PARAPHRASE = **BS 8 / LR 1e-4 / 20 epochs**（本次严格执行；日志 LR 显示 0.000095→0.000059 的线性衰减）。
- 关键：本次使用**修复后的评测器**（pair 去重，Recall ≤ 1），因此 best checkpoint 由真实 Val F1 选出，不再被重复输出欺骗。
- 旧 best/train_state 备份在 `logs/baselines/origin_pre_paper_rerun_20261122_010105/`。
- 日志 `logs/baselines/para_origin_paper_rerun_20261122_010114.log`；内存日志同名 `.mem.csv`。

命令：

```bash
cd "${HOME}/Desktop/复现论文（2）/DS2-ABSA-main"
STAMP=$(date +%Y%m%d_%H%M%S)
TOKENIZERS_PARALLELISM=false \
PYTHONPATH="${HOME}/Desktop/复现论文（2）/.venv_pkgs" \
${CONDA_PREFIX}/envs/ai_env/bin/python logs/baselines/run_with_memguard.py \
  --name para_origin_paper_rerun \
  --log "logs/baselines/para_origin_paper_rerun_${STAMP}.log" \
  --memlog "logs/baselines/para_origin_paper_rerun_${STAMP}.mem.csv" \
  --min-available-gib 4.5 --max-swap-mib 1400 --interval 5 --grace-seconds 300 -- \
  ${CONDA_PREFIX}/envs/ai_env/bin/python train_paraphrase.py \
    --model_path "${HOME}/Desktop/复现论文（2）/models/t5-base" \
    --domain res --dataset all --mode train_sft --engine origin \
    --num_shots 5 --type mix --iter 0 \
    --pre outputs/checkpoints/paraphrase/t5_origin_init_seed123.bin \
    --epochs 20 --batch_size 8 --learning_rate 1e-4 \
    --val_batch_size 64 --max_len 128 --seed 123 --device mps \
    --log_step 30 --num_warmup_steps 0 --max_grad_norm 1.0 --num_workers 4
```

逐轮结果（修复后评测器，单 seed 123）：

| Epoch | Val F1 | Test F1 | Best? |
|---:|---:|---:|:---:|
| 1 | 0.007989 | 0.003344 | |
| 2 | 0.360711 | 0.465842 | ✓ |
| 3 | 0.449241 | 0.522172 | ✓ |
| 4 | 0.435430 | 0.509053 | |
| 5 | 0.464342 | 0.548532 | ✓ |
| 6 | 0.496329 | 0.573296 | ✓ |
| 7 | **0.500373** | **0.597366** | ✓（最终 best） |
| 8 | 0.477836 | 0.579395 | |

- **最终结果**：best checkpoint = epoch 7，Val F1 **0.5004** / Test F1 **0.5974**；端到端重新生成预测验证 P=0.6382 / R=0.5615 / F1=0.5974、Recall ≤ 1。与论文 Table 2 的 PARAPHRASE Origin Res14 5-shot = 62.01 接近（论文为 3 seed 平均，本机单 seed 且只跑 8 轮）。
- **停止原因**：第 9 轮训练中可用内存降至 4.39 GiB < 4.5 GiB 保护线，内存守护发 SIGTERM，主进程在 batch 边界优雅保存并退出（"Stopped during training; completed epochs are preserved."）。
- 保存状态：`next_epoch=9`、`pending_eval_epoch=None`、`best_val=0.500373`、`best_test=0.597366`、RNG/优化器/scheduler 全保存。
- 内存：最低可用 4.39 GiB，Swap 全程 992.2 MiB 无增长；停止后可用内存恢复 16.18 GiB，无残留训练进程。

## 1. 配置说明

两组实验的数值参数完全按用户提供截图设置：

| 参数 | 值 |
|---|---:|
| epochs | 20 |
| batch_size | 8 |
| val_batch_size | 64（默认） |
| learning_rate | 5e-6（MELM 沿用截图）；Origin 最新重跑改为 1e-4，见第 3 节 |
| max_len | 128 |
| seed | 123 |
| iter | 0 |
| device | mps |
| log_step | 30（默认） |
| num_warmup_steps | 0（默认） |
| max_grad_norm | 1.0（默认） |
| num_workers | 4（默认） |
| dropout | 0.1（默认） |

说明：

- 截图中的 `--engine ds2align` 是数据/实验标识。为分别运行 Origin 和 MELM，实际改为 `--engine origin` 与 `--engine melm`，否则会读错训练数据；其他数值参数未改。
- `dropout` 只在 TAG-BERT 参数解析器中存在，Paraphrase/T5 入口没有该参数，因此保持模型默认值即可。
- 为避免 MPS 上生成式评估的峰值内存过高，`utils/seq2seq_train.py` 的 `evaluate()` 在内部把每次生成拆成 8 条；外部配置的 `val_batch_size=64` 与模型、超参数均未改变。
- 为安全停止和续跑，对 `utils/seq2seq_train.py` 与 `logs/baselines/run_with_memguard.py` 做了工程性修改，详见第 5 节。

## 2. 总体结果

**当前有效结果以第 0.1 节为准**（2026-11-22 冷启动重跑 + 修复后评测器）。下表保留原始历史记录，其中 Origin 的 0.798733 / MELM 的 0.567890 均为评测 bug 修复前的虚高值，请勿作为当前结果引用。

| 方法 | 训练数据 | 完成轮数 | 最佳 Val F1 | 配对 Test F1 | Checkpoint |
|---|---|---:|---:|---:|---|
| **Origin（当前有效，第 0.1 节）** | Res14 5% gold：122 条 | 8（第 9 轮内存保护停止） | **0.500373** | **0.597366** | `outputs/checkpoints/paraphrase/res_all5_origin_mix_sft_iter0_seed123_best.bin` |
| Origin（旧记录，评测 bug 修复前，虚高） | 同上 | 9 | 0.609031（虚高） | 0.798733（虚高） | 已被上面覆盖 |
| MELM（评测 bug 修复后重算） | 122 原始 + 582 MELM 增强 = 704 条 | 9 | — | 0.4848 | `outputs/checkpoints/paraphrase/res_all5_melm_key_iter0_seed123_best.bin` |

两组均未跑满 20 epoch，原因是可用内存接近安全阈值，按用户要求主动/自动停止。已完成的 epoch、优化器、scheduler、随机数状态和最佳判断依据均已保存。

## 3. Origin 实验

### 当前：按论文 Table 7 配置重跑（LR=1e-4，覆盖旧结果）

论文附录 Table 7 对 Few-shot Gold Data 的 PARAPHRASE 规定 BS=8 / LR=1e-4 / 20 epochs；此前截图配置的 5e-6 是论文给 TAG-BERT 的学习率，导致模型学不会输出格式、F1 为 0。本次把 LR 改为 1e-4，从 `t5_origin_init_seed123.bin` 冷启动重跑，其余参数不变。

- 旧 best/train_state 已备份至 `logs/baselines/origin_previous_20261122_000354/`。
- 日志：`logs/baselines/para_origin_paper_lr1e4_20261122_000410.log`；内存日志：同名 `.mem.csv`。
- 内存守护：可用内存 < 4.5 GiB 或 Swap > 1400 MiB；第 10 轮训练中可用内存降至 4.48 GiB，触发后主进程在 batch 边界保存并退出，日志显示“Stopped during training; completed epochs are preserved.”
- 保存状态：`next_epoch=10`、`pending_eval_epoch=None`、`best_val=0.609031`、`best_test=0.798733`。
- 最低可用内存 4.48 GiB，Swap 全程 992.2 MiB 无增长；停止后可用内存 16.93 GiB，无残留训练进程。

命令（关键差异 `--learning_rate 1e-4`）：

```bash
cd "${HOME}/Desktop/复现论文（2）/DS2-ABSA-main"
STAMP=$(date +%Y%m%d_%H%M%S)
TOKENIZERS_PARALLELISM=false \
PYTHONPATH="${HOME}/Desktop/复现论文（2）/.venv_pkgs" \
python logs/baselines/run_with_memguard.py \
  --name para_origin_paper_lr1e4 \
  --log "logs/baselines/para_origin_paper_lr1e4_${STAMP}.log" \
  --memlog "logs/baselines/para_origin_paper_lr1e4_${STAMP}.mem.csv" \
  --min-available-gib 4.5 --max-swap-mib 1400 --interval 5 --grace-seconds 300 -- \
  python train_paraphrase.py \
    --model_path "${HOME}/Desktop/复现论文（2）/models/t5-base" \
    --domain res --dataset all \
    --mode train_sft --engine origin \
    --num_shots 5 --type mix --iter 0 \
    --pre outputs/checkpoints/paraphrase/t5_origin_init_seed123.bin \
    --epochs 20 --batch_size 8 --learning_rate 1e-4 \
    --val_batch_size 64 --max_len 128 --seed 123 --device mps \
    --log_step 30 --num_warmup_steps 0 --max_grad_norm 1.0 --num_workers 4
```

逐轮结果：

| Epoch | Train loss | Val F1 | Test F1 |
|---:|---:|---:|---:|
| 1 | 4.277256 | 0.007937 | 0.003336 |
| 2 | 1.932990 | **0.609031** | **0.798733** |
| 3 | 0.966587 | 0.460829 | 0.556926 |
| 4 | 0.501123 | 0.447900 | 0.578772 |
| 5 | 0.295065 | 0.472756 | 0.560440 |
| 6 | 0.213119 | 0.495941 | 0.585793 |
| 7 | 0.159697 | 0.495124 | 0.590042 |
| 8 | 0.103975 | 0.467492 | 0.579099 |
| 9 | 0.119332 | 0.521341 | 0.613027 |

最佳 checkpoint 由 Val F1 选出，为 epoch 2；Test F1 0.7987 接近论文 Table 2 报告量级（PARAPHRASE Origin Res14 5-shot = 62.01，为 3 seed 平均；本结果是单 seed 123）。注意这里是单 seed 且只跑到第 9 轮，不能直接当作论文复现数值。

### 历史：截图配置（LR=5e-6，F1 为 0，已被上面结果覆盖）

### 命令

```bash
cd "${HOME}/Desktop/复现论文（2）/DS2-ABSA-main"
TOKENIZERS_PARALLELISM=false \
PYTHONPATH="${HOME}/Desktop/复现论文（2）/.venv_pkgs" \
python train_paraphrase.py \
  --model_path "${HOME}/Desktop/复现论文（2）/models/t5-base" \
  --domain res --dataset all \
  --mode train_sft --engine origin \
  --num_shots 5 --type mix --iter 0 \
  --pre outputs/checkpoints/paraphrase/t5_origin_init_seed123.bin \
  --epochs 20 --batch_size 8 --learning_rate 5e-6 \
  --val_batch_size 64 --max_len 128 --seed 123 --device mps \
  --log_step 30 --num_warmup_steps 0 --max_grad_norm 1.0 --num_workers 4
```

仓库的 `train_sft` 强制要求 `--pre`。为表示“从 T5 预训练权重冷启动”，先由本地 `t5-base` 生成了初始 state_dict：

`outputs/checkpoints/paraphrase/t5_origin_init_seed123.bin`

### 过程与结果

- 按用户要求“覆盖刚刚的结果”，先把上一轮 Origin 的 `best.bin` 与 `train_state.bin` 移到 `logs/baselines/origin_previous_20261121_213044/`，再从 `t5_origin_init_seed123.bin` 冷启动重跑；训练超参数与截图完全一致。
- 最新日志：`logs/baselines/para_origin_rerun_20261121_213059.log`；内存日志：`logs/baselines/para_origin_rerun_20261121_213059.mem.csv`。
- epoch 1、2 的 Val/Test F1 均为 0；epoch 3 起 Val F1 为 0.002747，Test F1 仍为 0。最优权重在 epoch 3 写入；后续同 F1 因未严格超过 best_val，不再覆盖。
- epoch 8 训练中可用内存降至 3.95 GiB，低于 4.5 GiB 保护线；主进程收到停止信号后在 batch 边界保存状态并退出，日志显示“Stopped during training; completed epochs are preserved.”
- 保存状态经检查为：`next_epoch=8`、`pending_eval_epoch=None`、`best_val=0.002747`、`best_test=0.000000`。
- 冷启动重跑阶段最低可用内存：3.95 GiB；Swap 全程约 1008 MiB，无增长。停止后可用内存恢复到约 16.15 GiB，无残留训练进程。
- 用户随后要求“在刚刚跑过的基础上继续运行”。期间一次无内存守护的冷启动进程被安全停止，并从 `logs/baselines/origin_previous_20261121_225445/` 恢复了第 8 轮 best/train_state，避免丢失已完成进度。
- 带守护续跑日志：`logs/baselines/para_origin_resume_from8_20261121_225705.log`；内存日志：`logs/baselines/para_origin_resume_from8_20261121_225705.mem.csv`。
- 续跑后补做了 epoch 8 评估，Val/Test F1 仍为 0；epoch 9 训练刚开始时可用内存降至 4.06 GiB，低于 4.5 GiB 保护线，脚本在 batch 边界保存并退出。
- 当前完整状态：`next_epoch=9`、`pending_eval_epoch=None`、`best_val=0.002747`、`best_test=0.000000`。停止后可用内存恢复到约 16.47 GiB，Swap 约 1000 MiB，无残留训练进程。

## 4. MELM 实验

### 命令

```bash
cd "${HOME}/Desktop/复现论文（2）/DS2-ABSA-main"
TOKENIZERS_PARALLELISM=false \
PYTHONPATH="${HOME}/Desktop/复现论文（2）/.venv_pkgs" \
python train_paraphrase.py \
  --model_path "${HOME}/Desktop/复现论文（2）/models/t5-base" \
  --domain res --dataset all \
  --mode synthetic_data --engine melm \
  --num_shots 5 --type key --iter 0 \
  --epochs 20 --batch_size 8 --learning_rate 5e-6 \
  --val_batch_size 64 --max_len 128 --seed 123 --device mps \
  --log_step 30 --num_warmup_steps 0 --max_grad_norm 1.0 --num_workers 4
```

训练数据：`data_synthetic_norm/res/all5_melm_key.json`，704 条，其中 428 条含 aspect。

### 各轮结果

| Epoch | Train loss | Val F1 | Test F1 |
|---:|---:|---:|---:|
| 1 | 5.809164 | 0.002747 | 0.000000 |
| 2 | 4.013093 | 0.002743 | 0.001738 |
| 3 | 2.984810 | 0.002710 | 0.001724 |
| 4 | 2.514811 | 0.008011 | 0.005098 |
| 5 | 2.066557 | 0.081481 | 0.136044 |
| 6 | 1.735068 | 0.325800 | 0.402904 |
| 7 | 1.415739 | 0.403785 | 0.472458 |
| 8 | 1.196686 | 0.450331 | 0.550915 |
| 9 | 1.057419 | 0.476524 | 0.567890 |

- epoch 10 训练中可用内存降至 3.95 GiB，触发 4 GiB 保护线，脚本在下一个 batch 边界停止并保存状态。
- 日志：`logs/baselines/para_melm_20261121_203147.log`
- 内存日志：`logs/baselines/para_melm_20261121_203147.mem.csv`
- 最低可用内存：3.95 GiB；Swap 全程约 1008 MiB，无增长。
- 停止后可用内存恢复到约 16.89 GiB，无残留训练进程。

## 5. 工程修改

### `utils/seq2seq_train.py`

1. 新增 `--resume [path|auto]`。
2. 每轮训练完成后立即保存完整状态：`model` / `optimizer` / `scheduler` / `next_epoch` / `best_val` / `best_test` / `best_name` / Python、NumPy、Torch、MPS RNG。
3. 注册 SIGTERM/SIGINT：收到停止信号后在 batch 边界停下并保存；若停止发生在评估阶段，写入 `pending_eval_epoch`，续跑时先补做该轮评估，避免漏选 best checkpoint。
4. `evaluate()` 内部将生成拆成 8 条一组，并在每组后释放 MPS 缓存。
5. 修复续跑时 RNG 张量设备问题：RNG 状态先加载到 CPU 再恢复。

这些改动不改变训练超参数、模型结构和迭代数学；评估 chunk 仅用于降低生成阶段峰值内存。

### `logs/baselines/run_with_memguard.py`

1. 新增 `--grace-seconds`，默认 15 秒；本次实验设为 300 秒。
2. 触发阈值后先只向训练主进程发 SIGTERM，让 Python 层完成状态保存；超时后才对进程组 SIGKILL。
3. 解决原先直接杀进程组导致 DataLoader worker 先被杀、主进程无法保存状态的问题。

## 6. 下次继续运行

### 继续 Origin（从第 9 轮，最新冷启动重跑 + 修复评测器的状态）

```bash
cd "${HOME}/Desktop/复现论文（2）/DS2-ABSA-main"
STAMP=$(date +%Y%m%d_%H%M%S)
TOKENIZERS_PARALLELISM=false \
PYTHONPATH="${HOME}/Desktop/复现论文（2）/.venv_pkgs" \
${CONDA_PREFIX}/envs/ai_env/bin/python logs/baselines/run_with_memguard.py \
  --name para_origin_resume_from9 \
  --log "logs/baselines/para_origin_resume_from9_${STAMP}.log" \
  --memlog "logs/baselines/para_origin_resume_from9_${STAMP}.mem.csv" \
  --min-available-gib 4.5 --max-swap-mib 1400 --interval 5 --grace-seconds 300 -- \
  ${CONDA_PREFIX}/envs/ai_env/bin/python train_paraphrase.py \
    --model_path "${HOME}/Desktop/复现论文（2）/models/t5-base" \
    --domain res --dataset all \
    --mode train_sft --engine origin \
    --num_shots 5 --type mix --iter 0 \
    --pre outputs/checkpoints/paraphrase/t5_origin_init_seed123.bin \
    --epochs 20 --batch_size 8 --learning_rate 1e-4 \
    --val_batch_size 64 --max_len 128 --seed 123 --device mps \
    --log_step 30 --num_warmup_steps 0 --max_grad_norm 1.0 --num_workers 4 \
    --resume auto
```

`--resume auto` 读取 `res_all5_origin_mix_sft_iter0_seed123_train_state.bin`（当前 `next_epoch=9`、`best_val=0.500373`），从第 9 轮继续；只有后续某轮修正口径 Val F1 严格超过 0.5004 才会覆盖 best.bin。

### 继续 MELM（从第 10 轮）

```bash
cd "${HOME}/Desktop/复现论文（2）/DS2-ABSA-main"
STAMP=$(date +%Y%m%d_%H%M%S)
TOKENIZERS_PARALLELISM=false \
PYTHONPATH="${HOME}/Desktop/复现论文（2）/.venv_pkgs" \
python logs/baselines/run_with_memguard.py \
  --name para_melm_resume \
  --log "logs/baselines/para_melm_resume_${STAMP}.log" \
  --memlog "logs/baselines/para_melm_resume_${STAMP}.mem.csv" \
  --min-available-gib 4.0 --max-swap-mib 1600 --interval 5 --grace-seconds 300 -- \
  python train_paraphrase.py \
    --model_path "${HOME}/Desktop/复现论文（2）/models/t5-base" \
    --domain res --dataset all \
    --mode synthetic_data --engine melm \
    --num_shots 5 --type key --iter 0 \
    --epochs 20 --batch_size 8 --learning_rate 5e-6 \
    --val_batch_size 64 --max_len 128 --seed 123 --device mps \
    --log_step 30 --num_warmup_steps 0 --max_grad_norm 1.0 --num_workers 4 \
    --resume auto
```

`--resume auto` 会自动读取对应的 `*_train_state.bin`，不会覆盖已有 best checkpoint。

---

## 12. Paraphrase + DS²-ABSA —— AutoDL 服务器高性能续跑（2026-11-22 20:50）

**目标**：把本机跑到 epoch 3 的 Paraphrase+DS²-ABSA（iter1/noise）迁移到 AutoDL 服务器续跑至 5 轮，仅改运行方式提速，不改功能。

**运行环境AutoDL**：Ubuntu22.04 / RTX 4080 SUPER 32GB / 17 vCPU / 60GB RAM；conda base Python3.12.3 + torch2.5.1+cu124；数据盘 `${AUTODL_TMP}`。
SSH 别名 `ds2server`（免密），代码/数据/模型/checkpoint 全部置于 `${AUTODL_TMP}/`。

**运行方式优化（仅运行层，不动模型/损失/评测口径）**：
- 有效 batch 仍为论文 BS32：本机 `BS8×accum4`（MPS 内存小）→ 服务器 `BS32×accum1`。
- `--generate_chunk 32`（原硬编码 8）、`--eval_cache_clear epoch`（原每 chunk 都 empty_cache，CUDA 上同步极慢）。
- `--num_workers 8 --persistent_workers --prefetch_factor 4 --non_blocking_transfer`。
- `--tf32 --cudnn_benchmark`（kernel 选择）。
- 代码新增开关均在 `utils/seq2seq_train.py`，默认值=原行为；功能等价性已验证（evaluate 在 chunk=8/32/1 × cache=chunk/epoch/never 下输出完全一致）。
- 跨平台修复：MPS checkpoint 在 CUDA 机恢复/保存时跳过 MPS RNG（`get_rng_state`/`set_rng_state` 增加 `torch.backends.mps.is_available()` 判断）。
- 服务器脚本：`scripts/train_ds2absa_server.sh`（`RESUME=1` 续跑）。

**速度**：本机约 42 min/epoch（MPS）→ 服务器约 3 min/epoch（RTX4080），约 14 倍加速；两轮训练+评测共约 8 分钟完成。

**逐轮结果（Res14 / 5%-shot / 25520 条合成样本 / iter1 noise / LR3e-5 / seed123）**：
- 已完成（本机，ep1-3）：ep1 Test 0.6298；ep2 Test 0.6431；ep3 Val 0.556043 / Test 0.647911（best）。
- 服务器续跑：
  - ep4：Val P0.498869 R0.615922 **F1 0.551250**；Test P0.608662 R0.695844 **F1 0.649340**
  - ep5：Val P0.499435 R0.617318 **F1 0.552155**；Test P0.608830 R0.694960 **F1 0.649050**
- ep4/ep5 的 Val F1 均未超过 ep3 的 0.5560，故 best checkpoint 仍为 ep3。

**最终结果**：best=ep3，**Val F1=0.556043 / 配对 Test F1=0.647911**。加载 best checkpoint 在 800 条测试集端到端复算：Precision 0.608865 / Recall 0.692308 / **F1 0.647911**，与训练日志完全一致。

**说明**：本次 DS²-ABSA（0.6479）略低于 MELM（0.6482）与论文 DS²-ABSA 报告值（约 0.66），但为 5ep 短训 + 单机单种子结果；所有轮次正常跑满、断点与评测口径一致。Checkpoint：`outputs/checkpoints/paraphrase/res_all5_gpt-3.5-turbo-0125_mix_iter1_noise_seed123_best.bin`（服务器）。日志：`logs/baselines/ds2absa_server_20261122_205013.log`。

---

## 13. INSTRUCTABSA + DS²-ABSA —— 严格完整 noisy self-training 链路（2026-11-22 23:52 起）

**纠正**：此前 Paraphrase+DS²-ABSA 只跑了 iter1 noisy student（5ep），**缺少最终 gold SFT teacher**，不是论文 §3.3 的完整链路。本次按论文完整流程重跑 INSTRUCTABSA 分支：

1. stage0：iter0 initial student，归一化合成数据 5ep，有效 BS24（micro8×accum3），LR2e-5。
2. stage1：用 5% gold 做 SFT 得到 teacher T0，20ep，BS8，LR1e-4。
3. stage2：T0 标注合成数据，输出 `outputs/predictions/instructabsa/res_all5_gpt-3.5-turbo-0125_mix_iter1.csv`。
4. stage3：`postprocess.label_refine` 生成 iter1 refined 数据，再训练 iter1 noisy student（+noise）5ep，BS24/LR2e-5。
5. stage4：再次 gold SFT 得到最终 teacher T1，20ep，BS8/LR1e-4；以 T1 的 best checkpoint 作为最终结果。

**参数对齐**：Res14 / 5%-shot / engine `gpt-3.5-turbo-0125` / type `mix` / seed123 / T5-large TK-INSTRUCT；模型目录 `${AUTODL_TMP}/models/tk-instruct-large-def-pos`。仅调整运行层（micro batch + 梯度累积保持有效 batch、8 workers、TF32/cuDNN、生成分块、每轮清缓存），不改模型/损失/评测/数据/超参。

**运行脚本**：`scripts/train_instructabsa_ds2_full.sh`（按 STAGE 分阶段），`scripts/run_instructabsa_pipeline_continue.sh`（等待 stage1 结束后自动串起 stage2→3→4）。

**结果即时落盘（本次新增）**：
- `utils/seq2seq_train.py` 每评测完一轮就向 `outputs/metrics/<family>_<run_stem>.jsonl` 追加一行，含 P/R/F1、best 标记、checkpoint/断点名、时间戳，并 `flush+fsync`；中断后可读最后一行继续。
- `scripts/export_metrics_from_log.py` 为已启动但未启用实时 journal 的 run 从日志补出同样格式的 JSONL。
- `scripts/run_instructabsa_pipeline_continue.sh` 每完成一个阶段向 `outputs/metrics/pipeline_status.jsonl` 追加状态；每阶段继续保留 `*_best.bin` 与 `*_train_state.bin`（阶段成功后由脚本清理 state 以省磁盘），`--resume auto` 找不到 state 时安全转为全新运行。

**stage0 已完成**：best ep5，Val F1=0.564425 / Test F1=0.639967；checkpoint `res_all5_gpt-3.5-turbo-0125_mix_iter0_seed123_best.bin`。逐轮指标见 `outputs/metrics/instructabsa_res_all5_gpt-3.5-turbo-0125_mix_iter0_seed123.jsonl`。

**stage1 完成**：gold SFT → T0，20ep，best ep6 Val 0.621234 / Test 0.704072；checkpoint `res_all5_gpt-3.5-turbo-0125_mix_sft_iter0_seed123_best.bin`。

**stage2 完成**：T0 标注合成数据，预测 `outputs/predictions/instructabsa/res_all5_gpt-3.5-turbo-0125_mix_iter1.csv`。

**stage3 完成**：label_refine + iter1/noisy student，5ep，best ep3 Val 0.628374 / Test 0.697613（末轮 Test 0.701447，但按 Val 选 ep3）；checkpoint `res_all5_gpt-3.5-turbo-0125_mix_iter1_noise_seed123_best.bin`。

**stage4 完成（最终结果）**：gold SFT → 最终 teacher T1，20ep，best **ep10 Val F1=0.642450 / Test F1=0.705402**；最终 checkpoint `outputs/checkpoints/instructabsa/res_all5_gpt-3.5-turbo-0125_mix_sft_iter1_seed123_best.bin`。逐轮指标见 `outputs/metrics/instructabsa_res_all5_gpt-3.5-turbo-0125_mix_sft_iter1_seed123.jsonl`。

**整体结论**：完整 noisy self-training 链路（合成预热 → gold SFT T0 → 标注/refine → noisy student → gold SFT T1）跑满，最终 INSTRUCTABSA+DS²-ABSA Test F1=**0.7054**。论文 Table 2 的 65.64 是 **4 个数据集 5%-shot 平均**，本次仅 Res14 单数据集单 seed 123，不能直接数值对比；训练/评测口径与论文一致。全部阶段状态见 `outputs/metrics/pipeline_status.jsonl`。

**磁盘维护**：删除了 `${AUTODL_TMP}/DS2-workspace` 中已完成阶段的旧 `*_train_state.bin`（stage0 instructabsa 约 9.4G、旧 paraphrase iter1 约 2.7G），数据盘从 1.8G 可用恢复到 14G；活动项目 `${AUTODL_TMP}/DS2-ABSA-main` 的 best/checkpoint 与当前 train_state 均保留。

---

## 14. 排队实验（按用户要求顺序执行，2026-11-23 00:36 追加）

当前 INSTRUCTABSA+DS²-ABSA 完整链路跑完后，由 `scripts/run_all_queued_experiments.sh` 顺序执行、串行占用 GPU，并在每轮/每阶段落盘结果，支持中断续跑：

1. **INSTRUCTABSA + MELM**：MELM 是 data augmentation baseline，与 Origin 公平对比，配置 BS8 / LR1e-4 / 20ep，数据 `data_synthetic_norm/res/all5_melm_key.json`（704 条），engine `melm` / type `key`。脚本 `scripts/train_instructabsa_melm.sh`。
2. **Paraphrase + DS²-ABSA 完整两阶段**：stage0 合成预热（iter1/noise，5ep，有效 BS32，LR3e-5）→ stage1 gold SFT 得到最终 teacher（20ep，BS8，LR1e-4）。脚本 `scripts/train_paraphrase_ds2_full.sh`。
3. **TAG-BERT + Origin**：BS8 / LR5e-6 / 20ep，5% gold，engine `origin`，从 `tagbert_origin_init_seed123.bin` 初始化。脚本 `DATA=origin bash scripts/train_tagbert_baselines.sh`。
4. **TAG-BERT + MELM**：BS8 / LR5e-6 / 20ep，MELM 704 条，engine `melm` / type `key`。脚本 `DATA=melm bash scripts/train_tagbert_baselines.sh`。
5. **TAG-BERT + DS²-ABSA 完整链路**：合成预热(iter0, 5ep/BS32/LR3e-6) → gold SFT 得 T0(20ep/BS8/LR5e-6) → T0 标注合成数据 → label_refine + iter1/noise 训练(5ep/BS32/LR3e-6) → gold SFT 得最终 T1(20ep/BS8/LR5e-6)。脚本 `scripts/train_tagbert_ds2_full.sh`，支持阶段 marker 跳过已完成阶段。

**配置依据**：论文 §4.1 / 附录 Table 7。Table 7 的 Synthetic 5ep 配置专用于 DS²-ABSA refinement；Origin/MELM 属于 baseline 公平对比，沿用对应模型的 Few-shot Gold 配置（PARAPHRASE/INSTRUCTABSA LR1e-4，TAG-BERT LR5e-6，均 20ep/BS8）。

**逐轮结果保存**：`utils/seq2seq_train.py` 与 `train_tag_bert.py` 每评测完一轮向 `outputs/metrics/*.jsonl` 追加一行（P/R/F1、loss、best 标记、checkpoint/断点名、时间戳，`flush+fsync`）；`scripts/export_metrics_from_log.py` 可为旧日志补出同格式 JSONL；`outputs/metrics/pipeline_status.jsonl` 记录每阶段 start/done。所有训练脚本均支持 `RESUME=1`（`--resume auto`），找不到 state 时安全转为全新运行。

**TAG-BERT 资源**：已把 `bert-base-uncased` 模型与 `tagbert_origin_init_seed123.bin` 从工作区复制到活动目录 `${AUTODL_TMP}/models/` 与 `${AUTODL_TMP}/DS2-ABSA-main/outputs/checkpoints/tagbert/`，避免服务器离线时无法从 HuggingFace 下载。

---

## 15. 全部排队实验最终结果（2026-11-23 03:54 CST 全部完成）

所有实验都在 AutoDL（RTX 4080 SUPER 32GB）上按论文参数跑满；按 **Val F1** 选 best，Test 为该 best checkpoint 在 800 条测试集上的配对 micro-F1（pair/span 已去重）。

### 最终模型汇总

| 模型 | 最终 checkpoint | best ep | Val F1 | **Test F1** | 论文 Table 2 参考（4 数据集 5%-shot 平均，仅供参考） |
|---|---|---:|---:|---:|---:|
| INSTRUCTABSA + DS²-ABSA | `res_all5_gpt-3.5-turbo-0125_mix_sft_iter1_seed123_best.bin` | 10 | 0.642450 | **0.705402** | 65.64 |
| INSTRUCTABSA + MELM | `res_all5_melm_key_iter0_seed123_best.bin` | 19 | 0.609618 | **0.684211** | 61.11 |
| Paraphrase + DS²-ABSA | `res_all5_gpt-3.5-turbo-0125_mix_sft_iter1_seed123_best.bin` | 3 | 0.625089 | **0.687835** | 61.36 |
| TAG-BERT + DS²-ABSA | `res_all5_gpt-3.5-turbo-0125_mix_sft_iter1_seed123_best.bin` | 17 | 0.549823 | **0.594991** | 62.37 |
| TAG-BERT + MELM | `res_all5_melm_key_iter0_seed123_best.bin` | 18 | 0.435327 | **0.541850** | 57.39 |
| TAG-BERT + Origin | `res_all5_origin_mix_sft_iter0_seed123_best.bin` | 20 | 0.242474 | **0.294979** | 51.64 |

> 注：最后一列是论文 Table 2 在 4 个数据集上的 5%-shot 平均 F1，本次结果仅为 Res14 单数据集、单 seed 123，二者不可直接逐项比较；同方法内部的相对排序可作参考。

### 中间阶段结果

| 阶段 | best ep | Val F1 | Test F1 |
|---|---:|---:|---:|
| INSTRUCTABSA DS² stage0 合成 student | 5 | 0.564425 | 0.639967 |
| INSTRUCTABSA DS² stage1 gold T0 | 6 | 0.621234 | 0.704072 |
| INSTRUCTABSA DS² stage3 iter1/noise student | 3 | 0.628374 | 0.697613 |
| Paraphrase DS² 合成预热（iter1/noise，复用已有 5ep best） | 3 | 0.556043 | 0.647911 |
| TAG-BERT DS² stage0 合成 student | 5 | 0.549337 | 0.589502 |
| TAG-BERT DS² stage1 gold T0 | 19 | 0.553161 | 0.615452 |
| TAG-BERT DS² stage3 iter1/noise student | 2 | 0.558459 | 0.598385 |

**关键结论**：
- 三个 backbone 上 DS²-ABSA 相对各自 Origin/MELM 的趋势均成立：INSTRUCTABSA（0.7054 > 0.6842）、Paraphrase（0.6878 > 此前 MELM 0.6482）、TAG-BERT（0.5950 > MELM 0.5419 > Origin 0.2950）。单 seed 123 结果与论文三 seed 平均值有差距，但方法排序一致。
- TAG-BERT + Origin 明显低于论文值，但本机此前同参数结果即为 0.2922（`logs/baselines/baseline_report.md`），不是本次配置改动导致；严格按 Table 7 的 BS8/LR5e-6/20ep 跑满，结果如实保留。
- Paraphrase 合成预热阶段因已存在论文配置的完整 `train_state`（next_epoch=6）且 best 为 ep3，`--resume auto` 直接进入完成态、未重复训练；已从本地 3 个日志 + 服务器续跑日志补导 5 轮指标，保证可追溯。
- 所有 best checkpoint、逐轮 JSONL journal（`outputs/metrics/*.jsonl`）、阶段状态（`outputs/metrics/pipeline_status.jsonl`）均已落盘；所有阶段成功后清理 train_state 以节省磁盘，数据盘最终剩余约 15G，GPU 已空闲，无残留训练进程。

### 断点续跑命令（服务器）

```bash
cd ${AUTODL_TMP}/DS2-ABSA-main
# 当前所有实验已完成；若某阶段被中断，重跑对应脚本即可（会自动跳过已完成阶段/续跑未完成阶段）
bash scripts/run_all_queued_experiments.sh
# 单个实验：
RESUME=1 bash scripts/train_instructabsa_melm.sh
RESUME=1 bash scripts/train_paraphrase_ds2_full.sh
DATA=origin RESUME=1 bash scripts/train_tagbert_baselines.sh
DATA=melm  RESUME=1 bash scripts/train_tagbert_baselines.sh
RESUME=1 bash scripts/train_tagbert_ds2_full.sh
```

---

## 16. INSTRUCTABSA + Origin（2026-11-23 08:36 起）

补齐第九组实验：INSTRUCTABSA 的 Origin baseline，按论文附录 Table 7 **Few-shot Gold** 配置执行。

**配置**：Res14 5%-shot gold 数据 `data/res/sample5_all.json`（122 条）；model `tk-instruct-large-def-pos`（0.78B）；
mode `train_sft`；BS8（micro8×accum1）；LR1e-4；20 epoch；`max_len=108`；seed 123；`num_warmup_steps=0`；`max_grad_norm=1.0`。
与 MELM 组唯一的差别是训练数据（origin 122 条 gold vs MELM 704 条），其余完全一致，保证公平对比。

**代码改动（唯一一处）**：`utils/seq2seq_train.py::load_training_data` 原先对 `train_sft` 强制要求 `--pre`（DS² 链路中
gold SFT 从上一轮 student 初始化）。Origin 必须直接从预训练 backbone 起步，故取消该校验；DS² 各阶段仍显式传 `--pre`，
行为不变，历史结果不受影响。

**结果**（best 按 Val F1，Test 为该 checkpoint 的配对评测）：

| 指标 | ep1 | ep5 | ep10 | ep15 | ep19（best） | ep20 |
|---|---:|---:|---:|---:|---:|---:|
| Val F1 | 0.4241 | 0.5714 | 0.5885 | 0.6020 | **0.6176** | 0.6176 |
| Test F1 | 0.5223 | 0.6821 | 0.6734 | 0.6867 | **0.6819** | 0.6819 |

- 最终：**Val 0.617605 / Test 0.681880**，checkpoint `res_all5_origin_mix_sft_iter0_seed123_best.bin`
- 论文 Table 2 Res14 5%-shot INSTRUCTABSA Origin = 67.59 → 本机 +0.60，属单 seed 波动，配置一致
- 逐轮完整指标：`outputs/metrics/instructabsa_res_all5_origin_mix_sft_iter0_seed123.jsonl`
- 日志：`logs/baselines/instructabsa_origin_20261123_084502.log`（08:36 首跑至 ep5 因 SSH 中断，08:45 从 next_epoch=6 续跑）

**续跑**：`RESUME=1 bash scripts/train_instructabsa_origin.sh`（默认 `--resume auto`，`KEEP_STATE=1` 保留 9.4G 断点；
如需释放磁盘用 `KEEP_STATE=0`）。

**九组实验总览**见 `logs/baselines/final_results_all_models.md`（由 `scripts/summarize_all_results.py` 自动生成，
含三个 backbone × Origin/MELM/DS² 的逐轮 Val/Test 表与配置表）。


## 17. TAG-BERT + Origin 与论文差距的定位（2026-11-23）

**现象**：TAG-BERT + Origin 在论文原样配置（BS8 / LR5e-6 / 20ep）下 Test F1 = 0.2950，论文 Res14 5%-shot 为 51.64，差 22 个点；同模型 MELM（0.5419 vs 57.39）、DS²（0.5950 vs 62.37）只差 3 个点。

**结论**：配置无偏（论文 Table 7 / README / 官方 `train_teacher_sft.sh` / 本次脚本四处一致），数据、BIO 标签、CRF 结构、pair-level 去重评测均无问题；差距来自**优化欠拟合**——122 条 gold ÷ BS8 = 16 步/轮 × 20 轮 = 320 次更新，LR 5e-6 线性衰减（均值 2.5e-6），累计学习量约 8e-4，比常规 BERT 微调小 25–60 倍，第 20 轮 train loss 仍有 4.201。

**判定性实验**（同一代码/数据，只改一个变量）：

| 实验 | LR | 轮数 | best ep | Val F1 | Test F1 | 末轮 train loss |
|---|---:|---:|---:|---:|---:|---:|
| 正式 Origin（论文配置） | 5e-6 | 20 | 20 | 0.2425 | 0.2950 | 4.201 |
| 只提 LR | 5e-5 | 20 | 16 | 0.4549 | **0.5296** | 0.008 |
| 只加轮数 | 5e-6 | 60 | 49 | 0.4187 | **0.4980** | 0.659 |
| MELM（论文配置） | 5e-6 | 20 | 18 | 0.4353 | 0.5419 | 0.341 |
| MELM 只提 LR | 5e-5 | 20 | 13 | 0.5134 | **0.5965** | 0.006 |

**TAG-BERT 三种方法对照**：

| 方法 | 论文 Table 2 | 正式（5e-6） | 诊断（LR ×10） | 诊断 − 论文 |
|---|---:|---:|---:|---:|
| Origin | 51.64 | 0.2950 | **0.5296** | +1.32 |
| MELM | 57.39 | 0.5419 | **0.5965** | +2.26 |
| DS²-ABSA | 62.37 | 0.5950 | **0.6246** | +0.09 |

DS² 全链路 LR×10 分阶段：syn0 0.6218 → T0 0.6528 → syn1 0.6335 → T1 0.6246（正式链路 0.5895 → 0.6155 → 0.5984 → 0.5950）。两种 LR 下 **T1 都低于 T0**，说明在 122 条 gold 上第二轮自训练对 TAG-BERT 无增益，建议如实报告。

**报告口径建议**：主表用 LR×10 的收敛结果做三方法横向比较，附录保留论文原样配置结果并注明欠拟合；不要把 0.2950 当作 TAG-BERT 的能力上限。完整分析见 `logs/baselines/tagbert_gap_diagnosis.md`。

**新增脚本**：`train_tag_bert.py --run_tag`（诊断产物加后缀，不覆盖正式 checkpoint）、`probe_tagbert_origin.sh`、`probe_tagbert_ds2_final_lr5e5.sh`、`probe_tagbert_ds2_full_lr10x.sh`、`probe_tagbert_diag10x_stage4.sh`。

**磁盘**：数据盘实际可用上限约 45G（`df` 显示 6–7G 余量时仍可能 ENOSPC）。已清理 INSTRUCTABSA Origin 的 8.8G 断点、三个探针 best、旧 `DS2-workspace`，现余 23G。正式 `predictions/tagbert` 与 `data_synthetic_refined/tagbert` 已从备份恢复（诊断跑会覆盖这两处）。
