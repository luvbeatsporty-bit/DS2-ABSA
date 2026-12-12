# TAG-BERT + Origin 与论文差距的定位报告（Res14 / 5%-shot / seed123）

> 触发问题：TAG-BERT + Origin 本次 Test F1 = **0.2950**，论文 Table 2 的 Res14 5%-shot 为 **51.64**，差 22 个点；而同模型 MELM（0.5419 vs 57.39，差 3.2）与 DS²-ABSA（0.5950 vs 62.37，差 2.9）都只差个位数。本文逐项对照论文与代码，定位原因。

## 1. 结论

1. **配置没有偏**：论文 Table 7、仓库 README、仓库官方脚本 `scripts/train_teacher_sft.sh`、本次运行的 `scripts/train_tagbert_baselines.sh` 四处的 TAG-BERT few-shot gold 超参完全一致 —— **BS 8 / LR 5e-6 / 20 epochs**。
2. **数据、标签、模型、评测都没有问题**：122 条 5% gold 与测试集无重叠；9 类 BIO + CRF 与论文描述一致；评测为 pair-level micro-F1 并去重，三个 backbone 共用同一套评测算子，MELM / DS² 在同一评测算子下都落在论文量级。
3. **真正原因是优化欠拟合**：122 条 / BS8 = **16 步每轮**，20 轮只有 **320 次参数更新**，LR 从 5e-6 线性衰减到 0（平均 2.5e-6）。第 20 轮训练损失仍有 **4.201**（同配置 MELM 0.341、DS² 的 T1 0.210），编码器基本没被任务适配，CRF 头只能输出接近"全 O"的标注 → Val 0.24 / Test 0.295。
4. **判定性实验证明只差在收敛**（同一份代码、同一数据、只改一个变量）：
   - 只把 LR 从 5e-6 提到 5e-5（仍 20 轮）→ **Test 0.5296**（论文 51.64，**+1.32**），训练损失降到 0.008；
   - 只把轮数从 20 拉到 60（仍 5e-6）→ **Test 0.4980**（best 在 ep49），ep60 单轮 0.5068。
   两条独立路径都能回到论文量级，说明差距是"学习预算"而非"代码错误"。
5. 同一现象在 MELM 上复现：5e-6 → 0.5419，5e-5 → **0.5965**（+5.5）。可见 Table 7 的 5e-6 在本实现下对 TAG-BERT 系整体偏低，Origin 因为没有任何预适配，受损最重。

## 2. 配置核对（四处一致）

| 来源 | BS | LR | Epochs |
|---|---:|---:|---:|
| 论文 Table 7（Few-shot Gold Data, TAG-BERT） | 8 | 5e-6 | 20 |
| 仓库 README 超参表（Gold data, TAG-BERT） | 8 | 5e-6 | 20 |
| 仓库 `scripts/train_teacher_sft.sh`（`tagbert)` 分支） | 8 | 5e-6 | 20 |
| 本次 `scripts/train_tagbert_baselines.sh` / `train_instructabsa_origin.sh` | 8 | 5e-6 | 20 |

其余：`bert-base-uncased`、`max_len 128`、`dropout 0.1`、`seed 123`、`num_warmup_steps 0`、`max_grad_norm 1.0`、AdamW（wd 0.01，bias/LayerNorm 清零）。这些也与仓库默认一致。

## 3. 代码逐项核对

| 检查项 | 实际情况 | 判定 |
|---|---|---|
| 训练数据 | `data/res/sample5_all.json` = 122 条，与 `test_all.json`（800 条）无 ID 重叠，是 `train_all.json` 的随机 5% 子集 | 正常 |
| 数据分布 | 122 条 / 171 个 aspect，多 aspect 句占比、句长与全集一致 | 正常 |
| 标签体系 | `LABEL_LIST` 共 9 类（O + B/I × 4 极性），与 CRF 输出维度 `num_labels=9` 一致 | 正常 |
| 模型结构 | `bert-base-uncased` → dropout 0.1 → `Linear(768, 9)` → `torchcrf.CRF`，与论文"bert-base-uncased followed by a CRF layer for BIO tagging"一致 | 正常 |
| 损失 | CRF 负对数似然（`-crf(logits, tags, mask, reduction="mean")`），`batch_first=True` | 正常 |
| 优化器 | AdamW，两组参数（wd 0.01 / 0），`get_linear_schedule_with_warmup(warmup=0)` | 正常但 LR 极小 |
| 评测 | pair-level micro-F1，gold/pred 均按 (aspect, polarity, start, end) 去重 | 正常 |
| 交叉验证 | 同评测算子下 MELM 0.5419、DS² 0.5950，均在论文 ±3 内 | 排除评测偏差 |

## 4. 学习预算：问题的量化来源

| 量 | 数值 |
|---|---|
| 训练样本 | 122 |
| batch size | 8 |
| 步/轮 | ⌈122/8⌉ = **16** |
| 总步数（20 轮） | **320** |
| LR 轨迹 | 5e-6 → 0 线性衰减，均值 2.5e-6 |
| 累计学习量 Σ(lr·step) | ≈ **8.0e-4** |
| 常规 BERT 微调参考 | ≥1000 步 × 2e-5~5e-5 ≈ 2e-2~5e-2 |

即本设置的总学习量比常规 BERT 微调小 **25~60 倍**。BERT 编码器在这种预算下几乎维持预训练状态，只有随机初始化的 CRF/分类头在学，输出退化为大量 O 标签，所以 P/R 双低。

## 5. 判定性实验

固定代码、数据、seed、BS、max_len，只动一个变量：

| 实验 | LR | 轮数 | best ep | Val F1 | **Test F1** | 末轮 train loss |
|---|---:|---:|---:|---:|---:|---:|
| 正式 Origin（论文配置） | 5e-6 | 20 | 20 | 0.2425 | **0.2950** | 4.201 |
| 探针 A：只提 LR | 5e-5 | 20 | 16 | 0.4549 | **0.5296** | 0.008 |
| 探针 B：只加轮数 | 5e-6 | 60 | 49 | 0.4187 | **0.4980** | 0.659（ep60 单轮 0.5068） |
| MELM（论文配置） | 5e-6 | 20 | 18 | 0.4353 | 0.5419 | 0.341 |
| MELM 探针：只提 LR | 5e-5 | 20 | 13 | 0.5134 | **0.5965** | 0.006 |

两条独立路径（×10 LR 或 ×3 轮数）都能到达 0.50 附近，与论文 51.64 相差 ±1.8 以内。MELM 同向改善（+5.5），说明不是 Origin 独有的偶发问题。

## 6. 一个自洽性检验

论文自己给出的 Res14 Origin 是：**2%-shot 37.49，5%-shot 51.64**——数据更多，分数更高。而本次 5%-shot 在论文 LR 下只有 **29.50**，比论文的 2%-shot 还低 8 个点。若数据或评测存在系统性缺陷，MELM / DS² 不可能同时落在论文量级；只有"欠拟合"能同时解释这两件事。

## 7. DS² 链路是否同样受影响

DS² 的 T0/T1 是从合成数据预热的 student 初始化，编码器已获得任务适配，因此 5e-6 下训练损失能降到 0.17 / 0.21，没有 Origin 那么极端。但合成阶段本身也是 3e-6，同样偏小。诊断结果：

| 设置 | 说明 | Val F1 | Test F1 |
|---|---|---:|---:|
| 正式 DS² T1（5e-6 全程） | 论文配置 | 0.5498 | 0.5950 |
| 诊断 1：只把最终 gold SFT 提到 5e-5 | 从正式 iter1 noisy student 出发 | 0.5472 | **0.6141** |
| 诊断 2：全链路 LR ×10（3e-5 / 5e-5） | stage0 → stage4 全部放大 | 0.5975 | **0.6246** |

全链路 LR ×10 的分阶段结果（与正式链路逐阶段对照）：

| 阶段 | 正式（论文 LR） | 诊断（LR ×10） | 变化 |
|---|---:|---:|---:|
| stage0 合成预热（25,520 条 × 5ep） | 0.5895 | **0.6218** | +3.2 |
| stage1 gold SFT → T0 | 0.6155 | **0.6528** | +3.7 |
| stage2 T0 标注 + refine | — | — | — |
| stage3 iter1 noisy student（5ep） | 0.5984 | **0.6335** | +3.5 |
| stage4 gold SFT → T1（最终） | 0.5950 | **0.6246** | +3.0 |

值得记录的一个现象：两种 LR 下 **T1 都低于 T0**（正式 0.5950 < 0.6155；诊断 0.6246 < 0.6528），且 T1 的最优轮都出现在很早（诊断 T1 的 best 在 ep1，Val 0.5975）。说明在 Res14 5%-shot 这个规模上，TAG-BERT 的第二轮自训练没有带来增益，反而因为合成标签噪声把第一轮 teacher 的决策边界带偏了；合成阶段 25,520 条数据相对 122 条 gold 的权重过大是可能原因。这一点与 LR 无关，属于方法在该数据集上的真实行为，建议如实报告而不是调参掩盖。

## 7.1 TAG-BERT 三种方法的复现对照

| 方法 | 论文 Table 2（Res14 5%-shot） | 正式跑（Table 7 原样，5e-6） | 诊断跑（LR ×10） | 诊断 − 论文 |
|---|---:|---:|---:|---:|
| Origin | 51.64 | 0.2950 | **0.5296** | +1.32 |
| MELM | 57.39 | 0.5419 | **0.5965** | +2.26 |
| DS²-ABSA | 62.37 | 0.5950 | **0.6246** | +0.09 |

把学习率放大到与 320 步预算匹配的量级后，TAG-BERT 一整行（三个方法、三个点）都回到论文 ±2.3 以内，且方法排序（DS² > MELM > Origin）保持不变。这进一步确认：0.2950 是超参与实现步数不匹配造成的欠拟合，而不是 TAG-BERT 在本数据上的能力上限，也不是评测口径问题。

## 8. 建议的三种报告口径

- **口径 A（严格按论文 Table 7）**：保留 0.2950，并在表中注明"该配置下 TAG-BERT Origin 未收敛（train loss 4.20），属论文超参与本实现步数不匹配"。
- **口径 B（同等学习预算，推荐用于三方法横向比较）**：TAG-BERT 三方法统一放大 LR（合成 3e-5 / gold 5e-5），Origin 0.5296、MELM 0.5965、DS² 见上表。只有优化收敛度一致时，模型间差异才反映方法差异。
- **口径 C（两条都报）**：主表用 B，附录用 A 并说明差异来源——这也是最稳妥的写法，既不篡改论文超参，也不把欠拟合误读成"TAG-BERT 能力上限"。

不建议把 0.2950 直接当作 TAG-BERT 的能力上限，也不建议为了对齐 51.64 而反复调参后隐去论文原始配置的结果。

## 9. 复现命令

```bash
# 口径 A：论文原始超参
cd ${AUTODL_TMP}/DS2-ABSA-main
RESUME=1 bash scripts/train_tagbert_baselines.sh      # Origin / MELM，5e-6 / 20ep
RESUME=1 bash scripts/train_tagbert_ds2_full.sh       # DS² 五阶段

# 口径 B：诊断（LR ×10），产物带 _diag10x 后缀，不覆盖正式结果
bash scripts/probe_tagbert_ds2_final_lr5e5.sh         # 只换最终 teacher 的 LR
bash scripts/probe_tagbert_ds2_full_lr10x.sh          # 全链路 LR ×10
bash scripts/probe_tagbert_diag10x_stage4.sh          # 单独重跑 stage4（配额不足导致保存失败时用）
```

> 磁盘提示：AutoDL 数据盘 `${AUTODL_TMP}` 标称 50G，但实际可用上限约 45G（`df` 会显示 6–7G 余量时写入仍报 ENOSPC）。本次 stage4 首次运行即因此失败。建议保持 ≥8G 真实余量，及时删除已完成阶段的 `*_train_state.bin`（110M 模型的 state 约 1.3G，770M 模型约 8.8G）。

产物：`outputs/metrics/tagbert_*.jsonl`（逐轮）、`outputs/checkpoints/tagbert/*_best.bin`、`outputs/metrics/pipeline_status.jsonl`（阶段状态）。诊断脚本通过 `--run_tag` 加后缀，避免覆盖论文配置的正式 checkpoint。
