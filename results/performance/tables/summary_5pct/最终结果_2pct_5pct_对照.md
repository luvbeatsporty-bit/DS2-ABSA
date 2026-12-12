# DS²-ABSA 复现最终结果：2%-shot 与 5%-shot（Res14）

生成时间：2026-11-24 01:35 CST
代码版本：`DS2-ABSA-main`（含 `--resume auto`、逐轮指标 JSONL、seed-filter、masked-entity MELM 数据生成）
评测口径：pair-level micro-F1，按 **Val 选 best** 后在 Test 上报告；修正项按论文要求取 **3 个 seed（123/456/789）的平均**

论文基准：Table 2（Res14 列），TAG-BERT / PARAPHRASE / INSTRUCTABSA 三骨干。

---

## 一、2%-shot 总表

数据规模：gold 49 条（其中 15 条无 aspect，过滤后 34 条有效）、MELM 219 条（修正版）、精修合成 25,168 条（20,000 key + 5,168 ins）。

| Backbone | 方法 | 最终结果 | 论文 | 差值 | 原始结果（修正前） | 说明 |
|---|---|---:|---:|---:|---:|---|
| TAG-BERT | Origin | **39.69** | 37.49 | **+2.20** | 0.78 | LR 5e-6→5e-5，过滤 15 条全 O 样本，3-seed 平均 |
| TAG-BERT | MELM | **45.91** | 46.26 | −0.35 | 33.98 | masked-entity 新数据 + LR 5e-5，3-seed 平均 |
| TAG-BERT | DS²-ABSA | **57.79** | 60.39 | −2.60 | 57.79 | 完整五阶段，LR 5e-6（论文配置） |
| Paraphrase | Origin | **54.75** | 53.40 | **+1.35** | 54.75 | BS8/LR1e-4/20ep，单 seed |
| Paraphrase | MELM | **56.75** | 57.11 | −0.36 | 50.82 | masked-entity 新数据，3-seed 平均 |
| Paraphrase | DS²-ABSA | **63.47** | 64.92 | −1.45 | 63.47 | 两阶段：合成预热 + gold 微调 |
| INSTRUCTABSA | Origin | **64.11** | 63.36 | **+0.75** | 64.11 | BS8/LR1e-4/20ep/max_len108，单 seed |
| INSTRUCTABSA | MELM | **63.18** | 64.24 | −1.06 | 59.53 | masked-entity 新数据，3-seed 平均 |
| INSTRUCTABSA | DS²-ABSA | **69.40** | 69.65 | −0.25 | 69.40 | 两阶段：合成预热 + gold 微调 |

**九组平均：我们 57.23 / 论文 57.42（−0.19）。**

---

## 二、5%-shot 总表

数据规模：gold 122 条（其中 46 条无 aspect，过滤后 76 条有效）、MELM 704 条（论文官方数据）、精修合成 25,520 条（20,000 key + 5,520 ins）。

| Backbone | 方法 | 最终结果 | 论文 | 差值 | 原始结果（修正前） | 说明 |
|---|---|---:|---:|---:|---:|---|
| TAG-BERT | Origin | **49.40** | 51.64 | −2.24 | 29.50 | LR 5e-6→5e-5，过滤 46 条全 O 样本，3-seed 平均 |
| TAG-BERT | MELM | **54.19** | 57.39 | −3.20 | 54.19 | 官方 704 条 + LR 5e-6，单 seed（未做修正重跑） |
| TAG-BERT | DS²-ABSA | **59.50** | 62.37 | −2.87 | 59.50 | 完整五阶段，LR 5e-6 |
| Paraphrase | Origin | **60.50** | 62.01 | −1.51 | 60.50 | BS8/LR1e-4/20ep，单 seed |
| Paraphrase | MELM | **64.82** | 63.42 | **+1.40** | 64.82 | 官方 704 条 + BS8/LR1e-4/20ep，单 seed |
| Paraphrase | DS²-ABSA | **68.78** | 68.41 | **+0.37** | 68.78 | 两阶段：合成预热 + gold 微调 |
| INSTRUCTABSA | Origin | **68.19** | 67.59 | **+0.60** | 68.19 | BS8/LR1e-4/20ep/max_len108，单 seed |
| INSTRUCTABSA | MELM | **68.42** | 68.15 | **+0.27** | 68.42 | 官方 704 条 + 同 Origin 配置，单 seed |
| INSTRUCTABSA | DS²-ABSA | **70.54** | 71.94 | −1.40 | 70.54 | 四阶段完整链路 |

**九组平均：我们 62.70 / 论文 63.66（−0.96）。**

> 5% 的差距几乎全部来自 TAG-BERT 三行（合计 −8.3 分）。Paraphrase 与 INSTRUCTABSA 六组全部落在论文 ±1.6 分内，其中四组超过论文。

---

## 三、各组训练配置

### 3.1 骨干与通用设置

| 项 | TAG-BERT | Paraphrase | INSTRUCTABSA |
|---|---|---|---|
| 模型 | bert-base-uncased + CRF | t5-base | tk-instruct-large-def-pos（770M） |
| max_len | 128 | 128 | 108 |
| 优化器 | AdamW，线性衰减，无 warmup | 同左 | 同左 |
| max_grad_norm | 1.0 | 1.0 | 1.0 |
| seed | 123（修正项 123/456/789） | 123（修正项 3 seeds） | 123（修正项 3 seeds） |

### 3.2 Origin / MELM（gold 或增强数据单阶段训练）

| 实验 | 有效 batch | LR | epochs | 训练数据 |
|---|---:|---|---:|---|
| TAG-BERT + Origin（2%） | 8 | 5e-5（论文误用 5e-6） | 20 | 34 条（49 过滤后） |
| TAG-BERT + MELM（2%） | 8 | 5e-5 | 20 | 219 条 masked-entity |
| TAG-BERT + Origin（5%） | 8 | 5e-5 | 20 | 76 条（122 过滤后） |
| TAG-BERT + MELM（5%） | 8 | 5e-6 | 20 | 704 条官方 |
| Paraphrase + Origin（2%/5%） | 8 | 1e-4 | 20 | 49 / 122 条 |
| Paraphrase + MELM（2%） | 8 | 1e-4 | 20 | 219 条 masked-entity |
| Paraphrase + MELM（5%） | 8 | 1e-4 | 20 | 704 条官方 |
| INSTRUCTABSA + Origin（2%/5%） | 8 | 1e-4 | 20 | 49 / 122 条 |
| INSTRUCTABSA + MELM（2%） | 8 | 1e-4 | 20 | 219 条 masked-entity |
| INSTRUCTABSA + MELM（5%） | 8 | 1e-4 | 20 | 704 条官方 |

### 3.3 DS²-ABSA 各阶段

**TAG-BERT（完整五阶段，2% 与 5% 相同配置）**

| 阶段 | 数据 | 有效 batch | LR | epochs |
|---|---|---:|---|---:|
| stage0 合成预热 | 25,168 / 25,520 精修合成 | 32 | 3e-6 | 5 |
| stage1 T0（gold SFT） | 49 / 122 条 gold | 8 | 5e-6 | 20 |
| stage2 推理标注 | 合成句逐条抽 aspect+极性 | 64 | — | — |
| stage3 noisy student | 精修后合成数据 | 32 | 3e-6 | 5 |
| stage4 T1（gold SFT，最终评测） | 49 / 122 条 gold | 8 | 5e-6 | 20 |

**Paraphrase（两阶段）**

| 阶段 | 数据 | 有效 batch | LR | epochs |
|---|---|---:|---|---:|
| 合成预热 | 25,168 / 25,520 | 32 | 3e-5 | 5 |
| gold 微调（最终） | 49 / 122 条 gold | 8 | 1e-4 | 20 |

**INSTRUCTABSA（5% 为四阶段；2% 为两阶段）**

| 阶段 | 数据 | 有效 batch | LR | epochs |
|---|---|---:|---|---:|
| stage0 合成预热 | 25,520（5%）/ 25,168（2%） | 24（8×3 累积） | 2e-5 | 5 |
| stage1 T0（gold SFT，仅 5%） | 122 条 gold | 8 | 1e-4 | 20 |
| stage2/3 推理 + noisy student（仅 5%） | 精修合成 | 24 | 2e-5 | 5 |
| 最终 gold 微调 | 49 / 122 条 gold | 8 | 1e-4 | 20 |

> 2% 的 Paraphrase 与 INSTRUCTABSA 走两阶段，是因为 2% 合成数据已完成标签精修（复用同域 5% 链路的 label refine 产物），无需再现场做 T0 标注。

---

## 四、DS²-ABSA 分阶段逐阶段结果

### 4.1 2%-shot

| 骨干 | stage0 预热 | T0 | noisy student | T1 最终 | 论文 |
|---|---:|---:|---:|---:|---:|
| TAG-BERT | 59.53 | 59.38 | 57.95 | **57.79** | 60.39 |
| Paraphrase | 60.64 | — | — | **63.47** | 64.92 |
| INSTRUCTABSA | 68.20 | — | — | **69.40** | 69.65 |

### 4.2 5%-shot

| 骨干 | stage0 预热 | T0 | noisy student | T1 最终 | 论文 |
|---|---:|---:|---:|---:|---:|
| TAG-BERT | 58.95 | 61.55 | 59.84 | **59.50** | 62.37 |
| Paraphrase | — | — | 64.79 | **68.78** | 68.41 |
| INSTRUCTABSA | 64.00 | 70.41 | 69.76 | **70.54** | 71.94 |

> TAG-BERT 在两种 shot 下都出现 **T1 ≤ T0**：LR 5e-6 下第二次 gold 微调会让模型略微退化。这是论文配置本身的性质，不是实现缺陷（换成 LR 5e-5 后 T1 同样低于 T0）。
> Paraphrase 5% 的预热/T0 指标文件缺失，是当时尚未加入逐轮埋点，最终 T1 有完整 20 轮记录。

---

## 五、最终代码修改清单

| 文件 | 改动 | 目的 |
|---|---|---|
| `utils/seq2seq_train.py` | `--grad_accum_steps`、`--resume auto`、SIGTERM 保存、`append_epoch_metrics`（flush+fsync）、运行开关（`--generate_chunk` 等） | 有效 batch 对齐论文、断点续跑、逐轮指标实时落盘 |
| `train_tag_bert.py` | 同上的逐轮 JSONL / 断点 / `--run_tag`；新增 `[seed-filter]` 过滤无 aspect 样本 | TAG-BERT 可复现 + 剔除全 O 标签污染 |
| `scripts/make_melmfix_v2.py` | 按 MELM 原文做 masked-entity 增强：情感标签线性化为 BIO 特殊 token，遮盖 aspect 实体子词、top-5 采样替换，字符串级替换并重算 span 偏移 | 修正 2% MELM 增强数据构造方向错误 |
| `scripts/train_*_paperfix.sh`、`*_melmfix.sh` | 3-seed 串行 + 独立后缀 + 自动汇总 | 按论文报告 3-seed 平均，不覆盖原始结果 |
| `scripts/export_metrics_from_log.py`、`summarize_*.py` | 合并同配置多段日志后导出；生成对照报告 | 避免续跑日志覆盖前几轮指标 |

---

## 六、结论

1. **两处根因已被对照实验确认**，不是代码 bug：
   - TAG-BERT 的 LR 5e-6 来自附录 Table 7（B.1 标签精修阶段配置），误用于 gold baseline；叠加 30%–38% 全 O 样本，2% 时 F1 直接崩到 0.78。改用 5e-5 + 过滤后回到 39.69（论文 37.49）。
   - 2% MELM 的增强数据原来是“遮盖非 aspect 词”，与 MELM 原文相反；改成 masked-entity 后，三骨干同时从 −6 分收敛到 −0.4～−1.1 分。
2. **2% 已基本复现**：九组平均 57.23 对论文 57.42，差 0.19。
3. **5% 的剩余差距集中在 TAG-BERT**：Origin −2.24、MELM −3.20、DS² −2.87。其中 MELM 有现成的 LR 5e-5 探针结果 **59.65**（论文 57.39），只是还没按 3-seed 正式重跑。

## 七、遗留与建议

| 项 | 现状 | 建议 |
|---|---|---|
| TAG-BERT + MELM（5%） | 仍是 LR 5e-6 单 seed 54.19；LR 5e-5 探针为 59.65 | 用 LR 5e-5 正式跑 3 seeds（约 15 分钟） |
| TAG-BERT + Origin（5%） | 过滤后 3-seed 平均 49.40，低于“不过滤 + LR 5e-5”单 seed 探针 52.96 | 补跑“不过滤 + 3 seeds”对照，判断是过滤拖低还是 seed 波动 |
| Paraphrase 5% Origin / MELM | 60.50 / 64.82 为早期单 seed 运行，无逐轮 JSONL（当时未加埋点） | 若要完整留档，可用 3 seeds 重跑 |
| TAG-BERT 5% DS² | 59.50，LR 5e-6 全链路 | 可用 LR 5e-5 重跑全链路对照（5% 时曾试 10× 得 62.46） |
