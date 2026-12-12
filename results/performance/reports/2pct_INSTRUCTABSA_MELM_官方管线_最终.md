# 2% INSTRUCTABSA + MELM 改用官方 MELM 管线重跑（3 seeds）——最终对比报告

生成时间：2026-11-24 16:15
数据/指标/日志来源：服务器 `ds2server:${AUTODL_TMP}/DS2-ABSA-main`，均已回传至本目录同级结构。

---

## 一、结论

**换成论文对应的官方 MELM 管线后，2% INSTRUCTABSA + MELM 从「低于 Origin」翻转为「高于 Origin」，方向与论文一致。**

| 指标 | 数值 |
|---|---|
| MELM（官方管线，3 seeds） | **65.60** |
| Origin（gold 49，1 seed） | 64.11 |
| 论文 MELM / Origin | 64.24 / 63.36 |
| 相对 Origin | **+1.49**（论文 +0.88） |
| 相对论文 MELM | **+1.36** |

---

## 二、根因复盘：之前为什么偏低

2% 的 MELM 增强数据从来不是论文的 MELM 造出来的。

| 版本 | 生成方式 | 与论文字面定义的差距 |
|---|---|---|
| v2 `all2_melmfix_key.json`（219 条） | 手写 BERT-base：句首加极性前缀，遮盖 aspect 首子词后 top-5 替换 | 没有「把标签线性化并嵌入序列」；负例不增强（占比 6.8% vs 官方 39.2%）；候选词未排除句内词与反向极性词，出现 `beers→snacks` 类噪声 |
| v3 `all2_melmv3_key.json`（229 条） | 同上，补了负例扩增与候选词约束 | 仍然只是「句首极性前缀」，不是标签线性化；实体预测仍是单模型 top-k 替换 |
| **official `all2_melmoff_key.json`（278 条）** | **官方 MELM 代码：XLM-R-base + 标签 token 插在实体两侧 + 双模型（mu/sigma）采样 + 5 轮生成（seed 42–46）** | **与论文附录 B.2 完全对应** |

**关键验证**：本地留有官方代码与当时跑 5% 的产物（`MELM_absa/work/res5/ckpt.pt` + `aug_seed42..46.entity`）。用同一套 `convert_conll_to_synthetic.py` 重跑转换，**100% 复原服务器上那份 704 条 official 5% 数据**（704 条 / 276 负例 / 472 唯一句，句子集合完全重合）。这证明 5% 的 MELM 走的是官方管线，而 2% 此前是手写版——两边口径不一致，之前的「MELM < Origin」对比从根上不成立。

### 另一个必须修的问题：2% 上 MELM 欠训练

官方默认超参（20 epochs / LR 1e-5）在 49 句 gold 上只有 **80 步**，实体预测准确率仅 0.62%，生成出马拉雅拉姆文乱码（`staff → ചുമതല`），49 条里 23 条因 token/标签不匹配被丢弃。

调整为 **200 epochs / LR 5e-5** 后：valid loss 3.011 → **0.093**，实体准确率 → 15.3%，每轮生成通过 43–47/49 条，文本正常：

- `Winnie and her staff are the best crew ...` → `Winnie and her maids are the best service ...`
- `beers and well priced wines` → `beages and well priceed sauces`

---

## 三、四种配置逐 run 明细（Test F1，按 Val 选最佳轮次）

### Origin（gold 49 条，单 seed 123）

| run | best ep | Val F1 | Test F1 | P | R |
|---|---:|---:|---:|---:|---:|
| seed123 | 13 | 56.62 | 64.11 | 64.74 | 63.48 |

### MELM v2 — 手写 BERT 版（219 条）

| run | best ep | Val F1 | Test F1 | P | R |
|---|---:|---:|---:|---:|---:|
| seed123 | 14 | 56.11 | 63.29 | 62.00 | 64.63 |
| seed456 | 11 | 54.79 | 63.11 | 63.53 | 62.69 |
| seed789 | 11 | 53.82 | 63.13 | 66.57 | 60.04 |
| **均值** | — | **54.91** | **63.18** | 64.03 | 62.45 |

### MELM v3 — 手写 BERT 版改进（229 条）

| run | best ep | Val F1 | Test F1 | P | R |
|---|---:|---:|---:|---:|---:|
| seed123 | 9 | 54.77 | 60.70 | 62.74 | 58.80 |
| seed456 | 3 | 56.95 | 64.87 | 68.47 | 61.63 |
| seed789 | 4 | 56.71 | 62.51 | 68.90 | 57.21 |
| **均值** | — | **56.14** | **62.69** | 66.70 | 59.21 |

### MELM official — 官方管线（278 条）★

| run | best ep | Val F1 | Test F1 | P | R |
|---|---:|---:|---:|---:|---:|
| seed123 | 14 | 55.95 | **66.61** | 68.02 | 65.25 |
| seed456 | 8 | 56.71 | **64.16** | 65.71 | 62.69 |
| seed789 | 8 | 57.14 | **66.03** | 68.37 | 63.84 |
| **均值** | — | **56.60** | **65.60** | 67.37 | 63.93 |

### DS²-ABSA（合成预热 5 轮 + gold 微调 20 轮，单 seed）

| 阶段 | best ep | Val F1 | Test F1 |
|---|---:|---:|---:|
| ①合成预热（noisy student iter1） | 5 | 61.33 | 68.20 |
| ②gold 微调（最终） | 8 | 61.93 | **69.40** |

---

## 四、横向对比

| 方法 | 数据 | seeds | Val F1 | Test F1 | P / R | 论文 | 差值 |
|---|---|---|---:|---:|---:|---|---:|---:|
| Origin | gold 49 | 1 | 56.62 | 64.11 | 64.74 / 63.48 | 63.36 | +0.75 |
| MELM v2 | 219（手写） | 3 | 54.91 | 63.18 | 64.03 / 62.45 | 64.24 | −1.06 |
| MELM v3 | 229（手写） | 3 | 56.14 | 62.69 | 66.70 / 59.21 | 64.24 | −1.55 |
| **MELM official** | **278（官方管线）** | **3** | **56.60** | **65.60** | **67.37 / 63.93** | **64.24** | **+1.36** |
| DS²-ABSA | 精修合成 | 1 | 61.93 | 69.40 | 73.45 / 65.78 | 69.65 | −0.25 |

### 稳定性

| 配置 | 三个 seed 的 Test 极差 |
|---|---:|
| MELM v3（手写） | 4.17（60.70–64.87） |
| **MELM official** | **2.45（64.16–66.61）** |

官方管线不只是均值更高，**种子方差也几乎减半**——这与「增强数据噪声更低」的判断一致（v3 负例虽补齐，但实体替换仍靠单模型 top-k，易与句内共现词冲突）。

### 若换成 best-test 口径（仅作稳定性参考，不作主结果）

| 配置 | Test@bestVal | Test@bestTest | 抬高 |
|---|---:|---:|---:|
| MELM official | 65.60 | 66.44 | +0.84 |

官方管线的 Val 曲线比 v3 更稳（best-test 只抬高 0.84，v3 是 +1.44），说明 Val 选轮在这个配置上更可信。

---

## 五、复现步骤（可完整重跑）

```bash
# 1. 官方代码与权重
cd ${AUTODL_TMP}/MELM_official          # 官方 MELM 代码
ls ${AUTODL_TMP}/models/xlm-roberta-base # XLM-R-base 权重

# 2. 2% gold → CoNLL
python convert_absa_to_conll.py \
  --train-json ../DS2-ABSA-main/data/res/sample2_all.json \
  --dev-json   ../DS2-ABSA-main/data/res/dev_all.json \
  --out-dir work/res2

# 3. 训练 MELM（关键：49 句只有 80 步，必须加长）
python trainer.py --file_dir ./work/res2/ --ckpt_dir ./work/res2/ckpt200.pt \
  --model_path ${AUTODL_TMP}/models/xlm-roberta-base --device cuda \
  --n_epochs 200 --lr 5e-5     # 默认 20ep/1e-5 在 2% 上欠训练，会生成乱码

# 4. 五次生成（与 5% 完全同参）
for S in 42 43 44 45 46; do
  python generate.py --seed=$S --bsize=16 --mu_ratio=0.5 --sigma=1 \
    --o_mask_rate=0 --k=5 --sub_idx=-1 --ckpt_dir=work/res2/ckpt200.pt \
    --model_path=${AUTODL_TMP}/models/xlm-roberta-base \
    --in_file=work/res2/train.txt --out_file=work/res2/aug2_seed$S.entity
done

# 5. 转回 JSON → data_synthetic_norm/res/all2_melmoff_key.json
python convert_conll_to_synthetic.py \
  --original-json ../DS2-ABSA-main/data/res/sample2_all.json \
  --aug-conll work/res2/aug2_seed4{2,3,4,5,6}.entity \
  --output ../DS2-ABSA-main/data_synthetic_norm/res/all2_melmoff_key.json

# 6. 三 seed 训练 INSTRUCTABSA
cd ../DS2-ABSA-main && RESUME=0 bash scripts/train_instructabsa_2pct_melmoff.sh
```

新数据体检：278 条（49 gold + 229 增强）、负例 32.4%、唯一句 240、span 全合法、无乱码、与原句完全相同的仅 gold 本身。

---

## 六、相关文件

| 位置 | 文件 |
|---|---|
| `01_数据集/synthetic_2pct/norm/` | `all2_melmoff_key.json`（278 条，MD5 `193c0b9e...` 与服务器一致） |
| `02_逐轮指标/2pct/` | `instructabsa_res_all2_melmoff_key_iter0_seed{123,456,789}.jsonl` + 4 个 marker |
| `03_训练日志/2pct/` | 三个 seed 训练日志 + 队列日志 + `instructabsa_2pct_melmoff_summary.md` |
| `05_代码/` | `scripts/train_instructabsa_2pct_melmoff.sh`、`utils/seq2seq_train.py`（含 `DS2_SKIP_CKPT` 跳过权重保存开关） |
| 服务器 | `${AUTODL_TMP}/MELM_official/`（官方代码 + `work/res2/` 中间产物）、`work/res2/ckpt200.pt` |

---

## 七、遗留事项

1. **Origin 仍只有 seed123**（64.11）。官方管线 3-seed 已 65.60，但严格对齐论文仍需补 Origin 的 seed456/789（约 30 分钟），才能给「MELM − Origin」一个 3v3 的差值。
2. **MELM official 的权重未保存**（`DS2_SKIP_CKPT=1`，磁盘仅剩 3.8G）。若后续要用这组权重做推理或 DS² 预热，需要腾出空间重跑对应 seed。
3. `06_结果汇总/表2_总表.md` 中的 2% INSTRUCTABSA MELM 仍写 v2 的 63.18，尚未替换为本报告的 65.60——等 Origin 补齐后一并更新。
