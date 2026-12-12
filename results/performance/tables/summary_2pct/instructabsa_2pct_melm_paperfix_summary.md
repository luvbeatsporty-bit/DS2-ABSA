# INSTRUCTABSA 2%-shot MELM 修正后结果（3 seeds 平均）

论文 Table 2 (Res14, 2%-shot): Origin 63.36, MELM 64.24。
原实现：`make_melm_2pct.py` 用普通 BERT-MLM 遮盖非 aspect 词，aspect 本身不变；
修正后：按 MELM 原文（masked entity language modeling）把情感标签线性化为 BIO 风格特殊 token，
遮盖 aspect 实体子词并按 top-5 采样替换，每个种子样本生成 5 条增强句（49 gold + 245 = 294 条）。
原单 seed 结果：0.595310（best epoch 4）。

| seed | best epoch | Val F1 | Test F1 |
|---:|---:|---:|---:|
| 123 | 14 | 0.561092 | 0.632900 |
| 456 | 11 | 0.547906 | 0.631064 |
| 789 | 11 | 0.538176 | 0.631334 |
| **3-seed avg** | — | — | **0.631766** |
