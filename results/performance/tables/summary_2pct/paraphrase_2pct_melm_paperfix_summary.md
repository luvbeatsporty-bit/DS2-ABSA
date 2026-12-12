# Paraphrase 2%-shot MELM 修正后结果（3 seeds 平均）

论文 Table 2 (Res14, 2%-shot): Origin 53.40, MELM 57.11。
原实现：用普通 BERT-MLM 遮盖非 aspect 词；修正后：按 MELM 原文遮盖 aspect 实体子词，加入 BIO 风格情感标签特殊 token，训练 masked-entity BERT 后采样 top-5 生成 5 倍增强数据。
原单 seed 结果：0.508238。

| seed | best epoch | Val F1 | Test F1 |
|---:|---:|---:|---:|
| 123 | 6 | 0.493506 | 0.578611 |
| 456 | 10 | 0.484808 | 0.577453 |
| 789 | 8 | 0.481276 | 0.546414 |
| **3-seed avg** | — | — | **0.567493** |
