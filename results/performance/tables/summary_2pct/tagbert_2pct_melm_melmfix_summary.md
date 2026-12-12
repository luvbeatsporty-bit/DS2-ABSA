# TAG-BERT 2%-shot MELM（masked-entity 数据 + LR 5e-5）3 seeds

论文 Table 2 (Res14, 2%-shot): MELM 46.26。
对比基线：旧数据 + LR 5e-6 = 0.3398；旧数据 + LR 5e-5 = 0.4442。

| seed | best epoch | Val F1 | Test F1 |
|---:|---:|---:|---:|
| 123 | 5 | 0.352941 | 0.438795 |
| 456 | 15 | 0.374670 | 0.470735 |
| 789 | 10 | 0.385525 | 0.467918 |
| **3-seed avg** | — | — | **0.459149** |
