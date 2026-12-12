# TAG-BERT 5%-shot Origin 修正后结果（3 seeds 平均）

论文 Table 2 (Res14, 5%-shot): Origin 51.64。
原结果：LR 5e-6 + 全部 122 条 gold（含 46 条无 aspect）= 0.295003。
探针：LR 5e-5、单 seed、未过滤样本 = 0.529640。
本次修正：LR 5e-5 + 只保留 76 条含 aspect 的样本 + 3 seeds。

| seed | best epoch | Val F1 | Test F1 |
|---:|---:|---:|---:|
| 123 | 8 | 0.402284 | 0.480551 |
| 456 | 16 | 0.423664 | 0.514076 |
| 789 | 8 | 0.401333 | 0.487452 |
| **3-seed avg** | — | — | **0.494026** |
